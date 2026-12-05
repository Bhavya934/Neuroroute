"""NeuroRoute entry point.

Usage:
    python run.py            start the API and the dashboard together
    python run.py api        start only the FastAPI backend
    python run.py dashboard  start only the Streamlit dashboard
    python run.py check      print the current configuration and exit
    python run.py ping       send one tiny request to each model tier (needs GROQ_API_KEY)
    python run.py index      build the RAG index from data/sample_docs
    python run.py demo       route three sample queries and print each path (needs GROQ_API_KEY)
    python run.py demo "your question"    route one query of your own
    python run.py benchmark  compare NeuroRoute with the fixed pipeline on 11 test queries
                             and save results/benchmark.json (needs GROQ_API_KEY)
    python run.py compete    three-way benchmark on 20 marked questions: always-small,
                             fixed large + RAG, NeuroRoute. Saves results/competitive_*
                             (needs GROQ_API_KEY). Options: --pause N, --plan, --report-only, --out NAME
    python run.py simulate   offline simulation of feedback-driven routing against static
                             routing. No API call; saves results/feedback_sim/*. Simulated only.
    python run.py feedback-reset   delete the saved optimization history (FEEDBACK_STATE_FILE)

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from app.config import TIER_ORDER, Settings, get_settings

PROJECT_ROOT: Path = Path(__file__).resolve().parent
console = Console()


def api_command(settings: Settings, reload: bool) -> List[str]:
    """Build the command that starts the FastAPI server with uvicorn."""
    command = [
        sys.executable, "-m", "uvicorn", "app.main:app",
        "--host", settings.server.api_host,
        "--port", str(settings.server.api_port),
    ]  # fmt: skip
    if reload:
        command.append("--reload")
    return command


def dashboard_command(settings: Settings) -> List[str]:
    """Build the command that starts the Streamlit dashboard."""
    return [
        sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "dashboard" / "app.py"),
        "--server.port", str(settings.server.dashboard_port),
        # Listen on this machine only. Streamlit's default is every network
        # interface, which would let others on the network spend the API key.
        "--server.address", settings.server.api_host,
        # Headless skips Streamlit's first-run email prompt, which would
        # otherwise block when started from this script.
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip


def print_config(settings: Settings) -> None:
    """Show the model tiers and key settings as a table."""
    table = Table(title="NeuroRoute model tiers")
    for column in (
        "Tier", "Model", "In $/1M", "Out $/1M", "Tok/sec", "~Latency (300 tok)", "Out cap"
    ):
        # Never shorten the model ID, even in a narrow terminal.
        table.add_column(column, no_wrap=(column == "Model"))
    for tier in TIER_ORDER:
        model = settings.get_model(tier)
        table.add_row(
            tier.value,
            model.model_id,
            f"{model.input_price_per_m:.2f}",
            f"{model.output_price_per_m:.2f}",
            f"{model.tokens_per_second:.0f}",
            f"{model.estimate_latency_ms(300):.0f} ms",
            # Most output tokens one request may ask for (OUTPUT_CAP_<TIER> in .env).
            f"{model.output_cap}" + ("" if model.request_output_cap else " (model limit)"),
        )
    console.print(table)

    key_status = "[green]configured[/green]" if settings.has_groq_key else "[red]missing[/red]"
    console.print(f"GROQ_API_KEY: {key_status}")
    console.print(
        f"Budget per query: ${settings.budget.max_cost_usd} (checked before every model call) | "
        f"{settings.budget.max_latency_ms:.0f} ms (soft) | "
        f"{settings.budget.max_escalations} further attempts max"
    )
    console.print(
        f"Retrieval: passages below relevance {settings.rag.min_relevance:.2f} are not used | "
        f"Verifier output allowance: {settings.generation.verifier_max_output_tokens} tokens"
    )
    console.print(f"Baseline pipeline: {settings.baseline.name}")


def run_ping(settings: Settings) -> int:
    """Send one tiny request to each tier to confirm the key and model IDs work."""
    from app.components.models import LLMClient
    from app.models.schemas import NodeStatus

    if not settings.has_groq_key:
        console.print(
            "[red]GROQ_API_KEY is not set, so nothing was sent.[/red] Copy .env.example to .env, "
            "put your key after GROQ_API_KEY= and run this again."
        )
        return 1
    console.print(
        "GROQ_API_KEY: [green]found[/green] (value not shown). "
        "Sending one small request to each model tier..."
    )

    client = LLMClient(settings)
    table = Table(title="Groq connection check")
    for column in (
        "Tier", "Model", "Status", "Latency", "Tokens", "Out cap", "Cost", "Reasoning", "Reply"
    ):
        table.add_column(column, no_wrap=(column == "Model"))

    errors: List[str] = []
    answered = set()
    for tier in TIER_ORDER:
        result = client.generate(
            tier,
            "Reply with the single word OK.",
            # Room for the model's hidden reasoning as well as the one-word reply.
            max_output_tokens=1024,
            node_id=f"ping-{tier.value}",
        )
        succeeded = result.status is NodeStatus.SUCCESS
        if succeeded:
            answered.add(tier)
        else:
            errors.append(f"{tier.value}: {result.error}")
        table.add_row(
            tier.value,
            result.model_id or "",
            "[green]ok[/green]" if succeeded else "[red]failed[/red]",
            f"{result.latency_ms:.0f} ms",
            str(result.usage.total_tokens),
            # The most output tokens (reasoning included) one request may ask for.
            str(client.output_allowance(tier, 10**9)),
            f"${result.cost_usd:.6f}",
            # Did Groq accept the reasoning settings configured for this model?
            (
                "-"
                if not succeeded
                else "[yellow]not accepted[/yellow]"
                if result.model_id in client.reasoning_fallbacks
                else "accepted"
            ),
            (result.output or "")[:40] if succeeded else "-",
        )
    # The bounded recovery sends a lower reasoning effort to some models.
    # Check that value here, so it is not met for the first time in the
    # middle of a request. One more small request per model that has one,
    # and only where the model answered with its normal settings.
    for tier in TIER_ORDER:
        model = settings.get_model(tier)
        effort = model.recovery_reasoning_effort
        if not effort or tier not in answered:
            continue
        if not client.reasoning_effort_supported(tier, effort):
            continue  # its reasoning settings were refused: reported below
        result = client.generate(
            tier,
            "Reply with the single word OK.",
            max_output_tokens=1024,
            node_id=f"ping-{tier.value}-{effort}",
            reasoning_effort=effort,
        )
        succeeded = result.status is NodeStatus.SUCCESS
        refused = (model.model_id, effort) in client.rejected_reasoning_efforts
        if not succeeded:
            errors.append(f"{tier.value} with reasoning effort '{effort}': {result.error}")
        table.add_row(
            f"{tier.value}, effort '{effort}'",
            result.model_id or "",
            "[green]ok[/green]" if succeeded else "[red]failed[/red]",
            f"{result.latency_ms:.0f} ms",
            str(result.usage.total_tokens),
            str(client.output_allowance(tier, 10**9)),
            f"${result.cost_usd:.6f}",
            "accepted" if succeeded else "[yellow]not accepted[/yellow]" if refused else "-",
            (result.output or "")[:40] if succeeded else "-",
        )
    console.print(table)
    for error in errors:
        console.print(f"[red]{escape(error)}[/red]", highlight=False)
    # What Groq reported about this account's limits (no extra requests are made).
    for model_id, headers in client.rate_limits.items():
        requests_left = headers.get("x-ratelimit-remaining-requests")
        tokens_left = headers.get("x-ratelimit-remaining-tokens")
        if requests_left is None and tokens_left is None:
            continue
        console.print(
            f"{model_id}: requests left today {requests_left or '?'} of "
            f"{headers.get('x-ratelimit-limit-requests', '?')}, tokens left this minute "
            f"{tokens_left or '?'} of {headers.get('x-ratelimit-limit-tokens', '?')}",
            highlight=False,
        )
    for model_id, limit in client.output_limits.items():
        console.print(
            f"[yellow]{model_id}: Groq refused a request above {limit} output tokens per minute. "
            f"Requests to this model are now kept to {limit}. Set the matching OUTPUT_CAP_ "
            "variable in .env to make that permanent.[/yellow]",
            highlight=False,
        )
    for model_id, message in client.reasoning_fallbacks.items():
        console.print(
            f"[yellow]{model_id}: Groq did not accept the reasoning settings in app/config.py, "
            f"so the model ran with its defaults. Groq said: {escape(message)}[/yellow]",
            highlight=False,
        )
    for (model_id, effort), message in client.rejected_reasoning_efforts.items():
        console.print(
            f"[yellow]{model_id}: Groq did not accept reasoning effort '{effort}'. The recovery "
            f"that uses it is skipped for this model; set recovery_reasoning_effort in "
            f"app/config.py to a value it accepts. Groq said: {escape(message)}[/yellow]",
            highlight=False,
        )
    if not errors:
        console.print(
            "[green]All three tiers answered, and every recovery effort was accepted.[/green] "
            "Next: python run.py demo"
        )
    return 1 if errors else 0


def run_index(settings: Settings) -> int:
    """Build the RAG index from the sample documents."""
    # Imported here because ChromaDB takes a moment to load.
    from app.components.retriever import Retriever

    from app.core.risk import RiskDetector

    console.print(f"Indexing documents in {settings.rag.docs_dir} ...")
    retriever = Retriever(settings)
    chunks = retriever.index_documents()
    if chunks == 0:
        console.print("[red]No .md or .txt documents found.[/red]")
        return 1
    console.print(f"[green]Indexed {chunks} chunks[/green] into {settings.rag.persist_dir}")
    # Embed the risk classifier's examples now and keep them on disk, so the
    # first query after a deploy does not pay for it. No model provider is called.
    RiskDetector(settings, embedder=retriever).warm_up()
    console.print("[green]Risk classifier examples embedded and cached.[/green]")
    return 0


#: One query per complexity level, used by ``python run.py demo``.
DEMO_QUERIES: List[str] = [
    "What is the capital of France?",
    "Compare the Pro and Enterprise plans of Acme Cloud and explain which is better "
    "for a team of 20 with strict uptime needs",
    "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
    "design a step-by-step migration strategy, and evaluate the main risks",
]


def run_demo(settings: Settings, query: Optional[str]) -> int:
    """Route queries through the full pipeline and print what happened."""
    from app.core.pipeline import NeuroRouter
    from app.models.schemas import QueryRequest, TerminationReason
    from app.tracking.metrics import MetricsTracker

    router = NeuroRouter(settings)
    tracker = MetricsTracker()
    failures = 0
    for text in [query] if query else DEMO_QUERIES:
        response = router.route(QueryRequest(query=text))
        tracker.record(response)

        console.rule(f"[bold]{text[:90]}")
        table = Table(show_lines=False)
        for column in ("#", "Try", "Stage", "Component", "ms", "Cost $", "Tokens", "What happened"):
            table.add_column(column, overflow="fold")
        for step in response.path:
            table.add_row(
                str(step.step),
                str(step.attempt),
                step.stage.value.replace("_", " "),
                step.component,
                f"{step.latency_ms:.0f}" if step.latency_ms else "",
                f"{step.cost_usd:.6f}" if step.cost_usd else "",
                str(step.tokens) if step.tokens else "",
                step.detail,
            )
        console.print(table)

        if response.termination_reason is TerminationReason.ERROR:
            failures += 1
            error = response.attempts[-1].execution.error
            console.print(f"[red]No answer: {escape(str(error))}[/red]", highlight=False)
            continue
        console.print(f"[bold]Answer:[/bold] {response.answer}", highlight=False)
        console.print(
            f"[bold]Total:[/bold] ${response.total_cost_usd:.6f} | "
            f"{response.total_latency_ms:.0f} ms | {response.usage.total_tokens} tokens | "
            f"confidence {response.confidence.overall:.2f} | "
            f"{response.escalation_count} escalation(s) | "
            f"{response.fallback_count} fallback(s) | "
            f"stopped: {response.termination_reason.value} | "
            f"status: {response.answer_status.value}",
            highlight=False,
        )
        for warning in response.warnings:
            console.print(f"[yellow]  ! {escape(warning)}[/yellow]", highlight=False)
    if len(tracker) > 1:
        console.rule("[bold]Summary")
        tracker.print_summary(console)
    return 1 if failures else 0


def run_benchmark(settings: Settings, pause_s: float) -> int:
    """Run the test queries through NeuroRoute and the fixed pipeline, then save the results."""
    from rich.progress import Progress

    from app.core.pipeline import NeuroRouter
    from app.tracking.benchmark import BenchmarkRunner, print_report, save_report

    if not settings.has_groq_key:
        console.print("[red]GROQ_API_KEY is not set. Copy .env.example to .env and add it.[/red]")
        return 1

    runner = BenchmarkRunner(NeuroRouter(settings), settings=settings)
    console.print(
        f"Running {len(runner.queries)} queries through NeuroRoute and the fixed pipeline "
        f"({settings.baseline.name}). This makes real API calls."
    )
    with Progress(console=console) as progress:
        task = progress.add_task("Benchmark", total=len(runner.queries))
        report = runner.run(
            on_progress=lambda done, total, row: progress.update(
                task, completed=done, description=f"Benchmark ({row.id} done)"
            ),
            pause_s=pause_s,
        )

    print_report(report, console)
    path = save_report(report)
    console.print(f"[green]Saved[/green] {path}  (took {report.duration_s:.0f} s)")
    return 0 if report.summary.compared else 1


def print_competitive_plan(plan: object, queries: int, pause_s: float) -> None:
    """Show the model calls a competitive run is expected to make (no API call)."""
    table = Table(title=f"Planned model calls for {queries} questions")
    for column in ("Approach", "Model", "Calls", "Expected cost", "Worst-case cost"):
        table.add_column(column, no_wrap=True)
    for approach, calls in plan.calls.items():  # type: ignore[attr-defined]
        for index, (model_id, count) in enumerate(calls.items()):
            table.add_row(
                approach if index == 0 else "",
                model_id,
                str(count),
                f"${plan.expected_cost_usd[approach]:.4f}" if index == 0 else "",  # type: ignore[attr-defined]
                f"${plan.max_cost_usd[approach]:.4f}" if index == 0 else "",  # type: ignore[attr-defined]
            )
    console.print(table)
    routes: dict = {}
    for route in plan.neuroroute_routes.values():  # type: ignore[attr-defined]
        routes[route] = routes.get(route, 0) + 1
    console.print(
        "NeuroRoute's planned first routes: "
        + ", ".join(f"{name} x{count}" for name, count in sorted(routes.items())),
        highlight=False,
    )
    for note in plan.notes:  # type: ignore[attr-defined]
        console.print(f"  - {note}", highlight=False)
    runs = queries * 3
    console.print(
        f"{runs} runs with a {pause_s:g} s pause before each: about "
        f"{(runs - 1) * pause_s / 60:.0f} min of waiting plus inference time.",
        highlight=False,
    )


def run_compete(
    settings: Settings,
    pause_s: float,
    plan_only: bool,
    report_only: bool,
    out: Optional[str] = None,
) -> int:
    """Run the three-way benchmark, or only plan it, or only rebuild its report.

    ``out`` names a sub-folder of ``results/`` to read and write instead of
    ``results/`` itself, so a new run does not replace an earlier one's files.
    """
    from rich.progress import Progress

    from app.tracking.competitive import (
        RAW_JSON,
        RESULTS_DIR,
        CompetitiveRunner,
        load_report,
        plan_usage,
        save_all,
        summarize,
    )

    target = RESULTS_DIR / out if out else RESULTS_DIR
    if report_only:
        report = load_report(target / RAW_JSON)
        if report is None:
            console.print("[red]No saved results to rebuild the report from.[/red]")
            return 1
        # Aggregates are always recomputed from the saved per-run records.
        report.summary = summarize(report.records)
        for name, path in save_all(report, target).items():
            if name != "history_json":
                console.print(f"[green]Wrote[/green] {path}")
        return 0

    from app.core.pipeline import NeuroRouter

    router = NeuroRouter(settings)
    runner = CompetitiveRunner(router, settings=settings)
    print_competitive_plan(plan_usage(router, runner.queries), len(runner.queries), pause_s)
    if plan_only:
        return 0
    if not settings.has_groq_key:
        console.print("[red]GROQ_API_KEY is not set. Copy .env.example to .env and add it.[/red]")
        return 1

    # Each finished run is appended to a file at once, so nothing paid for is lost.
    history = target / "history"
    history.mkdir(parents=True, exist_ok=True)
    partial = history / f"competitive_partial_{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    console.print("This makes real API calls.")
    with partial.open("a", encoding="utf-8") as handle, Progress(console=console) as progress:
        task = progress.add_task("Benchmark", total=len(runner.queries) * 3)

        def keep(record: object) -> None:
            handle.write(record.model_dump_json() + "\n")  # type: ignore[attr-defined]
            handle.flush()

        report = runner.run(
            pause_s=pause_s,
            live=True,
            on_record=keep,
            on_progress=lambda done, total, record: progress.update(
                task,
                completed=done,
                description=f"{record.query_id} {record.approach}: "
                + ("ok" if record.success else "FAILED"),
            ),
        )

    paths = save_all(report, target)
    everything = report.summary.scopes["all_attempted"]
    table = Table(title=f"Competitive benchmark: {report.summary.questions} questions")
    for column in ("Approach", "Answered", "Correct", "Total cost", "Median latency", "P95"):
        table.add_column(column)
    for item in everything.values():
        table.add_row(
            item.label,
            f"{item.succeeded}/{item.attempted}",
            f"{item.correct}/{item.attempted}",
            f"${item.total_cost_usd:.6f}",
            "-" if item.latency.median_ms is None else f"{item.latency.median_ms:.0f} ms",
            "-" if item.latency.p95_ms is None else f"{item.latency.p95_ms:.0f} ms",
        )
    console.print(table)
    for key, reason in report.summary.failures.items():
        console.print(f"[red]{key}: {escape(reason)}[/red]", highlight=False)
    console.print(
        f"Wall-clock {report.duration_s:.0f} s, of which {report.paused_s:.0f} s was waiting "
        f"between runs and {report.inference_s:.0f} s was measured inference.",
        highlight=False,
    )
    for path in paths.values():
        console.print(f"[green]Saved[/green] {path}")
    return 0


def run_simulation() -> int:
    """Run the offline feedback simulation and print the overview. No API call."""
    from app.tracking import feedback_sim

    console.print(
        "[bold]Offline simulation[/bold]: static routing against feedback-driven routing. "
        "No model provider is called; every number below is simulated."
    )
    results = feedback_sim.run_all(feedback_sim.DEFAULT_OUT_DIR)
    table = Table(title="Feedback against static routing (simulated, mean of the seeds)")
    for column in ("Scenario", "Cost", "Mean latency", "P95 latency", "Failed calls", "Sim. correct", "Routes changed"):
        table.add_column(column, justify="left" if column == "Scenario" else "right")
    for result in results:
        change, feedback = result["mean"]["change"], result["mean"]["feedback"]

        def pct(value: Optional[float]) -> str:
            return "n/a" if value is None else f"{value:+.1f}%"

        table.add_row(
            result["title"],
            pct(change["cost_change_pct"]),
            pct(change["mean_latency_change_pct"]),
            pct(change["p95_latency_change_pct"]),
            f"{change['failed_model_calls_change']:+.1f}",
            f"{change['simulated_correct_change_points']:+.1f} pts",
            f"{feedback['adjusted_queries']:.1f} of {result['queries_per_seed']}",
        )
    console.print(table)
    console.print(f"Saved to {feedback_sim.DEFAULT_OUT_DIR} (simulation.json, report.md).")
    return 0


def reset_feedback_state(settings: Settings) -> int:
    """Delete the saved optimization history, if a state file is configured."""
    path = settings.feedback.state_file
    if path is None:
        console.print(
            "No FEEDBACK_STATE_FILE is set, so the history lives in memory only: it is cleared "
            "when the server restarts, by DELETE /feedback, or by the dashboard's reset button."
        )
        return 0
    if Path(path).exists():
        Path(path).unlink()
        console.print(f"Deleted {path}.")
    else:
        console.print(f"Nothing to delete: {path} does not exist.")
    return 0


def run_processes(commands: List[List[str]]) -> int:
    """Start every command, wait, and stop them all on Ctrl+C or if one exits."""
    processes = [subprocess.Popen(command, cwd=PROJECT_ROOT) for command in commands]
    exit_code = 0
    try:
        while True:
            for process in processes:
                code = process.poll()
                if code is not None:  # one process ended -> shut everything down
                    exit_code = code
                    raise KeyboardInterrupt
            time.sleep(0.5)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping NeuroRoute...[/yellow]")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NeuroRoute.")
    parser.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=[
            "all", "api", "dashboard", "check", "ping", "index", "demo", "benchmark", "compete",
            "simulate", "feedback-reset",
        ],
        help="what to start (default: all)",
    )
    parser.add_argument("query", nargs="?", help='a question for "demo" (optional)')
    parser.add_argument("--reload", action="store_true", help="auto-reload the API on code changes")
    parser.add_argument(
        "--pause",
        type=float,
        default=0.0,
        help="seconds to wait between benchmark queries (helps with rate limits)",
    )
    parser.add_argument(
        "--plan", action="store_true", help='"compete": show the planned API use and stop'
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help='"compete": rebuild the report files from the saved raw results (no API calls)',
    )
    parser.add_argument(
        "--out",
        default=None,
        help='"compete": sub-folder of results/ for this run\'s files (default: results/ itself)',
    )
    args = parser.parse_args()

    settings = get_settings()

    if args.target == "check":
        print_config(settings)
        return 0
    if args.target == "ping":
        return run_ping(settings)
    if args.target == "index":
        return run_index(settings)
    if args.target == "demo":
        return run_demo(settings, args.query)
    if args.target == "benchmark":
        return run_benchmark(settings, args.pause)
    if args.target == "compete":
        return run_compete(settings, args.pause, args.plan, args.report_only, args.out)
    if args.target == "simulate":
        return run_simulation()
    if args.target == "feedback-reset":
        return reset_feedback_state(settings)

    if not settings.has_groq_key:
        console.print("[yellow]Warning: GROQ_API_KEY is not set. Copy .env.example to .env.[/yellow]")

    commands: List[List[str]] = []
    if args.target in ("all", "api"):
        commands.append(api_command(settings, args.reload))
        console.print(f"[bold]API:[/bold]       {settings.server.api_url}  (docs at /docs)")
    if args.target in ("all", "dashboard"):
        commands.append(dashboard_command(settings))
        console.print(f"[bold]Dashboard:[/bold] http://localhost:{settings.server.dashboard_port}")

    return run_processes(commands)


if __name__ == "__main__":
    sys.exit(main())
