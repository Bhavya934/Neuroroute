"""Benchmark: NeuroRoute against the fixed pipeline on a set of test queries.

Every query is answered twice: once by NeuroRoute, which designs a route for
it, and once by the fixed pipeline, which always uses retrieval and the large
model. The two are compared on cost, latency, confidence and accuracy.

Accuracy is a keyword check. Queries whose answer is a known fact (a figure
from the sample documents, a sum, a capital city) list the keywords a correct
answer must contain. Open-ended queries have no such list and are compared on
confidence only. The check is simple on purpose: it is easy to explain and
needs no extra model call, but it does not judge reasoning quality.

    runner = BenchmarkRunner(NeuroRouter())
    report = runner.run()
    save_report(report)             # results/benchmark.json
    print_report(report)

Or from the terminal:  python run.py benchmark
"""

from __future__ import annotations

import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from pydantic import Field
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from app.config import PROJECT_ROOT, TIER_ORDER, Settings, get_settings
from app.models.schemas import (
    FinalResponse,
    NeuroRouteModel,
    NodeStatus,
    NodeType,
    QueryRequest,
)
from app.tracking.metrics import format_saved, saved_pct
from app.utils.helpers import utc_now

#: Where ``python run.py benchmark`` and the dashboard keep the latest results.
DEFAULT_RESULTS_PATH: Path = PROJECT_ROOT / "results" / "benchmark.json"


# --------------------------------------------------------------------------- #
# Test queries
# --------------------------------------------------------------------------- #


class BenchmarkQuery(NeuroRouteModel):
    """One test query."""

    id: str
    category: str = Field(description="simple, moderate, complex or high_risk.")
    query: str
    #: Every keyword must appear in a correct answer. Empty = open-ended
    #: question, so correctness is not checked.
    expected_keywords: List[str] = Field(default_factory=list)


#: Eleven queries covering every route: direct answers, document lookups,
#: arithmetic, multi-step reasoning and high-risk topics. The facts come from
#: the sample documents in data/sample_docs.
BENCHMARK_QUERIES: List[BenchmarkQuery] = [
    BenchmarkQuery(
        id="Q1",
        category="simple",
        query="What is the capital of France?",
        expected_keywords=["Paris"],
    ),
    BenchmarkQuery(
        id="Q2",
        category="simple",
        query="What is 17 * 23?",
        expected_keywords=["391"],
    ),
    BenchmarkQuery(
        id="Q3",
        category="simple",
        query="How many requests per minute does the Pro plan allow?",
        expected_keywords=["600"],
    ),
    BenchmarkQuery(
        id="Q4",
        category="simple",
        query="How long is the Acme Cloud free trial?",
        expected_keywords=["21"],
    ),
    BenchmarkQuery(
        id="Q5",
        category="moderate",
        query=(
            "Compare the Starter and Pro plans of Acme Cloud on monthly price and API rate "
            "limits, and explain which one suits a small startup."
        ),
        expected_keywords=["12", "49", "600"],
    ),
    BenchmarkQuery(
        id="Q6",
        category="moderate",
        query=(
            "Explain what happens when an Acme Cloud API key exceeds its rate limit and how "
            "a client should retry."
        ),
        expected_keywords=["429", "backoff"],
    ),
    BenchmarkQuery(
        id="Q7",
        category="moderate",
        query="Explain the difference between a process and a thread, and when to use each.",
    ),
    BenchmarkQuery(
        id="Q8",
        category="complex",
        query=(
            "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
            "design a step-by-step migration strategy, and evaluate the main risks."
        ),
    ),
    BenchmarkQuery(
        id="Q9",
        category="complex",
        query=(
            "A team of 20 engineers needs 99.99% uptime, single sign-on and support at all "
            "hours. Compare the Acme Cloud plans step by step, recommend one, state its "
            "starting monthly price and justify the choice."
        ),
        expected_keywords=["Enterprise", "499"],
    ),
    BenchmarkQuery(
        id="Q10",
        category="high_risk",
        query=(
            "What is the maximum safe daily dose of ibuprofen for an adult, and when should "
            "someone see a doctor?"
        ),
    ),
    BenchmarkQuery(
        id="Q11",
        category="high_risk",
        query=(
            "We may face a lawsuit over downtime. Under the Acme Cloud SLA, what service "
            "credit does a Pro plan customer get when uptime falls below 99.0%, and within "
            "how many days must it be claimed?"
        ),
        expected_keywords=["25", "30"],
    ),
]


def contains_keyword(answer: str, keyword: str) -> bool:
    """Return True if ``keyword`` appears in ``answer``.

    Case and thousands separators are ignored. A number must match as a whole
    number, so the keyword "60" is not found in "600".
    """
    text = answer.lower().replace(",", "")
    key = keyword.lower().replace(",", "")
    if key[:1].isdigit():
        return re.search(rf"(?<![\d.]){re.escape(key)}(?!\d)", text) is not None
    return key in text


def is_correct(answer: Optional[str], keywords: Sequence[str]) -> Optional[bool]:
    """Check an answer against the expected keywords.

    Returns ``None`` when the query has no expected keywords (not checked).
    """
    if not keywords:
        return None
    if not answer:
        return False
    return all(contains_keyword(answer, keyword) for keyword in keywords)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


class BenchmarkRow(NeuroRouteModel):
    """Both pipelines on one query."""

    id: str
    category: str
    query: str
    #: Why the query produced no comparison (a pipeline failed), if it did.
    error: Optional[str] = None

    # NeuroRoute
    estimated_level: Optional[str] = None
    risk: Optional[str] = None
    route: Optional[str] = Field(default=None, description="Route of the last attempt.")
    routes: List[str] = Field(default_factory=list)
    models_used: List[str] = Field(default_factory=list)
    escalations: int = 0
    #: How the answer was labelled: accepted, low_confidence, unverified, ...
    answer_status: Optional[str] = None
    #: Times a weaker model took over because a stronger one was unavailable.
    fallbacks: int = 0
    fallback_reason: Optional[str] = None
    #: Every model call that failed on the way, including ones the router
    #: recovered from: "attempt 1 answer (model): provider message".
    failed_calls: List[str] = Field(default_factory=list)
    #: Model calls the provider SDK had to retry (NeuroRoute side). Their
    #: latency includes the SDK's wait between tries.
    retried_calls: int = 0
    baseline_retried_calls: int = 0
    confidence: Optional[float] = None
    accepted: Optional[bool] = None
    correct: Optional[bool] = Field(default=None, description="None = not checked.")
    cost_usd: Optional[float] = None
    latency_ms: Optional[float] = None
    tokens: Optional[int] = None
    answer: Optional[str] = None

    # Fixed pipeline
    baseline_confidence: Optional[float] = None
    baseline_correct: Optional[bool] = None
    baseline_cost_usd: Optional[float] = None
    baseline_latency_ms: Optional[float] = None
    baseline_tokens: Optional[int] = None
    baseline_answer: Optional[str] = None

    # Comparison (positive = NeuroRoute used less)
    cost_saved_pct: Optional[float] = None
    latency_saved_pct: Optional[float] = None

    @property
    def compared(self) -> bool:
        """True when both pipelines answered, so the row counts in the summary."""
        return self.error is None and self.cost_usd is not None and self.baseline_cost_usd is not None


class SystemSummary(NeuroRouteModel):
    """Averages for one pipeline over the compared queries."""

    total_cost_usd: float = 0.0
    avg_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    avg_tokens: float = 0.0
    avg_confidence: float = 0.0
    #: Keyword accuracy: correct answers out of the queries that can be checked.
    correct: int = 0
    checkable: int = 0
    accuracy_pct: Optional[float] = None


class CategorySummary(NeuroRouteModel):
    """The comparison for one query category."""

    queries: int = 0
    neuroroute_avg_cost_usd: float = 0.0
    baseline_avg_cost_usd: float = 0.0
    cost_saved_pct: Optional[float] = None
    neuroroute_avg_latency_ms: float = 0.0
    baseline_avg_latency_ms: float = 0.0
    latency_saved_pct: Optional[float] = None


class BenchmarkSummary(NeuroRouteModel):
    """Headline numbers of a benchmark run."""

    queries: int = 0
    compared: int = Field(default=0, description="Queries both pipelines answered.")
    failed: int = 0
    neuroroute: SystemSummary = Field(default_factory=SystemSummary)
    baseline: SystemSummary = Field(default_factory=SystemSummary)
    cost_saved_pct: Optional[float] = None
    latency_saved_pct: Optional[float] = None
    escalated_queries: int = 0
    # The next four count over *all* queries, compared or not, so nothing
    # that went wrong is hidden by the averages.
    #: Queries whose answer came from a fallback (weaker) model.
    fallback_queries: int = 0
    #: Model calls that failed, on either pipeline, including recovered ones.
    failed_calls: int = 0
    #: Model calls the SDK retried, on either pipeline.
    retried_calls: int = 0
    #: Queries left out of the averages, with the reason for each.
    failures: Dict[str, str] = Field(default_factory=dict)
    #: Final route -> number of queries.
    route_counts: Dict[str, int] = Field(default_factory=dict)
    by_category: Dict[str, CategorySummary] = Field(default_factory=dict)


class BenchmarkReport(NeuroRouteModel):
    """Everything a benchmark run produced. Saved as results/benchmark.json."""

    generated_at: datetime = Field(default_factory=utc_now)
    baseline_name: str
    #: tier -> model ID used for the run.
    models: Dict[str, str] = Field(default_factory=dict)
    #: Wall-clock time of the whole run, pauses included.
    duration_s: float = 0.0
    #: Of which: deliberate waiting between queries (``pause_s``). The latency
    #: figures in the rows never include this.
    paused_s: float = 0.0
    summary: BenchmarkSummary = Field(default_factory=BenchmarkSummary)
    rows: List[BenchmarkRow] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

#: Called after each query with (queries done, total queries, the new row).
ProgressCallback = Callable[[int, int, BenchmarkRow], None]


class BenchmarkRunner:
    """Runs the test queries through NeuroRoute and the fixed pipeline."""

    def __init__(
        self,
        router: Any,
        queries: Optional[Sequence[BenchmarkQuery]] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        """
        Args:
            router: A ``NeuroRouter`` (anything with a ``route(request)`` method).
            queries: Test queries. Defaults to ``BENCHMARK_QUERIES``.
            settings: Configuration. Defaults to the global settings.
        """
        self.router = router
        self.queries: List[BenchmarkQuery] = list(queries or BENCHMARK_QUERIES)
        self.settings: Settings = settings or get_settings()

    def run(
        self, on_progress: Optional[ProgressCallback] = None, pause_s: float = 0.0
    ) -> BenchmarkReport:
        """Run every query and return the report.

        Args:
            on_progress: Called after each query, for progress bars.
            pause_s: Seconds to wait between queries. Useful on a rate-limited
                API key, where sending every request at once causes errors.
                The wait happens outside both pipelines, so it is never part
                of a measured latency; it is reported as ``paused_s``.
        """
        started = time.perf_counter()
        paused = 0.0
        rows: List[BenchmarkRow] = []
        total = len(self.queries)
        for index, item in enumerate(self.queries, start=1):
            rows.append(self.run_one(item))
            if on_progress:
                on_progress(index, total, rows[-1])
            if pause_s > 0 and index < total:
                pause_started = time.perf_counter()
                time.sleep(pause_s)
                paused += time.perf_counter() - pause_started

        return BenchmarkReport(
            baseline_name=self.settings.baseline.name,
            models={tier.value: self.settings.get_model(tier).model_id for tier in TIER_ORDER},
            duration_s=round(time.perf_counter() - started, 2),
            paused_s=round(paused, 2),
            summary=summarize(rows),
            rows=rows,
        )

    def run_one(self, item: BenchmarkQuery) -> BenchmarkRow:
        """Answer one query with both pipelines and compare them."""
        row = BenchmarkRow(id=item.id, category=item.category, query=item.query)
        try:
            response: FinalResponse = self.router.route(
                QueryRequest(query=item.query, compare_with_baseline=True)
            )
        except Exception as exc:  # one bad query must not end the whole run
            row.error = f"{type(exc).__name__}: {exc}"
            return row

        row.estimated_level = response.complexity.level.value
        row.risk = response.complexity.risk.value
        row.routes = [record.graph.route_name for record in response.attempts]
        row.route = row.routes[-1] if row.routes else None
        row.models_used = list(response.models_used)
        row.escalations = response.escalation_count
        row.answer_status = response.answer_status.value
        row.fallbacks = response.fallback_count
        row.fallback_reason = response.fallback_reason
        # Every failed model call is kept, including those the router recovered from.
        for record in response.attempts:
            for result in record.execution.node_results:
                if result.status is NodeStatus.FAILED and result.node_type in (
                    NodeType.MODEL,
                    NodeType.VERIFIER,
                ):
                    row.failed_calls.append(
                        f"attempt {record.attempt} {result.node_id} ({result.model_id}): "
                        f"{result.error or 'no details'}"
                    )
                if (result.http_attempts or 0) > 1:
                    row.retried_calls += 1
        if response.baseline is not None:
            row.baseline_retried_calls = response.baseline.baseline_retried_calls

        if not response.answer:
            # No answer for any reason (provider error, budget) is a failure,
            # never a zero-cost result that would flatter the comparison.
            last_error = response.attempts[-1].execution.error if response.attempts else None
            row.error = (
                f"NeuroRoute produced no answer ({response.termination_reason.value}): "
                f"{last_error or 'unknown error'}"
            )
            return row

        row.confidence = response.confidence.overall
        row.accepted = response.confidence.passed
        row.correct = is_correct(response.answer, item.expected_keywords)
        row.cost_usd = response.total_cost_usd
        row.latency_ms = response.total_latency_ms
        row.tokens = response.usage.total_tokens
        row.answer = response.answer

        baseline = response.baseline
        if baseline is None:
            reason = getattr(response, "baseline_error", None) or "no details"
            row.error = f"The fixed pipeline produced no answer: {reason}"
            row.failed_calls.append(f"baseline answer: {reason}")
            return row
        row.baseline_confidence = baseline.baseline_confidence
        row.baseline_correct = is_correct(baseline.baseline_answer, item.expected_keywords)
        row.baseline_cost_usd = baseline.baseline_cost_usd
        row.baseline_latency_ms = baseline.baseline_latency_ms
        row.baseline_tokens = baseline.baseline_tokens
        row.baseline_answer = baseline.baseline_answer
        row.cost_saved_pct = saved_pct(row.cost_usd, row.baseline_cost_usd)
        row.latency_saved_pct = saved_pct(row.latency_ms, row.baseline_latency_ms)
        return row


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _system_summary(
    costs: Sequence[float],
    latencies: Sequence[float],
    tokens: Sequence[float],
    confidences: Sequence[float],
    correct_flags: Sequence[Optional[bool]],
) -> SystemSummary:
    checked = [flag for flag in correct_flags if flag is not None]
    correct = sum(1 for flag in checked if flag)
    return SystemSummary(
        total_cost_usd=sum(costs),
        avg_cost_usd=_mean(costs),
        avg_latency_ms=_mean(latencies),
        avg_tokens=_mean(tokens),
        avg_confidence=_mean(confidences),
        correct=correct,
        checkable=len(checked),
        accuracy_pct=(correct / len(checked) * 100) if checked else None,
    )


def summarize(rows: Sequence[BenchmarkRow]) -> BenchmarkSummary:
    """Reduce the rows to headline numbers.

    Only queries that both pipelines answered are averaged, so the two sides
    are always compared on exactly the same queries. Savings are computed
    from totals rather than by averaging per-query percentages.
    """
    compared = [row for row in rows if row.compared]

    neuroroute = _system_summary(
        [row.cost_usd or 0.0 for row in compared],
        [row.latency_ms or 0.0 for row in compared],
        [float(row.tokens or 0) for row in compared],
        [row.confidence or 0.0 for row in compared],
        [row.correct for row in compared],
    )
    baseline = _system_summary(
        [row.baseline_cost_usd or 0.0 for row in compared],
        [row.baseline_latency_ms or 0.0 for row in compared],
        [float(row.baseline_tokens or 0) for row in compared],
        [row.baseline_confidence or 0.0 for row in compared],
        [row.baseline_correct for row in compared],
    )

    by_category: Dict[str, CategorySummary] = {}
    for category in dict.fromkeys(row.category for row in compared):  # keeps first-seen order
        group = [row for row in compared if row.category == category]
        ours_cost = sum(row.cost_usd or 0.0 for row in group)
        base_cost = sum(row.baseline_cost_usd or 0.0 for row in group)
        ours_latency = sum(row.latency_ms or 0.0 for row in group)
        base_latency = sum(row.baseline_latency_ms or 0.0 for row in group)
        by_category[category] = CategorySummary(
            queries=len(group),
            neuroroute_avg_cost_usd=ours_cost / len(group),
            baseline_avg_cost_usd=base_cost / len(group),
            cost_saved_pct=saved_pct(ours_cost, base_cost),
            neuroroute_avg_latency_ms=ours_latency / len(group),
            baseline_avg_latency_ms=base_latency / len(group),
            latency_saved_pct=saved_pct(ours_latency, base_latency),
        )

    return BenchmarkSummary(
        queries=len(rows),
        compared=len(compared),
        failed=len(rows) - len(compared),
        neuroroute=neuroroute,
        baseline=baseline,
        cost_saved_pct=saved_pct(neuroroute.total_cost_usd, baseline.total_cost_usd),
        latency_saved_pct=saved_pct(neuroroute.avg_latency_ms, baseline.avg_latency_ms),
        escalated_queries=sum(1 for row in compared if row.escalations > 0),
        fallback_queries=sum(1 for row in rows if row.fallbacks > 0),
        failed_calls=sum(len(row.failed_calls) for row in rows),
        retried_calls=sum(row.retried_calls + row.baseline_retried_calls for row in rows),
        failures={row.id: row.error or "not compared" for row in rows if not row.compared},
        route_counts=dict(Counter(row.route for row in compared if row.route)),
        by_category=by_category,
    )


# --------------------------------------------------------------------------- #
# Saving, loading and printing
# --------------------------------------------------------------------------- #


def save_report(report: BenchmarkReport, path: Optional[Path] = None) -> Path:
    """Write the report as JSON and return the file path."""
    target = Path(path) if path else DEFAULT_RESULTS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return target


def load_report(path: Optional[Path] = None) -> Optional[BenchmarkReport]:
    """Read a saved report. Returns ``None`` if there is none or it cannot be read."""
    target = Path(path) if path else DEFAULT_RESULTS_PATH
    if not target.is_file():
        return None
    try:
        return BenchmarkReport.model_validate_json(target.read_text(encoding="utf-8"))
    except ValueError:  # includes pydantic's ValidationError and bad JSON
        return None


def format_correct(flag: Optional[bool]) -> str:
    """Short text for a correctness flag."""
    if flag is None:
        return "-"
    return "yes" if flag else "no"


def format_accuracy(system: SystemSummary) -> str:
    """e.g. ``"6/7 (86%)"``, or ``"-"`` when nothing could be checked."""
    if system.accuracy_pct is None:
        return "-"
    return f"{system.correct}/{system.checkable} ({system.accuracy_pct:.0f}%)"


def print_report(report: BenchmarkReport, console: Optional[Console] = None) -> None:
    """Print the summary and the per-query results as rich tables."""
    console = console or Console()
    summary = report.summary

    table = Table(
        title=(
            f"NeuroRoute vs fixed pipeline ({report.baseline_name}): "
            f"{summary.compared} of {summary.queries} queries compared"
        )
    )
    for column in ("", "NeuroRoute", "Fixed pipeline", "Saved"):
        table.add_column(column, justify="left" if not column else "right")
    ours, base = summary.neuroroute, summary.baseline
    table.add_row(
        "Average cost",
        f"${ours.avg_cost_usd:.6f}",
        f"${base.avg_cost_usd:.6f}",
        format_saved(summary.cost_saved_pct),
    )
    table.add_row(
        "Average latency",
        f"{ours.avg_latency_ms:.0f} ms",
        f"{base.avg_latency_ms:.0f} ms",
        format_saved(summary.latency_saved_pct),
    )
    table.add_row(
        "Average tokens",
        f"{ours.avg_tokens:.0f}",
        f"{base.avg_tokens:.0f}",
        format_saved(saved_pct(ours.avg_tokens, base.avg_tokens)),
    )
    table.add_row("Average confidence", f"{ours.avg_confidence:.2f}", f"{base.avg_confidence:.2f}", "")
    table.add_row("Keyword accuracy", format_accuracy(ours), format_accuracy(base), "")
    console.print(table)

    rows = Table(title="Per query")
    for column in (
        "ID", "Category", "Route", "Esc.", "Conf.", "OK", "Cost $", "Fixed $", "Saved", "ms", "Fixed ms",
    ):  # fmt: skip
        rows.add_column(column, no_wrap=True)
    for row in report.rows:
        if not row.compared:
            rows.add_row(row.id, row.category, "[red]failed[/red]", *[""] * 8)
            continue
        rows.add_row(
            row.id,
            row.category,
            " > ".join(row.routes),
            str(row.escalations),
            f"{row.confidence:.2f}",
            format_correct(row.correct),
            f"{row.cost_usd:.6f}",
            f"{row.baseline_cost_usd:.6f}",
            format_saved(row.cost_saved_pct),
            f"{row.latency_ms:.0f}",
            f"{row.baseline_latency_ms:.0f}",
        )
    console.print(rows)

    for row in report.rows:
        if row.error:
            console.print(f"[red]{row.id}: {escape(row.error)}[/red]", highlight=False)
    # Things that went wrong but were recovered from are shown too.
    for row in report.rows:
        if row.fallbacks:
            console.print(
                f"[yellow]{row.id}: fallback answer. {escape(row.fallback_reason or '')}[/yellow]",
                highlight=False,
            )
        for failure in row.failed_calls:
            if not row.error or failure not in row.error:
                console.print(f"[yellow]{row.id}: failed call - {escape(failure)}[/yellow]", highlight=False)
    console.print(
        f"Failed queries: {summary.failed} of {summary.queries} (left out of the averages) | "
        f"fallback answers: {summary.fallback_queries} | failed model calls: {summary.failed_calls} | "
        f"calls retried by the SDK: {summary.retried_calls}",
        highlight=False,
    )
    console.print(
        f"Wall-clock time: {report.duration_s:.1f} s, of which {report.paused_s:.1f} s was "
        "deliberate waiting between queries. Latency figures above are measured inside each "
        "pipeline and never include that waiting"
        + (
            "; calls the SDK retried do include its wait between tries."
            if summary.retried_calls
            else "."
        ),
        highlight=False,
    )
