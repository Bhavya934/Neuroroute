"""Competitive benchmark: NeuroRoute against two fixed pipelines.

Three approaches answer the same questions:

* ``always_small``    - the small model alone: no retrieval, no tool, no verifier.
* ``fixed_large_rag`` - retrieval + the large model for every question.
* ``neuroroute``      - the adaptive router (estimate, route, check, escalate).

All three use the same answer prompt, the same executor and the same model
client. Answers are marked by ``app/tracking/rubrics.py`` only: fixed patterns
written before the run, the same for every approach. NeuroRoute's confidence
score is recorded for reference and never used for marking.

Fairness rules built into the runner:

* identical questions, one run per approach per question;
* the order of the three approaches rotates through all six permutations;
* the same pause comes before every run, and is never part of a latency;
* the retriever's query cache is cleared before every run;
* latency is one stopwatch around the whole approach, the same for all three;
* a failed run is kept, counted as not answered and as incorrect.

    runner = CompetitiveRunner(NeuroRouter())
    report = runner.run(pause_s=20)
    save_all(report)                # results/competitive_*.{json,csv,md}

Or from the terminal:  python run.py compete --pause 20
"""

from __future__ import annotations

import csv
import itertools
import json
import platform
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import Field

from app.config import PROJECT_ROOT, TIER_ORDER, ModelTier, Settings, get_settings
from app.models.schemas import (
    FinalResponse,
    NeuroRouteModel,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
)
from app.tracking.metrics import saved_pct
from app.tracking.rubrics import (
    COMPETITIVE_QUERIES,
    CompetitiveQuery,
    Evaluation,
    evaluate,
    rubric_fingerprint,
)
from app.utils.helpers import utc_now

RESULTS_DIR: Path = PROJECT_ROOT / "results"
RAW_JSON = "competitive_benchmark.json"
RUNS_CSV = "competitive_runs.csv"
SUMMARY_JSON = "competitive_summary.json"
SUMMARY_CSV = "competitive_summary.csv"
REPORT_MD = "competitive_report.md"
#: Optional hand-written notes, appended to the report under "Analyst notes".
NOTES_MD = "competitive_notes.md"

ALWAYS_SMALL = "always_small"
FIXED_LARGE_RAG = "fixed_large_rag"
NEUROROUTE = "neuroroute"
APPROACHES: Tuple[str, ...] = (ALWAYS_SMALL, FIXED_LARGE_RAG, NEUROROUTE)
BASELINES: Tuple[str, ...] = (ALWAYS_SMALL, FIXED_LARGE_RAG)
LABELS: Dict[str, str] = {
    ALWAYS_SMALL: "Always-small",
    FIXED_LARGE_RAG: "Fixed large + RAG",
    NEUROROUTE: "NeuroRoute",
}
DESCRIPTIONS: Dict[str, str] = {
    ALWAYS_SMALL: "Small model alone for every question: no retrieval, no tool, no verifier.",
    FIXED_LARGE_RAG: "Retrieval + the large model for every question: no tool, no verifier.",
    NEUROROUTE: "Adaptive: estimates each question, then picks model, retrieval, tool and verifier.",
}
#: All six orders of the three approaches. Question i uses order i mod 6.
ORDERS: List[Tuple[str, ...]] = list(itertools.permutations(APPROACHES))

ALL = "all_attempted"
PAIRED = "paired"
SCOPE_TITLES = {
    ALL: "All attempted questions",
    PAIRED: "Paired: questions every approach answered",
}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


class ModelUsage(NeuroRouteModel):
    """What one model was asked to do."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class RunRecord(NeuroRouteModel):
    """One approach answering one question."""

    query_id: str
    category: str
    approach: str
    #: Position among the three approaches for this question (1 = ran first).
    order: int = 1
    started_at: datetime = Field(default_factory=utc_now)

    success: bool = False
    error: Optional[str] = None
    answer: Optional[str] = None
    evaluation: Evaluation

    #: Wall-clock time of the whole approach, measured by the benchmark.
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    #: model ID -> calls, tokens and cost.
    model_usage: Dict[str, ModelUsage] = Field(default_factory=dict)
    answer_model: Optional[str] = None
    route: Optional[str] = None
    routes: List[str] = Field(default_factory=list)
    retrieval_ran: bool = False
    #: Passages that reached the minimum relevance and went into the prompt.
    passages_used: int = 0
    best_relevance: Optional[float] = None
    tool_used: bool = False
    verifier_used: bool = False

    escalations: int = 0
    fallbacks: int = 0
    failed_calls: List[str] = Field(default_factory=list)
    #: Model calls the provider SDK had to send more than once.
    retried_calls: int = 0

    # NeuroRoute only. Kept for the audit trail, never used for marking.
    estimated_level: Optional[str] = None
    risk: Optional[str] = None
    answer_status: Optional[str] = None
    confidence: Optional[float] = None


class LatencyStats(NeuroRouteModel):
    """Latency over successful runs, in milliseconds."""

    runs: int = 0
    mean_ms: Optional[float] = None
    median_ms: Optional[float] = None
    p95_ms: Optional[float] = None
    min_ms: Optional[float] = None
    max_ms: Optional[float] = None


class ApproachSummary(NeuroRouteModel):
    """One approach over one set of questions."""

    approach: str
    label: str
    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    success_rate_pct: Optional[float] = None

    #: Correct answers. A failed run is incorrect.
    correct: int = 0
    accuracy_pct: Optional[float] = None
    #: Mean share of rubric facts present. A failed run scores 0.
    mean_completeness_pct: Optional[float] = None

    #: Everything spent, including on runs that failed.
    total_cost_usd: float = 0.0
    mean_cost_usd: Optional[float] = None
    cost_per_correct_usd: Optional[float] = None
    latency: LatencyStats = Field(default_factory=LatencyStats)
    #: Answered runs in which the SDK had to resend a call (rate limit,
    #: timeout or server error). Their latency includes the SDK's waiting.
    retried_runs: int = 0
    #: Latency over the answered runs with no resent call.
    latency_without_retries: LatencyStats = Field(default_factory=LatencyStats)

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    mean_total_tokens: Optional[float] = None

    model_calls: int = 0
    model_usage: Dict[str, ModelUsage] = Field(default_factory=dict)
    #: Which model wrote the returned answer -> number of questions.
    answer_models: Dict[str, int] = Field(default_factory=dict)
    routes: Dict[str, int] = Field(default_factory=dict)

    retrieval_runs: int = 0
    #: Runs where at least one relevant passage went into the prompt.
    retrieval_used_runs: int = 0
    passages_used: int = 0
    tool_runs: int = 0
    verifier_runs: int = 0

    escalated_runs: int = 0
    escalations: int = 0
    fallback_runs: int = 0
    failed_calls: int = 0
    retried_calls: int = 0


class Comparison(NeuroRouteModel):
    """NeuroRoute against one baseline. Positive "saved" = NeuroRoute used less."""

    baseline: str
    scope: str
    questions: int = 0
    cost_saved_pct: Optional[float] = None
    mean_latency_saved_pct: Optional[float] = None
    median_latency_saved_pct: Optional[float] = None
    p95_latency_saved_pct: Optional[float] = None
    total_tokens_saved_pct: Optional[float] = None
    input_tokens_saved_pct: Optional[float] = None
    output_tokens_saved_pct: Optional[float] = None
    model_calls_saved_pct: Optional[float] = None
    #: NeuroRoute minus baseline, in percentage points.
    accuracy_change_pts: Optional[float] = None
    completeness_change_pts: Optional[float] = None
    cost_per_correct_saved_pct: Optional[float] = None
    #: Questions the baseline got right and NeuroRoute did not, and the reverse.
    neuroroute_worse: List[str] = Field(default_factory=list)
    neuroroute_better: List[str] = Field(default_factory=list)


class CategoryCell(NeuroRouteModel):
    """One approach in one question category (all attempted questions)."""

    questions: int = 0
    succeeded: int = 0
    correct: int = 0
    mean_completeness_pct: Optional[float] = None
    mean_cost_usd: Optional[float] = None
    median_latency_ms: Optional[float] = None


class CompetitiveSummary(NeuroRouteModel):
    """Aggregates of a run: two scopes, the comparisons and the categories."""

    questions: int = 0
    #: Questions all three approaches answered.
    paired_questions: List[str] = Field(default_factory=list)
    #: "query/approach" -> reason, for every run that produced no answer.
    failures: Dict[str, str] = Field(default_factory=dict)
    #: scope -> approach -> summary
    scopes: Dict[str, Dict[str, ApproachSummary]] = Field(default_factory=dict)
    comparisons: List[Comparison] = Field(default_factory=list)
    #: category -> approach -> cell
    by_category: Dict[str, Dict[str, CategoryCell]] = Field(default_factory=dict)
    #: approach -> how often it ran first, second, third.
    order_counts: Dict[str, List[int]] = Field(default_factory=dict)
    #: NeuroRoute's own label for its answer -> {"correct": n, "wrong": n} by
    #: the independent rubric. Shows whether its accept/flag decision can be
    #: trusted; the label itself never influences a mark.
    neuroroute_verdicts: Dict[str, Dict[str, int]] = Field(default_factory=dict)


class CompetitiveReport(NeuroRouteModel):
    """Everything a run produced. Saved as results/competitive_benchmark.json."""

    generated_at: datetime = Field(default_factory=utc_now)
    #: True when the answers came from the provider's API, False with a test double.
    live: bool = False
    #: tier -> model ID
    models: Dict[str, str] = Field(default_factory=dict)
    #: model ID -> {"input": $/M tokens, "output": $/M tokens}
    prices_per_million: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    approaches: Dict[str, str] = Field(default_factory=lambda: dict(DESCRIPTIONS))
    settings: Dict[str, Any] = Field(default_factory=dict)
    environment: Dict[str, str] = Field(default_factory=dict)
    rubric_fingerprint: str = ""
    order_policy: str = "Question i runs the approaches in permutation i mod 6 of all six orders."
    #: Pause before every run except the first, in seconds.
    pause_s: float = 0.0
    #: Wall-clock time of the whole benchmark, pauses included.
    duration_s: float = 0.0
    #: Of which: deliberate waiting. Never part of any latency figure.
    paused_s: float = 0.0
    #: Sum of the measured latencies of all runs.
    inference_s: float = 0.0
    #: Rate-limit headers of each model's last response (empty with a test double).
    provider_limits: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    queries: List[CompetitiveQuery] = Field(default_factory=list)
    records: List[RunRecord] = Field(default_factory=list)
    summary: CompetitiveSummary = Field(default_factory=CompetitiveSummary)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

#: Called after each run with (runs done, total runs, the new record).
ProgressCallback = Callable[[int, int, RunRecord], None]


class CompetitiveRunner:
    """Runs every question through the three approaches."""

    def __init__(
        self,
        router: Any,
        queries: Optional[Sequence[CompetitiveQuery]] = None,
        settings: Optional[Settings] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """
        Args:
            router: A ``NeuroRouter``. Its generator, executor, model client and
                retriever are shared by all three approaches.
            queries: Questions with rubrics. Defaults to ``COMPETITIVE_QUERIES``.
            settings: Configuration. Defaults to the router's settings.
            sleep: Used for the pause between runs (replaced in tests).
        """
        self.router = router
        self.queries: List[CompetitiveQuery] = list(queries or COMPETITIVE_QUERIES)
        self.settings: Settings = settings or getattr(router, "settings", None) or get_settings()
        self._sleep = sleep

    # ------------------------------------------------------------------ #

    def run(
        self,
        pause_s: float = 0.0,
        on_progress: Optional[ProgressCallback] = None,
        on_record: Optional[Callable[[RunRecord], None]] = None,
        live: bool = False,
    ) -> CompetitiveReport:
        """Run everything and return the report.

        Args:
            pause_s: Seconds to wait before every run except the first, so a
                rate-limited key is not flooded. The same for all approaches.
            on_progress: Called after each run, for progress bars.
            on_record: Called after each run with its record, for saving as it goes.
            live: Recorded in the report: the answers come from the real API.
        """
        started = time.perf_counter()
        paused = 0.0
        records: List[RunRecord] = []
        total = len(self.queries) * len(APPROACHES)
        self._warm_up()

        for index, item in enumerate(self.queries):
            for position, approach in enumerate(ORDERS[index % len(ORDERS)], start=1):
                if records and pause_s > 0:
                    pause_started = time.perf_counter()
                    self._sleep(pause_s)
                    paused += time.perf_counter() - pause_started
                record = self.run_one(item, approach, position)
                records.append(record)
                if on_record:
                    on_record(record)
                if on_progress:
                    on_progress(len(records), total, record)

        settings = self.settings
        return CompetitiveReport(
            live=live,
            models={tier.value: settings.get_model(tier).model_id for tier in TIER_ORDER},
            prices_per_million={
                settings.get_model(tier).model_id: {
                    "input": settings.get_model(tier).input_price_per_m,
                    "output": settings.get_model(tier).output_price_per_m,
                }
                for tier in TIER_ORDER
            },
            settings={
                "budget_max_cost_usd": settings.budget.max_cost_usd,
                "budget_max_latency_ms": settings.budget.max_latency_ms,
                "budget_max_total_tokens": settings.budget.max_total_tokens,
                "rag_top_k": settings.rag.top_k,
                "rag_min_relevance": settings.rag.min_relevance,
                "output_caps": {tier.value: settings.output_cap(tier) for tier in TIER_ORDER},
                "sdk_max_retries": settings.generation.max_retries,
            },
            environment={"python": platform.python_version(), "platform": platform.platform()},
            rubric_fingerprint=rubric_fingerprint(self.queries),
            pause_s=pause_s,
            duration_s=round(time.perf_counter() - started, 2),
            paused_s=round(paused, 2),
            inference_s=round(sum(record.latency_ms for record in records) / 1000.0, 2),
            provider_limits=dict(getattr(self.router.llm, "rate_limits", {}) or {}),
            queries=self.queries,
            records=records,
            summary=summarize(records),
        )

    def run_one(self, item: CompetitiveQuery, approach: str, position: int = 1) -> RunRecord:
        """Answer one question with one approach and mark the answer."""
        record = RunRecord(
            query_id=item.id,
            category=item.category,
            approach=approach,
            order=position,
            evaluation=evaluate(None, item.rubric),
        )
        self._clear_query_cache()
        started = time.perf_counter()
        try:
            if approach == NEUROROUTE:
                self._run_neuroroute(item, record)
            else:
                self._run_fixed(item, approach, record)
        except Exception as exc:  # one bad run must not end the benchmark
            record.error = f"{type(exc).__name__}: {exc}"
        record.latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

        record.success = bool(record.answer and record.answer.strip())
        if not record.success:
            record.answer = None
            record.error = record.error or "No answer was produced."
        record.evaluation = evaluate(record.answer, item.rubric)
        return record

    # ------------------------------------------------------------------ #
    # The three approaches
    # ------------------------------------------------------------------ #

    def _run_fixed(self, item: CompetitiveQuery, approach: str, record: RunRecord) -> None:
        """A fixed route: the same graph for every question, no budget, no retry logic."""
        tier = ModelTier.SMALL if approach == ALWAYS_SMALL else ModelTier.LARGE
        request = QueryRequest(query=item.query)
        graph = self.router.generator.fixed_route(
            request,
            tier,
            use_retrieval=approach == FIXED_LARGE_RAG,
            use_verifier=False,
            name=approach.replace("_", "-"),
        )
        execution = self.router.executor.execute(graph, request)
        record.route = graph.route_name
        record.routes = [graph.route_name]
        record.answer_model = self.settings.get_model(tier).model_id
        self._collect(execution.node_results, record)
        record.cost_usd = execution.cost_usd
        record.input_tokens = execution.usage.prompt_tokens
        record.output_tokens = execution.usage.completion_tokens
        record.total_tokens = execution.usage.total_tokens
        if execution.success:
            record.answer = execution.answer
        else:
            record.error = execution.error or "The model produced no output."

    def _run_neuroroute(self, item: CompetitiveQuery, record: RunRecord) -> None:
        """The adaptive router, exactly as the API runs it."""
        response: FinalResponse = self.router.route(QueryRequest(query=item.query))
        record.estimated_level = response.complexity.level.value
        record.risk = response.complexity.risk.value
        record.routes = [attempt.graph.route_name for attempt in response.attempts]
        record.route = record.routes[-1] if record.routes else None
        record.escalations = response.escalation_count
        record.fallbacks = response.fallback_count
        record.answer_status = response.answer_status.value
        record.confidence = response.confidence.overall
        if response.final_tier is not None:
            record.answer_model = self.settings.get_model(response.final_tier).model_id
        for attempt in response.attempts:
            self._collect(attempt.execution.node_results, record, f"attempt {attempt.attempt} ")
        # The estimator's optional small-model call is part of NeuroRoute's bill.
        estimate = response.complexity
        if estimate.usage.total_tokens:
            usage = record.model_usage.setdefault(
                self.settings.get_model(ModelTier.SMALL).model_id, ModelUsage()
            )
            usage.calls += 1
            usage.input_tokens += estimate.usage.prompt_tokens
            usage.output_tokens += estimate.usage.completion_tokens
            usage.cost_usd += estimate.cost_usd
        record.cost_usd = response.total_cost_usd
        record.input_tokens = response.usage.prompt_tokens
        record.output_tokens = response.usage.completion_tokens
        record.total_tokens = response.usage.total_tokens
        if response.answer:
            record.answer = response.answer
        else:
            last_error = response.attempts[-1].execution.error if response.attempts else None
            record.error = (
                f"NeuroRoute produced no answer ({response.termination_reason.value}): "
                f"{last_error or 'unknown error'}"
            )

    @staticmethod
    def _collect(results: Iterable[NodeResult], record: RunRecord, prefix: str = "") -> None:
        """Add one graph run's model calls, retrieval and failures to the record."""
        for result in results:
            if result.status is NodeStatus.SKIPPED:
                continue
            if result.node_type in (NodeType.MODEL, NodeType.VERIFIER):
                refused_locally = result.error_kind in ("budget", "missing_key")
                if not refused_locally:
                    usage = record.model_usage.setdefault(result.model_id or "unknown", ModelUsage())
                    # 2 when a reasoning-only reply was sent once more (see the executor).
                    usage.calls += result.model_calls
                    usage.input_tokens += result.usage.prompt_tokens
                    usage.output_tokens += result.usage.completion_tokens
                    usage.cost_usd += result.cost_usd
                if result.status is NodeStatus.FAILED:
                    record.failed_calls.append(
                        f"{prefix}{result.node_id} ({result.model_id}): "
                        f"{result.error or 'no details'}"
                    )
                elif result.node_type is NodeType.VERIFIER:
                    record.verifier_used = True
                if (result.http_attempts or 0) > 1:
                    record.retried_calls += 1
            elif result.node_type is NodeType.RETRIEVAL and result.status is NodeStatus.SUCCESS:
                record.retrieval_ran = True
                record.passages_used = max(record.passages_used, len(result.documents))
                if result.documents:
                    best = max(document.score for document in result.documents)
                    record.best_relevance = max(record.best_relevance or 0.0, best)
            elif result.node_type is NodeType.TOOL and result.status is NodeStatus.SUCCESS:
                record.tool_used = True

    # ------------------------------------------------------------------ #

    def _clear_query_cache(self) -> None:
        clear = getattr(self.router.retriever, "clear_query_cache", None)
        if callable(clear):
            clear()

    def _warm_up(self) -> None:
        """Load the embedding model before any stopwatch starts (no API call)."""
        try:
            self.router.retriever.retrieve("warm-up", top_k=1)
            # The risk detector embeds its example requests once per process.
            self.router.estimator.risk.warm_up()
        except Exception:  # a broken index shows up in the runs themselves
            pass


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """Percentile with linear interpolation between the two nearest values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _pct(part: float, whole: float) -> Optional[float]:
    return part / whole * 100.0 if whole else None


def _latency_stats(latencies: Sequence[float]) -> LatencyStats:
    return LatencyStats(
        runs=len(latencies),
        mean_ms=_mean(latencies),
        median_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        min_ms=min(latencies) if latencies else None,
        max_ms=max(latencies) if latencies else None,
    )


def summarize_approach(approach: str, records: Sequence[RunRecord]) -> ApproachSummary:
    """Reduce one approach's runs to totals and rates."""
    summary = ApproachSummary(approach=approach, label=LABELS.get(approach, approach))
    summary.attempted = len(records)
    done = [record for record in records if record.success]
    summary.succeeded = len(done)
    summary.failed = summary.attempted - summary.succeeded
    summary.success_rate_pct = _pct(summary.succeeded, summary.attempted)

    summary.correct = sum(1 for record in records if record.evaluation.correct)
    summary.accuracy_pct = _pct(summary.correct, summary.attempted)
    completeness = _mean([record.evaluation.completeness for record in records])
    summary.mean_completeness_pct = completeness * 100.0 if completeness is not None else None

    summary.total_cost_usd = sum(record.cost_usd for record in records)
    summary.mean_cost_usd = _mean([record.cost_usd for record in records])
    if summary.correct:
        summary.cost_per_correct_usd = summary.total_cost_usd / summary.correct
    summary.latency = _latency_stats([record.latency_ms for record in done])
    summary.retried_runs = sum(1 for record in done if record.retried_calls)
    summary.latency_without_retries = _latency_stats(
        [record.latency_ms for record in done if not record.retried_calls]
    )

    summary.input_tokens = sum(record.input_tokens for record in records)
    summary.output_tokens = sum(record.output_tokens for record in records)
    summary.total_tokens = sum(record.total_tokens for record in records)
    summary.mean_total_tokens = _mean([float(record.total_tokens) for record in records])

    for record in records:
        for model_id, used in record.model_usage.items():
            total = summary.model_usage.setdefault(model_id, ModelUsage())
            total.calls += used.calls
            total.input_tokens += used.input_tokens
            total.output_tokens += used.output_tokens
            total.cost_usd += used.cost_usd
    summary.model_calls = sum(used.calls for used in summary.model_usage.values())
    summary.answer_models = dict(Counter(r.answer_model for r in done if r.answer_model))
    summary.routes = dict(Counter(record.route for record in records if record.route))

    summary.retrieval_runs = sum(1 for record in records if record.retrieval_ran)
    summary.retrieval_used_runs = sum(1 for record in records if record.passages_used > 0)
    summary.passages_used = sum(record.passages_used for record in records)
    summary.tool_runs = sum(1 for record in records if record.tool_used)
    summary.verifier_runs = sum(1 for record in records if record.verifier_used)
    summary.escalated_runs = sum(1 for record in records if record.escalations > 0)
    summary.escalations = sum(record.escalations for record in records)
    summary.fallback_runs = sum(1 for record in records if record.fallbacks > 0)
    summary.failed_calls = sum(len(record.failed_calls) for record in records)
    summary.retried_calls = sum(record.retried_calls for record in records)
    return summary


def compare(
    ours: ApproachSummary,
    base: ApproachSummary,
    scope: str,
    our_records: Sequence[RunRecord],
    base_records: Sequence[RunRecord],
) -> Comparison:
    """NeuroRoute against one baseline over the same questions."""

    def saved(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return saved_pct(a, b) if a is not None and b is not None else None

    def change(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return a - b if a is not None and b is not None else None

    base_correct = {record.query_id: record.evaluation.correct for record in base_records}
    worse = [
        r.query_id for r in our_records if base_correct.get(r.query_id) and not r.evaluation.correct
    ]
    better = [
        r.query_id
        for r in our_records
        if r.evaluation.correct and base_correct.get(r.query_id) is False
    ]
    return Comparison(
        baseline=base.approach,
        scope=scope,
        questions=ours.attempted,
        cost_saved_pct=saved(ours.total_cost_usd, base.total_cost_usd),
        mean_latency_saved_pct=saved(ours.latency.mean_ms, base.latency.mean_ms),
        median_latency_saved_pct=saved(ours.latency.median_ms, base.latency.median_ms),
        p95_latency_saved_pct=saved(ours.latency.p95_ms, base.latency.p95_ms),
        total_tokens_saved_pct=saved(float(ours.total_tokens), float(base.total_tokens)),
        input_tokens_saved_pct=saved(float(ours.input_tokens), float(base.input_tokens)),
        output_tokens_saved_pct=saved(float(ours.output_tokens), float(base.output_tokens)),
        model_calls_saved_pct=saved(float(ours.model_calls), float(base.model_calls)),
        accuracy_change_pts=change(ours.accuracy_pct, base.accuracy_pct),
        completeness_change_pts=change(ours.mean_completeness_pct, base.mean_completeness_pct),
        cost_per_correct_saved_pct=saved(ours.cost_per_correct_usd, base.cost_per_correct_usd),
        neuroroute_worse=worse,
        neuroroute_better=better,
    )


def summarize(records: Sequence[RunRecord]) -> CompetitiveSummary:
    """Aggregate a run in two scopes.

    * all attempted - every question, failed runs included (a failure is an
      incorrect answer; whatever it cost is still counted);
    * paired - only the questions all three approaches answered, so cost,
      latency and quality are compared on exactly the same questions.

    Latency statistics always cover successful runs only: a failed run has no
    meaningful end-to-end latency. Savings are computed from totals.
    """
    by_query: Dict[str, Dict[str, RunRecord]] = {}
    for record in records:
        by_query.setdefault(record.query_id, {})[record.approach] = record
    paired_ids = [
        query_id
        for query_id, runs in by_query.items()
        if all(approach in runs and runs[approach].success for approach in APPROACHES)
    ]

    def of(approach: str, ids: Optional[Sequence[str]] = None) -> List[RunRecord]:
        return [
            record
            for record in records
            if record.approach == approach and (ids is None or record.query_id in ids)
        ]

    summary = CompetitiveSummary(questions=len(by_query), paired_questions=paired_ids)
    summary.failures = {
        f"{record.query_id}/{record.approach}": record.error or "no answer"
        for record in records
        if not record.success
    }
    for scope, ids in ((ALL, None), (PAIRED, paired_ids)):
        summary.scopes[scope] = {
            approach: summarize_approach(approach, of(approach, ids)) for approach in APPROACHES
        }
        for baseline in BASELINES:
            summary.comparisons.append(
                compare(
                    summary.scopes[scope][NEUROROUTE],
                    summary.scopes[scope][baseline],
                    scope,
                    of(NEUROROUTE, ids),
                    of(baseline, ids),
                )
            )

    for category in dict.fromkeys(record.category for record in records):  # first-seen order
        cells: Dict[str, CategoryCell] = {}
        for approach in APPROACHES:
            group = [record for record in of(approach) if record.category == category]
            done = [record for record in group if record.success]
            completeness = _mean([record.evaluation.completeness for record in group])
            cells[approach] = CategoryCell(
                questions=len(group),
                succeeded=len(done),
                correct=sum(1 for record in group if record.evaluation.correct),
                mean_completeness_pct=completeness * 100.0 if completeness is not None else None,
                mean_cost_usd=_mean([record.cost_usd for record in group]),
                median_latency_ms=percentile([record.latency_ms for record in done], 50),
            )
        summary.by_category[category] = cells

    for approach in APPROACHES:
        positions = Counter(record.order for record in of(approach))
        summary.order_counts[approach] = [positions.get(place, 0) for place in (1, 2, 3)]
    for record in of(NEUROROUTE):
        verdict = record.answer_status or ("failed" if not record.success else "unlabelled")
        cell = summary.neuroroute_verdicts.setdefault(verdict, {"correct": 0, "wrong": 0})
        cell["correct" if record.evaluation.correct else "wrong"] += 1
    return summary


# --------------------------------------------------------------------------- #
# Planning: expected API use, without calling the API
# --------------------------------------------------------------------------- #


class PlannedUse(NeuroRouteModel):
    """What a benchmark run is expected to ask of the provider."""

    #: approach -> model ID -> planned calls (first attempts only for NeuroRoute).
    calls: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    #: approach -> worst-case cost of the planned calls, in dollars.
    max_cost_usd: Dict[str, float] = Field(default_factory=dict)
    #: approach -> expected cost of the planned calls, in dollars.
    expected_cost_usd: Dict[str, float] = Field(default_factory=dict)
    #: question -> NeuroRoute's planned first route.
    neuroroute_routes: Dict[str, str] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)


def plan_usage(router: Any, queries: Optional[Sequence[CompetitiveQuery]] = None) -> PlannedUse:
    """Build every route without running it and add up the planned model calls.

    Makes no API call: NeuroRoute's estimate here uses its rules and the local
    knowledge-base probe only, so the optional small-model tie-break and any
    escalation are not included. Both are bounded (one tie-break and at most
    two further attempts per question) and are listed in ``notes``.
    """
    from app.core.estimator import ComplexityEstimator  # late import: avoids a cycle

    settings: Settings = router.settings
    estimator = ComplexityEstimator(settings, llm=None, retriever=router.retriever)
    budget = router._resolve_budget(QueryRequest(query="plan"))
    plan = PlannedUse()
    for approach in APPROACHES:
        plan.calls[approach] = {}
        plan.max_cost_usd[approach] = 0.0
        plan.expected_cost_usd[approach] = 0.0

    for item in queries or COMPETITIVE_QUERIES:
        request = QueryRequest(query=item.query)
        graphs = {
            ALWAYS_SMALL: router.generator.fixed_route(request, ModelTier.SMALL),
            FIXED_LARGE_RAG: router.generator.fixed_route(
                request, ModelTier.LARGE, use_retrieval=True
            ),
            NEUROROUTE: router.generator.generate(
                request, estimator.estimate(request), budget=budget
            ),
        }
        plan.neuroroute_routes[item.id] = graphs[NEUROROUTE].route_name
        for approach, graph in graphs.items():
            plan.max_cost_usd[approach] += graph.estimated_max_cost_usd
            plan.expected_cost_usd[approach] += graph.estimated_cost_usd
            for node in graph.nodes:
                if node.node_type in (NodeType.MODEL, NodeType.VERIFIER) and node.model_id:
                    calls = plan.calls[approach]
                    calls[node.model_id] = calls.get(node.model_id, 0) + 1
    plan.notes = [
        "NeuroRoute may add one small-model call per question (estimator tie-break).",
        f"NeuroRoute may make up to {settings.budget.max_escalations} further attempts "
        "on a question when confidence is low or a model fails.",
        f"The SDK may retry a rate-limited or failed call up to {settings.generation.max_retries} times.",
    ]
    return plan


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #

_RUN_COLUMNS = [
    "query_id", "category", "approach", "order", "success", "correct", "completeness",
    "facts_found", "facts_missing", "forbidden_found", "latency_ms", "cost_usd",
    "input_tokens", "output_tokens", "total_tokens", "model_calls", "answer_model", "routes",
    "retrieval_ran", "passages_used", "best_relevance", "tool_used", "verifier_used",
    "escalations", "fallbacks", "failed_calls", "retried_calls", "estimated_level", "risk",
    "answer_status", "neuroroute_confidence_not_used_for_marking", "error", "answer",
]  # fmt: skip


def _run_row(record: RunRecord) -> Dict[str, Any]:
    mark = record.evaluation
    return {
        "query_id": record.query_id,
        "category": record.category,
        "approach": record.approach,
        "order": record.order,
        "success": int(record.success),
        "correct": int(mark.correct),
        "completeness": mark.completeness,
        "facts_found": "; ".join(mark.facts_found),
        "facts_missing": "; ".join(mark.facts_missing),
        "forbidden_found": "; ".join(mark.forbidden_found),
        "latency_ms": record.latency_ms,
        "cost_usd": f"{record.cost_usd:.8f}",
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "total_tokens": record.total_tokens,
        "model_calls": sum(used.calls for used in record.model_usage.values()),
        "answer_model": record.answer_model or "",
        "routes": " > ".join(record.routes),
        "retrieval_ran": int(record.retrieval_ran),
        "passages_used": record.passages_used,
        "best_relevance": "" if record.best_relevance is None else f"{record.best_relevance:.3f}",
        "tool_used": int(record.tool_used),
        "verifier_used": int(record.verifier_used),
        "escalations": record.escalations,
        "fallbacks": record.fallbacks,
        "failed_calls": " | ".join(record.failed_calls),
        "retried_calls": record.retried_calls,
        "estimated_level": record.estimated_level or "",
        "risk": record.risk or "",
        "answer_status": record.answer_status or "",
        "neuroroute_confidence_not_used_for_marking": (
            "" if record.confidence is None else f"{record.confidence:.3f}"
        ),
        "error": record.error or "",
        "answer": record.answer or "",
    }


def _summary_rows(summary: CompetitiveSummary) -> List[Dict[str, Any]]:
    """Long-format rows: scope, approach, metric, value."""
    rows: List[Dict[str, Any]] = []

    def add(scope: str, approach: str, metric: str, value: Any) -> None:
        if isinstance(value, float):
            value = round(value, 8)
        rows.append({"scope": scope, "approach": approach, "metric": metric, "value": value})

    for scope, approaches in summary.scopes.items():
        for approach, item in approaches.items():
            for metric in (
                "attempted", "succeeded", "failed", "success_rate_pct", "correct", "accuracy_pct",
                "mean_completeness_pct", "total_cost_usd", "mean_cost_usd", "cost_per_correct_usd",
                "input_tokens", "output_tokens", "total_tokens", "mean_total_tokens", "model_calls",
                "retrieval_runs", "retrieval_used_runs", "passages_used", "tool_runs",
                "verifier_runs", "escalated_runs", "escalations", "fallback_runs", "failed_calls",
                "retried_calls",
            ):  # fmt: skip
                add(scope, approach, metric, getattr(item, metric))
            for metric, value in item.latency.model_dump().items():
                add(scope, approach, f"latency_{metric}", value)
            add(scope, approach, "retried_runs", item.retried_runs)
            for metric, value in item.latency_without_retries.model_dump().items():
                add(scope, approach, f"latency_without_retries_{metric}", value)
            for model_id, used in item.model_usage.items():
                add(scope, approach, f"calls[{model_id}]", used.calls)
                add(scope, approach, f"input_tokens[{model_id}]", used.input_tokens)
                add(scope, approach, f"output_tokens[{model_id}]", used.output_tokens)
                add(scope, approach, f"cost_usd[{model_id}]", used.cost_usd)
            for model_id, count in item.answer_models.items():
                add(scope, approach, f"answers_by[{model_id}]", count)
    for comparison in summary.comparisons:
        label = f"neuroroute_vs_{comparison.baseline}"
        for metric, value in comparison.model_dump().items():
            if metric in ("baseline", "scope"):
                continue
            if isinstance(value, list):
                value = " ".join(value)
            add(comparison.scope, label, metric, value)
    return rows


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def save_all(report: CompetitiveReport, directory: Optional[Path] = None) -> Dict[str, Path]:
    """Write the raw results, the summaries and the report. Returns the paths.

    A dated copy of the raw results is also kept in ``history/``, so a later
    run never overwrites an earlier one.
    """
    target = Path(directory) if directory else RESULTS_DIR
    history = target / "history"
    history.mkdir(parents=True, exist_ok=True)
    raw = report.model_dump_json(indent=2)
    stamp = report.generated_at.strftime("%Y%m%dT%H%M%SZ")
    paths = {
        "raw_json": target / RAW_JSON,
        "history_json": history / f"competitive_benchmark_{stamp}.json",
        "runs_csv": target / RUNS_CSV,
        "summary_json": target / SUMMARY_JSON,
        "summary_csv": target / SUMMARY_CSV,
        "report_md": target / REPORT_MD,
    }
    paths["raw_json"].write_text(raw, encoding="utf-8")
    paths["history_json"].write_text(raw, encoding="utf-8")
    _write_csv(paths["runs_csv"], _RUN_COLUMNS, (_run_row(record) for record in report.records))
    summary_payload = report.model_dump(mode="json", exclude={"records", "queries"})
    paths["summary_json"].write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    _write_csv(
        paths["summary_csv"], ["scope", "approach", "metric", "value"], _summary_rows(report.summary)
    )
    notes_path = target / NOTES_MD
    notes = notes_path.read_text(encoding="utf-8") if notes_path.is_file() else None
    paths["report_md"].write_text(render_markdown(report, notes), encoding="utf-8")
    return paths


def load_report(path: Optional[Path] = None) -> Optional[CompetitiveReport]:
    """Read saved raw results. ``None`` if there are none or they cannot be read."""
    target = Path(path) if path else RESULTS_DIR / RAW_JSON
    if not target.is_file():
        return None
    try:
        return CompetitiveReport.model_validate_json(target.read_text(encoding="utf-8"))
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Human-readable report
# --------------------------------------------------------------------------- #


def _money(value: Optional[float]) -> str:
    return "-" if value is None else f"${value:.6f}"


def _ms(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:,.0f} ms"


def _percent(value: Optional[float], digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}f}%"


def _saved(value: Optional[float]) -> str:
    """"62% less" / "15% more" - never a bare signed number."""
    if value is None:
        return "-"
    if abs(value) < 0.5:
        return "same"
    return f"{abs(value):.0f}% {'less' if value > 0 else 'more'}"


def _points(value: Optional[float]) -> str:
    if value is None:
        return "-"
    if abs(value) < 0.05:
        return "no change"
    return f"{value:+.1f} pts"


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> List[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


def _mark(record: Optional[RunRecord]) -> str:
    if record is None:
        return "-"
    if not record.success:
        return "FAILED"
    return "correct" if record.evaluation.correct else "wrong"


def _scope_table(approaches: Dict[str, ApproachSummary]) -> List[str]:
    return _table(
        [
            "Approach", "Answered", "Correct", "Completeness", "Total cost", "Cost / question",
            "Median latency", "P95 latency", "Mean latency", "Tokens / question",
        ],  # fmt: skip
        [
            [
                item.label,
                f"{item.succeeded}/{item.attempted}",
                f"{item.correct}/{item.attempted} ({_percent(item.accuracy_pct)})",
                _percent(item.mean_completeness_pct),
                _money(item.total_cost_usd),
                _money(item.mean_cost_usd),
                _ms(item.latency.median_ms),
                _ms(item.latency.p95_ms),
                _ms(item.latency.mean_ms),
                "-" if item.mean_total_tokens is None else f"{item.mean_total_tokens:,.0f}",
            ]
            for item in approaches.values()
        ],
    )


def _comparison_table(comparisons: Sequence[Comparison]) -> List[str]:
    rows = []
    for item in comparisons:
        rows.append(
            [
                f"vs {LABELS[item.baseline]}",
                _saved(item.cost_saved_pct),
                _saved(item.median_latency_saved_pct),
                _saved(item.p95_latency_saved_pct),
                _saved(item.total_tokens_saved_pct),
                _saved(item.input_tokens_saved_pct),
                _saved(item.output_tokens_saved_pct),
                _points(item.accuracy_change_pts),
                _points(item.completeness_change_pts),
                _saved(item.cost_per_correct_saved_pct),
            ]
        )
    return _table(
        [
            "NeuroRoute", "Cost", "Median latency", "P95 latency", "Total tokens", "Input tokens",
            "Output tokens", "Accuracy", "Completeness", "Cost per correct answer",
        ],  # fmt: skip
        rows,
    )


def render_markdown(report: CompetitiveReport, notes: Optional[str] = None) -> str:
    """The benchmark as a Markdown report. Every figure comes from ``report``."""
    summary = report.summary
    everything = summary.scopes.get(ALL, {})
    paired = summary.scopes.get(PAIRED, {})
    by_query: Dict[str, Dict[str, RunRecord]] = {}
    for record in report.records:
        by_query.setdefault(record.query_id, {})[record.approach] = record
    questions = {item.id: item for item in report.queries}

    lines: List[str] = [
        "# NeuroRoute competitive benchmark",
        "",
        f"Generated {report.generated_at:%Y-%m-%d %H:%M} UTC from "
        + ("live API calls. " if report.live else "scripted (not live) model replies. ")
        +
        f"{summary.questions} questions, three approaches, one run each "
        f"({len(report.records)} runs). Every figure below is computed from "
        f"`{RAW_JSON}`; nothing is typed in by hand.",
        "",
        "## What was compared",
        "",
    ]
    lines += _table(
        ["Approach", "What it does"],
        [[LABELS[name], text] for name, text in report.approaches.items()],
    )
    lines += _table(
        ["Tier", "Model", "Input $/M tokens", "Output $/M tokens"],
        [
            [
                tier,
                f"`{model_id}`",
                report.prices_per_million.get(model_id, {}).get("input", "-"),
                report.prices_per_million.get(model_id, {}).get("output", "-"),
            ]
            for tier, model_id in report.models.items()
        ],
    )

    for scope, approaches in ((ALL, everything), (PAIRED, paired)):
        count = summary.questions if scope == ALL else len(summary.paired_questions)
        lines += [f"## {SCOPE_TITLES[scope]} ({count})", ""]
        if scope == ALL:
            lines += [
                "A run that produced no answer counts as not answered and as incorrect; "
                "whatever it cost is still in the totals. Latency covers answered runs only.",
                "",
            ]
        else:
            lines += [
                "Only questions that all three approaches answered, so the three columns "
                "describe exactly the same questions.",
                "",
            ]
        lines += _scope_table(approaches)
        lines += _comparison_table([item for item in summary.comparisons if item.scope == scope])

    lines += ["## Tokens (all attempted questions)", ""]
    lines += _table(
        ["Approach", "Input", "Output", "Total", "Model calls"],
        [
            [
                item.label,
                f"{item.input_tokens:,}",
                f"{item.output_tokens:,}",
                f"{item.total_tokens:,}",
                item.model_calls,
            ]
            for item in everything.values()
        ],
    )

    lines += ["## Reliability (all attempted questions)", ""]
    lines += _table(
        [
            "Approach", "Success rate", "Failed runs", "Failed model calls",
            "Calls retried by the SDK", "Questions escalated", "Fallback answers",
        ],  # fmt: skip
        [
            [
                item.label,
                _percent(item.success_rate_pct),
                item.failed,
                item.failed_calls,
                item.retried_calls,
                item.escalated_runs,
                item.fallback_runs,
            ]
            for item in everything.values()
        ],
    )
    if summary.failures:
        lines += ["Runs that produced no answer:", ""]
        lines += [f"- `{key}`: {reason}" for key, reason in summary.failures.items()]
        lines += [""]
    failed_calls = [
        f"- `{record.query_id}/{record.approach}`: {failure}"
        for record in report.records
        for failure in record.failed_calls
    ]
    if failed_calls:
        lines += ["Model calls that failed (including ones recovered from):", ""] + failed_calls + [""]

    lines += [
        "## Latency without resent calls (all attempted questions)",
        "",
        "Some calls had to be sent again by the provider SDK (a rate limit, timeout or server "
        "error; the SDK waits before it resends, and that wait is inside the latency above). "
        "This table leaves those runs out to show latency when the provider was not pushing "
        "back. It is a second view, not a replacement: the tables above include every run.",
        "",
    ]
    lines += _table(
        ["Approach", "Runs resent", "Runs left", "Median latency", "P95 latency", "Mean latency"],
        [
            [
                item.label,
                f"{item.retried_runs} of {item.succeeded}",
                item.latency_without_retries.runs,
                _ms(item.latency_without_retries.median_ms),
                _ms(item.latency_without_retries.p95_ms),
                _ms(item.latency_without_retries.mean_ms),
            ]
            for item in everything.values()
        ],
    )

    if summary.neuroroute_verdicts:
        lines += [
            "## NeuroRoute's own verdict against the independent marks",
            "",
            "NeuroRoute labels each answer it returns (accepted, low confidence, incomplete, "
            "...). The label played no part in the marking; this table checks the label "
            "against the marks. The two baselines return every answer without any label.",
            "",
        ]
        lines += _table(
            ["NeuroRoute's label", "Marked correct", "Marked wrong"],
            [
                [label.replace("_", " "), cell.get("correct", 0), cell.get("wrong", 0)]
                for label, cell in summary.neuroroute_verdicts.items()
            ],
        )

    lines += ["## Resource use (all attempted questions)", ""]
    model_ids = list(report.models.values())
    lines += _table(
        ["Approach"]
        + [f"Calls to `{model_id}`" for model_id in model_ids]
        + ["Retrieval ran", "Passages in prompt", "Calculator", "Verifier"],
        [
            [item.label]
            + [item.model_usage.get(model_id, ModelUsage()).calls for model_id in model_ids]
            + [
                f"{item.retrieval_runs}/{item.attempted}",
                f"{item.retrieval_used_runs}/{item.attempted} runs, {item.passages_used} passages",
                f"{item.tool_runs}/{item.attempted}",
                f"{item.verifier_runs}/{item.attempted}",
            ]
            for item in everything.values()
        ],
    )
    lines += ["Tokens and cost by model:", ""]
    lines += _table(
        ["Approach", "Model", "Calls", "Input tokens", "Output tokens", "Cost"],
        [
            [
                item.label,
                f"`{model_id}`",
                used.calls,
                f"{used.input_tokens:,}",
                f"{used.output_tokens:,}",
                _money(used.cost_usd),
            ]
            for item in everything.values()
            for model_id, used in item.model_usage.items()
        ],
    )
    lines += ["Which model wrote the returned answer:", ""]
    lines += _table(
        ["Approach"] + [f"`{model_id}`" for model_id in model_ids],
        [
            [item.label] + [item.answer_models.get(model_id, 0) for model_id in model_ids]
            for item in everything.values()
        ],
    )
    router = everything.get(NEUROROUTE)
    if router and router.routes:
        lines += ["NeuroRoute's final route per question:", ""]
        lines += _table(
            ["Route", "Questions"],
            sorted(router.routes.items(), key=lambda pair: -pair[1]),
        )

    lines += ["## By category (all attempted questions)", ""]
    category_rows = []
    for category, cells in summary.by_category.items():
        for approach in APPROACHES:
            cell = cells[approach]
            category_rows.append(
                [
                    category,
                    LABELS[approach],
                    f"{cell.correct}/{cell.questions}",
                    _percent(cell.mean_completeness_pct),
                    _money(cell.mean_cost_usd),
                    _ms(cell.median_latency_ms),
                ]
            )
    lines += _table(
        ["Category", "Approach", "Correct", "Completeness", "Cost / question", "Median latency"],
        category_rows,
    )

    lines += ["## Per question", ""]
    per_query = []
    for query_id, runs in by_query.items():
        ours = runs.get(NEUROROUTE)
        per_query.append(
            [
                query_id,
                questions[query_id].category if query_id in questions else "",
                *[_mark(runs.get(approach)) for approach in APPROACHES],
                " > ".join(ours.routes) if ours else "-",
                *[
                    f"{runs[approach].cost_usd:.6f}" if approach in runs else "-"
                    for approach in APPROACHES
                ],
                *[
                    f"{runs[approach].latency_ms:,.0f}" if approach in runs else "-"
                    for approach in APPROACHES
                ],
            ]
        )
    lines += _table(
        ["ID", "Category"]
        + [LABELS[approach] for approach in APPROACHES]
        + ["NeuroRoute route"]
        + [f"{LABELS[approach]} $" for approach in APPROACHES]
        + [f"{LABELS[approach]} ms" for approach in APPROACHES],
        per_query,
    )
    lines += ["The questions:", ""]
    lines += [f"- **{item.id}** ({item.category}): {item.query}" for item in report.queries]
    lines += [""]

    lines += ["## Where the answers were marked wrong", ""]
    wrong = [record for record in report.records if record.success and not record.evaluation.correct]
    if not wrong:
        lines += ["No answered run was marked wrong.", ""]
    for record in wrong:
        mark = record.evaluation
        detail = []
        if mark.facts_missing:
            detail.append("missing: " + "; ".join(mark.facts_missing))
        if mark.forbidden_found:
            detail.append("contains: " + "; ".join(mark.forbidden_found))
        lines.append(f"- `{record.query_id}` {LABELS[record.approach]} - " + " | ".join(detail))
    if wrong:
        lines.append("")
    for comparison in summary.comparisons:
        if comparison.scope != ALL:
            continue
        lines.append(
            f"Against {LABELS[comparison.baseline]}: NeuroRoute was marked wrong where the "
            f"baseline was right on {len(comparison.neuroroute_worse)} question(s)"
            + (f" ({', '.join(comparison.neuroroute_worse)})" if comparison.neuroroute_worse else "")
            + f", and right where the baseline was wrong or failed on "
            f"{len(comparison.neuroroute_better)}"
            + (f" ({', '.join(comparison.neuroroute_better)})" if comparison.neuroroute_better else "")
            + "."
        )
    lines.append("")

    counts = summary.order_counts
    lines += [
        "## Method",
        "",
        "- **Same questions, same prompt.** All three approaches go through the same answer "
        "prompt, executor and model client. The baselines get the default output allowance; "
        "NeuroRoute sets its own within its budget "
        f"(${report.settings.get('budget_max_cost_usd')} per question).",
        "- **Marking.** `app/tracking/rubrics.py` holds, for each question, the key facts a "
        "correct answer must state, extra facts that count toward completeness, and claims "
        "that make an answer wrong. It was written from the sample documents and standard "
        "references before the run and applied identically to every answer by pattern "
        "matching. No model marks anything, and NeuroRoute's confidence score is not used. "
        f"Rubric fingerprint (SHA-256): `{report.rubric_fingerprint}`.",
        "- **Order.** " + report.order_policy + " Times each approach ran first / second / "
        "third: "
        + "; ".join(
            f"{LABELS[approach]} {'/'.join(str(n) for n in counts.get(approach, []))}"
            for approach in APPROACHES
        )
        + ".",
        f"- **Waiting.** {report.pause_s:g} s before every run, the same for all approaches, to "
        "stay inside the provider's rate limits. The benchmark took "
        f"{report.duration_s:,.0f} s in all, of which {report.paused_s:,.0f} s was that waiting "
        f"and {report.inference_s:,.0f} s was measured inference. No latency figure contains "
        "any waiting; a call the SDK had to retry does include the SDK's own wait.",
        "- **Latency.** One stopwatch around the whole approach: for NeuroRoute that includes "
        "estimation, retrieval, every attempt and verification. The retriever's query cache "
        "is cleared before every run.",
        "- **Cost.** Tokens reported by the provider multiplied by the list prices above. "
        "Hidden reasoning tokens are part of the output tokens.",
        "- **P95** uses linear interpolation; with this few questions it is close to the "
        "slowest run.",
        "",
        "## Limits of this benchmark",
        "",
        f"- {summary.questions} questions and one run each: differences of one or two "
        "questions are within noise, and latency depends on provider load at the time.",
        "- Pattern marking checks that the right facts are stated and wrong ones are not. It "
        "does not judge reasoning quality or style, and on the open-ended questions (B10, B11) "
        "it only checks that the core points are covered.",
        "- The always-small baseline has no retrieval by definition, so it cannot know the "
        "sample documents; its score on document questions shows that, not model quality.",
        "- The knowledge base is five short sample documents. Retrieval is easy here.",
        "- Costs are list-price estimates from token counts, not an invoice.",
        "",
    ]
    if notes and notes.strip():
        lines += ["## Analyst notes", "", notes.strip(), ""]
    lines += [
        "## Reproduce",
        "",
        "```",
        f"python run.py compete --pause {report.pause_s:g}    # live run, rewrites these files",
        "python run.py compete --report-only   # rebuild the report from the saved raw results",
        "```",
        "",
        f"Files: `{RAW_JSON}` (every answer, mark and metric), `{RUNS_CSV}` (one row per run), "
        f"`{SUMMARY_JSON}` and `{SUMMARY_CSV}` (aggregates), `history/` (dated raw copies).",
        "",
    ]
    return "\n".join(lines)
