"""Cost, latency and token tracking.

``MetricsTracker`` keeps one compact record per routed query and turns the
records into totals, averages and the comparison against the fixed baseline
pipeline (retrieval + large model for every query).

    tracker = MetricsTracker()
    tracker.record(response)        # a FinalResponse from NeuroRouter.route()
    tracker.summary()               # MetricsSummary (totals, averages, savings)
    tracker.savings()               # Savings (NeuroRoute vs the fixed pipeline)
    tracker.print_summary()         # rich tables in the terminal

Records are kept in memory only. They are small (no answers or prompts), so
the tracker can hold many of them.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

from pydantic import Field
from rich.console import Console
from rich.table import Table

from app.config import ModelTier
from app.models.schemas import (
    ComplexityEstimate,
    ComplexityLevel,
    EscalationAction,
    FinalResponse,
    NeuroRouteModel,
    NodeStatus,
    RiskLevel,
    TerminationReason,
)

#: Marker placed between attempts in a recorded path.
ESCALATION_MARKER = "escalate"


def saved_pct(ours: float, baseline: float) -> Optional[float]:
    """Return how much smaller ``ours`` is than ``baseline``, in percent.

    Positive means NeuroRoute used less. ``None`` when there is no baseline
    to compare with.
    """
    if baseline <= 0:
        return None
    return (1 - ours / baseline) * 100


def query_category(estimate: ComplexityEstimate) -> str:
    """Name the kind of query from what the estimator found, never from its text.

    ``"calculation"`` (a tool applies), ``"documents"`` (the knowledge base is
    read, or the question depends on it) or ``"general"``.
    """
    if estimate.needs_tools:
        return "calculation"
    if estimate.needs_retrieval or estimate.document_dependent:
        return "documents"
    return "general"


def failed_model_calls(response: FinalResponse) -> int:
    """Count the model calls that were sent and failed (provider errors)."""
    return sum(
        1
        for record in response.attempts
        for result in record.execution.node_results
        if result.status is NodeStatus.FAILED and result.model_id and result.error_kind != "budget"
    )


def describe_path(response: FinalResponse) -> List[str]:
    """Return the components that ran, in order, e.g. ``["Document retrieval",
    "Small model (GPT-OSS 20B)"]``. Attempts are separated by ``"escalate"``."""
    steps: List[str] = []
    for record in response.attempts:
        if steps:
            steps.append(ESCALATION_MARKER)
        for result in record.execution.node_results:
            if result.status is NodeStatus.SKIPPED:
                continue
            steps.append(record.graph.get_node(result.node_id).name)
    return steps


# --------------------------------------------------------------------------- #
# Records and summaries
# --------------------------------------------------------------------------- #


class RequestMetrics(NeuroRouteModel):
    """What one routed query cost and how it was handled."""

    request_id: str
    query: str
    created_at: datetime

    # How the query was classified.
    complexity_level: ComplexityLevel
    complexity_score: float
    risk: RiskLevel
    category: str = Field(default="general", description="calculation, documents or general.")

    # The path taken.
    routes: List[str] = Field(description="Route name of each attempt, in order.")
    path: List[str] = Field(description="Components that ran, in order.")
    models_used: List[str] = Field(default_factory=list)
    start_tier: Optional[ModelTier] = Field(
        default=None, description="Model that wrote the first attempt's answer."
    )
    final_tier: Optional[ModelTier] = None
    escalations: int = 0
    fallbacks: int = 0
    failed_calls: int = Field(default=0, description="Model calls that failed at the provider.")
    #: True when historical feedback changed the first route (see FeedbackDecision).
    feedback_influenced: bool = False

    # The outcome.
    answered: bool = Field(description="False when no attempt produced an answer.")
    confidence: float
    confidence_threshold: float
    accepted: bool = Field(description="True when the answer passed the confidence check (score and blockers).")
    termination_reason: TerminationReason
    # The first attempt on its own. ``accepted`` above is the final answer, which
    # may come from a stronger model after an escalation. Both are the router's
    # own (heuristic) confidence check, not verified correctness. ``None`` when
    # the response has no attempt (nothing is guessed).
    first_attempt_accepted: Optional[bool] = Field(
        default=None,
        description="The first attempt passed the confidence check and was accepted without a retry.",
    )
    first_attempt_reliability: Optional[float] = Field(
        default=None, description="The confidence check's score for the first attempt."
    )
    escalated: bool = Field(default=False, description="At least one escalation to a stronger route.")

    # What it cost.
    cost_usd: float
    latency_ms: float
    tokens: int

    # The fixed pipeline on the same query (only when a comparison was run).
    baseline_name: Optional[str] = None
    baseline_cost_usd: Optional[float] = None
    baseline_latency_ms: Optional[float] = None
    baseline_tokens: Optional[int] = None
    cost_saved_pct: Optional[float] = None
    latency_saved_pct: Optional[float] = None

    @property
    def has_baseline(self) -> bool:
        return self.baseline_cost_usd is not None

    @classmethod
    def from_response(cls, response: FinalResponse) -> "RequestMetrics":
        """Reduce a full response to the numbers worth keeping."""
        baseline = response.baseline
        first = response.attempts[0] if response.attempts else None
        return cls(
            request_id=response.request_id,
            query=response.query,
            created_at=response.created_at,
            complexity_level=response.complexity.level,
            complexity_score=response.complexity.score,
            risk=response.complexity.risk,
            category=query_category(response.complexity),
            routes=[record.graph.route_name for record in response.attempts],
            path=describe_path(response),
            models_used=list(response.models_used),
            start_tier=(
                response.attempts[0].graph.get_node(response.attempts[0].graph.output_node_id).tier
                if response.attempts
                else None
            ),
            final_tier=response.final_tier,
            escalations=response.escalation_count,
            fallbacks=response.fallback_count,
            failed_calls=failed_model_calls(response),
            feedback_influenced=bool(response.feedback and response.feedback.influenced),
            answered=bool(response.answer),
            confidence=response.confidence.overall,
            confidence_threshold=response.confidence.threshold,
            accepted=response.confidence.passed,
            termination_reason=response.termination_reason,
            first_attempt_accepted=(
                None
                if first is None
                else bool(first.confidence.passed and first.decision.action is EscalationAction.ACCEPT)
            ),
            first_attempt_reliability=None if first is None else first.confidence.overall,
            escalated=response.escalation_count > 0,
            cost_usd=response.total_cost_usd,
            latency_ms=response.total_latency_ms,
            tokens=response.usage.total_tokens,
            baseline_name=baseline.baseline_name if baseline else None,
            baseline_cost_usd=baseline.baseline_cost_usd if baseline else None,
            baseline_latency_ms=baseline.baseline_latency_ms if baseline else None,
            baseline_tokens=baseline.baseline_tokens if baseline else None,
            cost_saved_pct=(
                saved_pct(response.total_cost_usd, baseline.baseline_cost_usd) if baseline else None
            ),
            latency_saved_pct=(
                saved_pct(response.total_latency_ms, baseline.baseline_latency_ms)
                if baseline
                else None
            ),
        )


class Savings(NeuroRouteModel):
    """NeuroRoute against the fixed pipeline, over the queries where both ran."""

    compared_requests: int = 0
    neuroroute_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    cost_saved_usd: float = 0.0
    cost_saved_pct: Optional[float] = Field(
        default=None, description="Positive = NeuroRoute was cheaper. None = nothing compared."
    )
    neuroroute_avg_latency_ms: float = 0.0
    baseline_avg_latency_ms: float = 0.0
    latency_saved_pct: Optional[float] = Field(
        default=None, description="Positive = NeuroRoute was faster. None = nothing compared."
    )


class MetricsSummary(NeuroRouteModel):
    """Totals and averages over every recorded query."""

    requests: int = 0
    answered: int = 0
    failed: int = 0

    # Averages are taken over answered queries.
    total_cost_usd: float = 0.0
    avg_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    total_tokens: int = 0
    avg_tokens: float = 0.0
    avg_confidence: float = 0.0
    accepted: int = Field(default=0, description="Answers that passed the confidence check.")

    escalated_requests: int = 0
    total_escalations: int = 0

    #: First route chosen -> number of queries.
    route_counts: Dict[str, int] = Field(default_factory=dict)
    #: Complexity level -> number of queries.
    level_counts: Dict[str, int] = Field(default_factory=dict)
    #: Model ID -> number of queries that used it.
    model_counts: Dict[str, int] = Field(default_factory=dict)

    savings: Savings = Field(default_factory=Savings)


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #


class MetricsTracker:
    """In-memory store of completed queries and their costs.

    Safe to share between threads: the FastAPI server records from several
    request threads at once.
    """

    def __init__(self, max_records: int = 1000) -> None:
        """
        Args:
            max_records: Oldest records are dropped once this many are stored.
        """
        self._records: Deque[RequestMetrics] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Recording
    # ------------------------------------------------------------------ #

    def record(self, response: FinalResponse) -> RequestMetrics:
        """Store one finished query and return its compact record."""
        metrics = RequestMetrics.from_response(response)
        with self._lock:
            self._records.append(metrics)
        return metrics

    def records(self, limit: Optional[int] = None) -> List[RequestMetrics]:
        """Return the stored records, oldest first (the last ``limit`` if given)."""
        with self._lock:
            items = list(self._records)
        return items[-limit:] if limit else items

    def reset(self) -> None:
        """Forget every record."""
        with self._lock:
            self._records.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    # ------------------------------------------------------------------ #
    # Aggregation
    # ------------------------------------------------------------------ #

    def savings(self) -> Savings:
        """Compare NeuroRoute with the fixed pipeline.

        Only queries where both produced an answer are counted, and the
        percentages come from the totals, so one expensive query weighs
        more than one cheap query (as it does on a real bill).
        """
        compared = [item for item in self.records() if item.answered and item.has_baseline]
        if not compared:
            return Savings()

        ours_cost = sum(item.cost_usd for item in compared)
        base_cost = sum(item.baseline_cost_usd or 0.0 for item in compared)
        ours_latency = sum(item.latency_ms for item in compared)
        base_latency = sum(item.baseline_latency_ms or 0.0 for item in compared)
        count = len(compared)
        return Savings(
            compared_requests=count,
            neuroroute_cost_usd=ours_cost,
            baseline_cost_usd=base_cost,
            cost_saved_usd=base_cost - ours_cost,
            cost_saved_pct=saved_pct(ours_cost, base_cost),
            neuroroute_avg_latency_ms=ours_latency / count,
            baseline_avg_latency_ms=base_latency / count,
            latency_saved_pct=saved_pct(ours_latency, base_latency),
        )

    def summary(self) -> MetricsSummary:
        """Return totals, averages and the savings against the fixed pipeline."""
        items = self.records()
        answered = [item for item in items if item.answered]
        count = len(answered)

        model_counts: Counter[str] = Counter()
        for item in items:
            model_counts.update(item.models_used)

        return MetricsSummary(
            requests=len(items),
            answered=count,
            failed=len(items) - count,
            total_cost_usd=sum(item.cost_usd for item in items),
            avg_cost_usd=sum(item.cost_usd for item in answered) / count if count else 0.0,
            avg_latency_ms=sum(item.latency_ms for item in answered) / count if count else 0.0,
            total_tokens=sum(item.tokens for item in items),
            avg_tokens=sum(item.tokens for item in answered) / count if count else 0.0,
            avg_confidence=sum(item.confidence for item in answered) / count if count else 0.0,
            accepted=sum(1 for item in answered if item.accepted),
            escalated_requests=sum(1 for item in items if item.escalations > 0),
            total_escalations=sum(item.escalations for item in items),
            route_counts=dict(Counter(item.routes[0] for item in items if item.routes)),
            level_counts=dict(Counter(item.complexity_level.value for item in items)),
            model_counts=dict(model_counts),
            savings=self.savings(),
        )

    # ------------------------------------------------------------------ #
    # Terminal output
    # ------------------------------------------------------------------ #

    def print_summary(self, console: Optional[Console] = None, recent: int = 10) -> None:
        """Print the summary and the most recent queries as rich tables."""
        console = console or Console()
        summary = self.summary()
        if summary.requests == 0:
            console.print("[yellow]No queries recorded yet.[/yellow]")
            return

        totals = Table(title="NeuroRoute metrics", show_header=False)
        totals.add_column("Metric", style="bold")
        totals.add_column("Value", justify="right")
        totals.add_row("Queries", f"{summary.requests} ({summary.failed} failed)")
        totals.add_row("Total cost", f"${summary.total_cost_usd:.6f}")
        totals.add_row("Average cost", f"${summary.avg_cost_usd:.6f}")
        totals.add_row("Average latency", f"{summary.avg_latency_ms:.0f} ms")
        totals.add_row("Average tokens", f"{summary.avg_tokens:.0f}")
        totals.add_row("Average confidence", f"{summary.avg_confidence:.2f}")
        totals.add_row("Accepted answers", f"{summary.accepted} of {summary.answered}")
        totals.add_row(
            "Escalated queries",
            f"{summary.escalated_requests} ({summary.total_escalations} escalations)",
        )
        totals.add_row(
            "First route chosen",
            ", ".join(f"{name} x{count}" for name, count in sorted(summary.route_counts.items())),
        )
        console.print(totals)

        savings = summary.savings
        if savings.compared_requests:
            table = Table(
                title=f"NeuroRoute vs fixed pipeline ({savings.compared_requests} queries compared)"
            )
            for column in ("", "NeuroRoute", "Fixed pipeline", "Saved"):
                table.add_column(column, justify="left" if not column else "right")
            table.add_row(
                "Total cost",
                f"${savings.neuroroute_cost_usd:.6f}",
                f"${savings.baseline_cost_usd:.6f}",
                format_saved(savings.cost_saved_pct),
            )
            table.add_row(
                "Average latency",
                f"{savings.neuroroute_avg_latency_ms:.0f} ms",
                f"{savings.baseline_avg_latency_ms:.0f} ms",
                format_saved(savings.latency_saved_pct),
            )
            console.print(table)

        rows = Table(title=f"Last {min(recent, summary.requests)} queries")
        for column in ("Query", "Level", "Route", "Esc.", "Conf.", "Cost $", "ms", "Saved"):
            rows.add_column(column, overflow="ellipsis", no_wrap=(column != "Query"))
        for item in self.records(limit=recent):
            rows.add_row(
                item.query[:60],
                item.complexity_level.value,
                " > ".join(item.routes),
                str(item.escalations),
                f"{item.confidence:.2f}",
                f"{item.cost_usd:.6f}",
                f"{item.latency_ms:.0f}",
                format_saved(item.cost_saved_pct),
            )
        console.print(rows)


def format_saved(value: Optional[float]) -> str:
    """Format a saving for the terminal: green when positive, red when negative."""
    if value is None:
        return "-"
    colour = "green" if value >= 0 else "red"
    return f"[{colour}]{value:+.0f}%[/{colour}]"
