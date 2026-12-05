"""FastAPI application for NeuroRoute.

Endpoints
---------
GET  /health   - is the service up, and is a Groq key configured?
GET  /models   - the three model tiers with prices and speeds
POST /route    - route one query through the full pipeline
GET  /metrics  - cost, latency and savings for the queries routed so far
GET  /benchmark - the latest saved benchmark results
GET  /feedback  - the performance history used by feedback-driven optimization
POST /feedback/verdict - mark a recent answer as verified correct or wrong
DELETE /feedback - forget the performance history

Run with:  python run.py api      (or: uvicorn app.main:app --reload)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, status

from app import __version__
from app.config import TIER_ORDER, ModelConfig, get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import (
    FinalResponse,
    HealthResponse,
    NeuroRouteModel,
    QueryRequest,
    TerminationReason,
)
from app.tracking.benchmark import BenchmarkReport, load_report
from app.tracking.feedback import FeedbackState
from app.tracking.metrics import MetricsSummary, MetricsTracker, RequestMetrics

app = FastAPI(
    title="NeuroRoute",
    description=(
        "Self-optimizing AI inference architecture: designs a computational "
        "pathway for every query."
    ),
    version=__version__,
)


@lru_cache(maxsize=1)
def get_router() -> NeuroRouter:
    """Create the router once and reuse it for every request.

    Reusing it keeps the Groq client, the vector store and the embedding
    model loaded between requests.
    """
    return NeuroRouter()


@lru_cache(maxsize=1)
def get_tracker() -> MetricsTracker:
    """One tracker for the whole server, so /metrics covers every request."""
    return MetricsTracker()


class MetricsReport(NeuroRouteModel):
    """Response of GET /metrics."""

    summary: MetricsSummary
    recent: List[RequestMetrics]


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Report service status and which model sits behind each tier."""
    settings = get_settings()
    return HealthResponse(
        version=__version__,
        groq_key_configured=settings.has_groq_key,
        models={tier.value: settings.get_model(tier).model_id for tier in TIER_ORDER},
    )


@app.get("/models", response_model=List[ModelConfig], tags=["system"])
def list_models() -> List[ModelConfig]:
    """Return the model tiers, cheapest first."""
    settings = get_settings()
    return [settings.get_model(tier) for tier in TIER_ORDER]


@app.post("/route", response_model=FinalResponse, tags=["routing"])
def route_query(
    request: QueryRequest,
    router: NeuroRouter = Depends(get_router),
    tracker: MetricsTracker = Depends(get_tracker),
) -> FinalResponse:
    """Route a query: estimate -> graph -> execute -> confidence -> escalate.

    The response contains the answer plus the complete path taken, with
    tokens, cost and latency for every step.
    """
    response = router.route(request)
    if response.termination_reason is TerminationReason.ERROR and not response.answer:
        # No attempt produced an answer. Report why instead of an empty 200.
        error = response.attempts[-1].execution.error if response.attempts else None
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"No model could answer the query. Last error: {error or 'unknown'}",
        )
    tracker.record(response)
    return response


@app.get("/metrics", response_model=MetricsReport, tags=["metrics"])
def metrics(limit: int = 50, tracker: MetricsTracker = Depends(get_tracker)) -> MetricsReport:
    """Totals, averages and savings for the queries routed since the server started."""
    return MetricsReport(summary=tracker.summary(), recent=tracker.records(limit=max(1, limit)))


class Verdict(NeuroRouteModel):
    """Body of POST /feedback/verdict."""

    request_id: str
    correct: bool


@app.get("/feedback", response_model=FeedbackState, tags=["feedback"])
def feedback_state(
    session_id: Optional[str] = None, router: NeuroRouter = Depends(get_router)
) -> FeedbackState:
    """The performance history: numbers and labels only, never query text.

    Feedback-driven optimization is off unless ``FEEDBACK_OPTIMIZATION=1`` is
    set or a request sends ``feedback_optimization: true``. With
    ``session_id``, the history of that session's uploaded documents is
    included; no other session's is.
    """
    return router.feedback.snapshot(session_id)


@app.post("/feedback/verdict", tags=["feedback"])
def feedback_verdict(verdict: Verdict, router: NeuroRouter = Depends(get_router)) -> Dict[str, str]:
    """Mark a recent answer as verified correct or wrong.

    Verified answers are counted apart from the router's own (heuristic)
    confidence check.
    """
    if not router.feedback.record_verdict(verdict.request_id, verdict.correct):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No recent query with this request_id was recorded with feedback switched on.",
        )
    return {"status": "recorded"}


@app.delete("/feedback", tags=["feedback"])
def feedback_reset(router: NeuroRouter = Depends(get_router)) -> Dict[str, str]:
    """Forget the whole performance history, every pause and every preference.

    The history is shared by every caller, so this is an administrator control:
    refused (403) unless ADMIN_CONTROLS=1 is set on the server.
    """
    if not get_settings().usage.admin_controls:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Resetting the shared history is an administrator control (ADMIN_CONTROLS=1).",
        )
    router.feedback.reset()
    return {"status": "reset"}


@app.get("/benchmark", response_model=BenchmarkReport, tags=["metrics"])
def benchmark_results() -> BenchmarkReport:
    """The latest saved benchmark (run it with: python run.py benchmark)."""
    report = load_report()
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No benchmark results yet. Run: python run.py benchmark",
        )
    return report
