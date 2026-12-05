"""Integration tests: the full pipeline on a simple, a moderate and a complex query.

The LLM and the retriever are test doubles (see ``tests/fakes.py``), so these
tests check the routing logic end to end without calling Groq. For a run
against the real API, see ``tests/test_live.py`` and ``python run.py demo``.
"""

from __future__ import annotations

from typing import Iterator, Optional

import pytest
from fastapi.testclient import TestClient

from app.config import ModelTier
from app.core.pipeline import NeuroRouter
from app.main import app, get_router
from app.models.schemas import (
    ComplexityLevel,
    FinalResponse,
    NodeType,
    PipelineStage,
    QueryRequest,
    TerminationReason,
)
from tests.fakes import FakeLLM, knowledge_base

SIMPLE_Q = "What is the capital of France?"
MODERATE_Q = (
    "Compare the Pro and Enterprise plans and explain which is better "
    "for a team of 20 with strict uptime needs"
)
COMPLEX_Q = (
    "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
    "design a step-by-step migration strategy, and evaluate the main risks"
)

ANSWERS = {
    SIMPLE_Q: "The capital of France is Paris.",
    MODERATE_Q: (
        "Enterprise is the better fit: it commits to 99.99% monthly uptime, against 99.9% "
        "on the Pro plan, and Enterprise customers get support at all hours."
    ),
    COMPLEX_Q: (
        "A monolith is simpler to build, test and deploy for a small team, while microservices "
        "add operational overhead in exchange for independent scaling and releases. Migrate in "
        "steps: first modularise the monolith, then extract one low-risk service behind an API, "
        "then add monitoring before extracting more. The main risks are distributed-system "
        "failures, data consistency across services and a higher operations workload."
    ),
}


def confident(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
    """Every model answers well and the verifier agrees."""
    if node_type is NodeType.VERIFIER:
        return "SCORE: 92\nREASON: The answer is correct and complete."
    for question, answer in ANSWERS.items():
        if question in prompt:
            return f"{answer}\nCONFIDENCE: 93"
    return "OK.\nCONFIDENCE: 90"


def route(query: str, responder=confident, **options) -> FinalResponse:
    router = NeuroRouter(llm=FakeLLM(responder), retriever=knowledge_base())
    return router.route(QueryRequest(query=query, **options))


# --------------------------------------------------------------------------- #
# The three sample queries
# --------------------------------------------------------------------------- #


def test_simple_query_uses_only_the_small_model() -> None:
    response = route(SIMPLE_Q)

    assert response.complexity.level is ComplexityLevel.SIMPLE
    assert response.attempts[0].graph.route_name == "direct_small"
    assert response.components_used == [NodeType.MODEL]
    assert response.final_tier is ModelTier.SMALL
    assert response.answer == ANSWERS[SIMPLE_Q]
    assert response.escalation_count == 0
    assert response.termination_reason is TerminationReason.CONFIDENCE_MET
    assert response.confidence.passed


def test_moderate_query_uses_retrieval_and_the_medium_model() -> None:
    response = route(MODERATE_Q)

    assert response.complexity.level is ComplexityLevel.MODERATE
    assert response.complexity.needs_retrieval
    assert response.attempts[0].graph.route_name == "rag_medium"
    assert response.components_used == [NodeType.RETRIEVAL, NodeType.MODEL]
    assert response.final_tier is ModelTier.MEDIUM
    assert response.answer == ANSWERS[MODERATE_Q]
    assert response.confidence.signals.retrieval_grounding is not None
    assert response.confidence.passed and response.escalation_count == 0


def test_complex_query_uses_the_large_model_and_a_verifier() -> None:
    response = route(COMPLEX_Q)

    assert response.complexity.level is ComplexityLevel.COMPLEX
    # Nothing in the knowledge base is relevant, so retrieval is skipped.
    assert not response.complexity.needs_retrieval
    assert response.attempts[0].graph.route_name == "large+verifier"
    assert response.components_used == [NodeType.MODEL, NodeType.VERIFIER]
    assert response.final_tier is ModelTier.LARGE
    assert len(response.models_used) == 2  # large model answers, medium model verifies
    assert response.confidence.signals.verifier_agreement == 0.92
    assert response.confidence.passed


def test_cost_grows_with_complexity_and_totals_match_the_path() -> None:
    simple, moderate, hard = route(SIMPLE_Q), route(MODERATE_Q), route(COMPLEX_Q)
    assert simple.total_cost_usd < moderate.total_cost_usd < hard.total_cost_usd

    for response in (simple, moderate, hard):
        # The timeline covers every stage, in order, and accounts for all spending.
        stages = [step.stage for step in response.path]
        assert stages[0] is PipelineStage.ESTIMATION
        assert stages[1] is PipelineStage.GRAPH_GENERATION
        assert PipelineStage.EXECUTION in stages and PipelineStage.CONFIDENCE_CHECK in stages
        assert stages[-1] is PipelineStage.TERMINATION
        assert [step.step for step in response.path] == list(range(1, len(response.path) + 1))
        assert sum(step.cost_usd for step in response.path) == pytest.approx(response.total_cost_usd)
        assert sum(step.tokens for step in response.path) == response.usage.total_tokens
        assert response.total_latency_ms > 0


# --------------------------------------------------------------------------- #
# Escalation and termination
# --------------------------------------------------------------------------- #


def test_low_confidence_escalates_to_a_stronger_model() -> None:
    def small_model_is_unsure(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 95\nREASON: Correct."
        if tier is ModelTier.SMALL:
            return "I'm not sure, it is probably Lyon.\nCONFIDENCE: 35"
        return "The capital of France is Paris.\nCONFIDENCE: 97"

    response = route(SIMPLE_Q, responder=small_model_is_unsure)

    assert response.escalation_count == 1
    first, second = response.attempts
    assert first.graph.route_name == "direct_small" and not first.confidence.passed
    assert second.graph.route_name == "medium+verifier" and second.confidence.passed
    assert response.final_tier is ModelTier.MEDIUM
    assert response.answer == "The capital of France is Paris."
    assert response.termination_reason is TerminationReason.CONFIDENCE_MET
    assert PipelineStage.ESCALATION in [step.stage for step in response.path]
    # Both attempts are paid for.
    assert response.total_cost_usd == pytest.approx(
        first.execution.cost_usd + second.execution.cost_usd
    )


def test_router_stops_at_the_escalation_limit_and_returns_its_best_answer() -> None:
    def never_sure(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 30\nREASON: Unconvincing."
        confidence = {ModelTier.SMALL: 20, ModelTier.MEDIUM: 45, ModelTier.LARGE: 40}[tier]
        return f"It might be {tier.value}.\nCONFIDENCE: {confidence}"

    response = route(SIMPLE_Q, responder=never_sure)

    assert [record.graph.get_node("answer").tier for record in response.attempts] == [
        ModelTier.SMALL,
        ModelTier.MEDIUM,
        ModelTier.LARGE,
    ]
    assert response.escalation_count == 2
    assert response.termination_reason is TerminationReason.MAX_ESCALATIONS_REACHED
    assert not response.confidence.passed
    # The answer returned is the one with the highest confidence, not simply the last.
    best = max(response.attempts, key=lambda record: record.confidence.overall)
    assert response.answer == best.execution.answer


def test_forced_tier_is_used_and_not_escalated() -> None:
    def unsure(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        return "It might be Paris.\nCONFIDENCE: 30"

    response = route(SIMPLE_Q, responder=unsure, force_tier=ModelTier.LARGE)
    assert response.final_tier is ModelTier.LARGE
    assert response.escalation_count == 0
    assert response.termination_reason is TerminationReason.NO_HIGHER_TIER


def test_baseline_comparison_shows_the_saving_on_a_simple_query() -> None:
    response = route(SIMPLE_Q, compare_with_baseline=True)

    assert response.baseline is not None
    assert response.baseline.baseline_name == "fixed-rag-large"
    # The fixed pipeline sends even this question to the large model.
    assert response.baseline.baseline_cost_usd > response.total_cost_usd
    assert response.baseline.cost_saved_pct > 0


def test_provider_failure_ends_with_an_error_and_no_answer() -> None:
    response = route(SIMPLE_Q, responder=lambda tier, prompt, node_type: None)
    assert response.termination_reason is TerminationReason.ERROR
    assert response.answer == ""
    assert not response.confidence.passed


# --------------------------------------------------------------------------- #
# The /route endpoint
# --------------------------------------------------------------------------- #


@pytest.fixture()
def client() -> Iterator[TestClient]:
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_route_endpoint_returns_the_answer_and_the_path(client: TestClient) -> None:
    app.dependency_overrides[get_router] = lambda: NeuroRouter(
        llm=FakeLLM(confident), retriever=knowledge_base()
    )
    reply = client.post("/route", json={"query": MODERATE_Q})

    assert reply.status_code == 200
    body = reply.json()
    assert body["answer"] == ANSWERS[MODERATE_Q]
    assert body["complexity"]["level"] == "moderate"
    assert body["attempts"][0]["graph"]["route_name"] == "rag_medium"
    assert body["confidence"]["passed"] is True
    assert body["total_cost_usd"] > 0
    assert [step["stage"] for step in body["path"]][0] == "complexity_estimation"


def test_route_endpoint_reports_provider_failure_as_502(client: TestClient) -> None:
    app.dependency_overrides[get_router] = lambda: NeuroRouter(
        llm=FakeLLM(lambda tier, prompt, node_type: None), retriever=knowledge_base()
    )
    reply = client.post("/route", json={"query": SIMPLE_Q})
    assert reply.status_code == 502
    assert "Simulated provider failure" in reply.json()["detail"]


def test_route_endpoint_rejects_an_empty_query(client: TestClient) -> None:
    assert client.post("/route", json={"query": "   "}).status_code == 422
