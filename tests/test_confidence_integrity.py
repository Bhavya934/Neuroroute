"""Regression tests: a missing, malformed or untrustworthy signal must never look like confidence.

Covers the confidence parser, the confidence check, the accept/escalate rules
and what the caller is told when an answer could not be accepted.

Every model reply here is scripted. Nothing calls the real API.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

import pytest
from fastapi.testclient import TestClient

from app.components.models import LLMClient
from app.config import ConfidenceThresholds, ModelTier, Settings, get_settings
from app.core.confidence import MISSING_SIGNAL_VALUE, ConfidenceChecker, valid_signal
from app.core.escalator import Escalator
from app.core.executor import parse_score, parse_verifier_score, split_confidence
from app.core.pipeline import NeuroRouter
from app.main import app, get_router
from app.models.schemas import (
    AnswerStatus,
    BudgetConstraints,
    ConfidenceScore,
    EscalationAction,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    PipelineStage,
    QueryRequest,
    RiskLevel,
    TerminationReason,
    VerifierStatus,
)
from tests.fakes import FakeLLM, knowledge_base
from tests.test_models import FakeGroq, make_response

SIMPLE_Q = "What is the capital of France?"
SIMPLE_A = "The capital of France is Paris."
HIGH_RISK_Q = (
    "What is the maximum safe daily dose of ibuprofen for an adult, and when should "
    "someone see a doctor?"
)
HIGH_RISK_A = (
    "For most healthy adults the usual over-the-counter limit is 1,200 mg of ibuprofen per day, "
    "taken as 200 to 400 mg every four to six hours with food. See a doctor if pain lasts more "
    "than ten days, or if there is stomach pain, black stools or swelling."
)
GOOD_VERDICT = "SCORE: 95\nREASON: The answer is correct and complete."


def scripted(answer_tail: str = "\nCONFIDENCE: 97", verdict: Optional[str] = GOOD_VERDICT):
    """Build a responder. ``answer_tail`` follows every answer; ``verdict`` is the verifier's reply."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        if node_type is NodeType.VERIFIER:
            return verdict
        answer = HIGH_RISK_A if HIGH_RISK_Q in prompt else SIMPLE_A
        return f"{answer}{answer_tail}"

    return responder


def route(query: str, responder: Any, settings: Optional[Settings] = None, **options: Any) -> FinalResponse:
    router = NeuroRouter(settings=settings, llm=FakeLLM(responder), retriever=knowledge_base())
    return router.route(QueryRequest(query=query, **options))


def confidence_steps(response: FinalResponse) -> List[str]:
    return [
        step.detail for step in response.path if step.stage is PipelineStage.CONFIDENCE_CHECK
    ]


# --------------------------------------------------------------------------- #
# 1. Missing self-reported confidence
# --------------------------------------------------------------------------- #


def test_missing_self_confidence_counts_as_neutral_not_perfect() -> None:
    response = route(SIMPLE_Q, scripted(answer_tail=""))  # no CONFIDENCE line at all

    first = response.attempts[0]
    assert first.graph.route_name == "direct_small"
    assert first.confidence.signals.self_assessment is None  # nothing was observed
    assert first.confidence.missing_signals == ["self_assessment"]
    # (0.25 * 0.5 + 0.15 * 1.0) / 0.40: the old behaviour scored this answer 1.0.
    assert first.confidence.overall == pytest.approx(0.688, abs=0.001)
    assert not first.confidence.passed
    assert first.decision.action is EscalationAction.ESCALATE
    assert "missing" in first.confidence.reasoning

    # A second opinion can still earn acceptance: the verifier's score makes up for it.
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert response.attempts[-1].confidence.verifier_status is VerifierStatus.VALID
    assert response.confidence.missing_signals == ["self_assessment"]
    assert response.answer == SIMPLE_A


def test_missing_signal_value_is_conservative() -> None:
    assert MISSING_SIGNAL_VALUE == 0.5


# --------------------------------------------------------------------------- #
# 2. Malformed confidence
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "line",
    ["CONFIDENCE: very high", "CONFIDENCE: <whole number from 0 to 100>", "CONFIDENCE:", "CONFIDENCE: nan", "**Confidence:** n/a"],
)
def test_malformed_confidence_is_missing_and_removed_from_the_answer(line: str) -> None:
    answer, confidence = split_confidence(f"{SIMPLE_A}\n{line}")
    assert confidence is None
    assert answer == SIMPLE_A  # the unusable line is not shown to the user


def test_malformed_confidence_does_not_pass_a_simple_route() -> None:
    response = route(SIMPLE_Q, scripted(answer_tail="\nCONFIDENCE: very high"))

    first = response.attempts[0]
    assert first.execution.answer == SIMPLE_A
    assert first.confidence.missing_signals == ["self_assessment"]
    assert not first.confidence.passed


def test_prose_that_mentions_confidence_is_left_alone() -> None:
    text = "We report a 95% interval; statistical confidence: how often it holds.\nIt is wide."
    assert split_confidence(text) == (text, None)
    # Answer text that shares a line with the label is kept.
    assert split_confidence("The answer is 4. CONFIDENCE: 90") == ("The answer is 4.", 0.9)


# --------------------------------------------------------------------------- #
# 3. Out-of-range confidence
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", ["150", "1500", "-5", "101", "100.5", "inf", "1e9", "250%", "12/10", "7/5"])
def test_out_of_range_scores_are_rejected_not_clamped(value: str) -> None:
    assert parse_score(value) is None
    assert split_confidence(f"{SIMPLE_A}\nCONFIDENCE: {value}") == (SIMPLE_A, None)
    assert parse_verifier_score(f"SCORE: {value}\nREASON: fine") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("0", 0.0), ("85", 0.85), ("100", 1.0), ("85%", 0.85), ("85/100", 0.85), ("85 / 100", 0.85),
     ("8.5/10", 0.85), ("0.85", 0.85), ("1.0", 1.0), ("87.5", 0.875), ("**90**", 0.9), ("90.", 0.9)],
)
def test_valid_scores_are_read_as_fractions(value: str, expected: float) -> None:
    assert parse_score(value) == pytest.approx(expected)
    assert split_confidence(f"{SIMPLE_A}\nCONFIDENCE: {value}")[1] == pytest.approx(expected)


def test_out_of_range_confidence_does_not_pass_a_simple_route() -> None:
    response = route(SIMPLE_Q, scripted(answer_tail="\nCONFIDENCE: 150"))

    first = response.attempts[0]
    assert first.confidence.overall < 0.75  # the old behaviour read 150 as 1.0 and accepted
    assert first.confidence.missing_signals == ["self_assessment"]
    assert first.decision.action is EscalationAction.ESCALATE


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.5, "0.9", None, True])
def test_signal_values_must_be_finite_and_between_zero_and_one(value: Any) -> None:
    assert valid_signal(value) is None


def test_checker_ignores_an_invalid_signal_on_a_node_result() -> None:
    """Even if a bad number reached the checker, it is treated as missing."""
    router = NeuroRouter(llm=FakeLLM(scripted()), retriever=knowledge_base())
    request = QueryRequest(query=SIMPLE_Q)
    estimate = router.estimator.estimate(request)
    graph = router.generator.generate(request, estimate)
    execution = router.executor.execute(graph, request)
    answer_node = execution.node_results[-1]
    tampered = execution.model_copy(
        update={
            "node_results": execution.node_results[:-1]
            + [answer_node.model_copy(update={"signals": {"self_confidence": float("nan")}})]
        }
    )

    score = ConfidenceChecker().check(request, estimate, graph, tampered)
    assert score.missing_signals == ["self_assessment"]
    assert score.overall == pytest.approx(0.688, abs=0.001)


# --------------------------------------------------------------------------- #
# 4. Failed verifier on a high-risk query
# --------------------------------------------------------------------------- #


def test_failed_verifier_blocks_a_high_risk_answer_and_recovery_is_bounded() -> None:
    response = route(HIGH_RISK_Q, scripted(verdict=None))  # every verifier call fails

    assert response.complexity.risk is RiskLevel.HIGH
    assert len(response.attempts) == 3  # first try + 2 escalations, never more
    for record in response.attempts:
        assert record.graph.route_name == "large+verifier"
        assert record.confidence.verification_required
        assert record.confidence.verifier_status is VerifierStatus.FAILED
        assert "verifier_agreement" in record.confidence.missing_signals
        assert record.confidence.signals.verifier_agreement is None
        assert not record.confidence.passed
        assert record.decision.action is not EscalationAction.ACCEPT

    assert response.termination_reason is TerminationReason.MAX_ESCALATIONS_REACHED
    assert response.answer == HIGH_RISK_A  # the best available answer is still returned
    assert response.answer_status is AnswerStatus.UNVERIFIED
    assert any("must be verified" in warning for warning in response.warnings)
    assert any("escalation limit" in warning for warning in response.warnings)
    # The reason is in the execution trace.
    assert all("Not accepted" in detail for detail in confidence_steps(response))


def test_unverified_high_risk_answer_is_blocked_whatever_the_score() -> None:
    """Lower the bar so the number passes: the missing verification must still block it."""
    lenient = get_settings().model_copy(
        update={"confidence": ConfidenceThresholds(accept=0.5, accept_high_risk=0.6)}
    )
    response = route(HIGH_RISK_Q, scripted(verdict=None), settings=lenient)

    for record in response.attempts:
        assert record.confidence.overall >= record.confidence.threshold  # the number is fine
        assert record.confidence.blockers and not record.confidence.passed
        assert "even so" in record.confidence.reasoning
    assert response.answer_status is AnswerStatus.UNVERIFIED

    # The escalator refuses on the blocker alone.
    blocked = ConfidenceScore(overall=0.99, threshold=0.85, blockers=["not verified"])
    assert not blocked.passed
    assert ConfidenceScore(overall=0.99, threshold=0.85).passed


def test_verifier_that_recovers_on_retry_leads_to_normal_acceptance() -> None:
    verifier_calls: List[int] = []

    def flaky_verifier(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        if node_type is NodeType.VERIFIER:
            verifier_calls.append(1)
            return None if len(verifier_calls) == 1 else GOOD_VERDICT
        return f"{HIGH_RISK_A}\nCONFIDENCE: 97"

    response = route(HIGH_RISK_Q, flaky_verifier)

    first, second = response.attempts
    assert first.confidence.verifier_status is VerifierStatus.FAILED
    assert first.decision.action is EscalationAction.ESCALATE
    assert first.decision.to_tier is ModelTier.LARGE  # same route, tried again
    assert second.confidence.verifier_status is VerifierStatus.VALID and second.confidence.passed
    assert response.answer_status is AnswerStatus.ACCEPTED and response.warnings == []


# --------------------------------------------------------------------------- #
# 5. Verifier response without a valid score
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "verdict",
    ["The answer looks reasonable to me.", "SCORE: 150\nREASON: great", "SCORE: high\nREASON: fine", "SCORE:\nREASON: unsure"],
)
def test_verifier_reply_without_a_valid_score_does_not_count_as_verification(verdict: str) -> None:
    response = route(HIGH_RISK_Q, scripted(verdict=verdict))

    for record in response.attempts:
        assert record.confidence.verifier_status is VerifierStatus.NO_SCORE
        assert "verifier_agreement" in record.confidence.missing_signals
        assert not record.confidence.passed
    assert response.answer_status is AnswerStatus.UNVERIFIED
    assert any("no readable score" in warning for warning in response.warnings)


def test_low_risk_route_with_a_scoreless_verifier_is_penalised_but_not_blocked() -> None:
    """Off the high-risk path a broken verifier lowers the score; it is not a hard block."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        if node_type is NodeType.VERIFIER:
            return "No comment."
        if tier is ModelTier.SMALL:
            return "It might be Lyon.\nCONFIDENCE: 30"
        return f"{SIMPLE_A}\nCONFIDENCE: 100"

    response = route(SIMPLE_Q, responder)
    second = response.attempts[1]

    assert second.confidence.verifier_status is VerifierStatus.NO_SCORE
    assert second.confidence.missing_signals == ["verifier_agreement"]
    assert not second.confidence.verification_required and second.confidence.blockers == []
    # (0.40 * 0.5 + 0.25 * 1.0 + 0.15 * 1.0) / 0.80 = 0.75: the old behaviour gave 1.0.
    assert second.confidence.overall == pytest.approx(0.75)


# --------------------------------------------------------------------------- #
# 6. Truncated model response
# --------------------------------------------------------------------------- #


def test_client_marks_a_reply_cut_off_at_the_token_limit_as_incomplete() -> None:
    cut_off = LLMClient(client=FakeGroq(make_response("The capital of", finish_reason="length")))
    complete = LLMClient(client=FakeGroq(make_response("Paris.", finish_reason="stop")))

    partial = cut_off.generate(ModelTier.SMALL, "hello")
    whole = complete.generate(ModelTier.SMALL, "hello")

    assert partial.status is NodeStatus.SUCCESS and partial.output == "The capital of"
    assert partial.finish_reason == "length" and partial.incomplete
    assert whole.finish_reason == "stop" and not whole.incomplete


class TruncatingLLM(FakeLLM):
    """Cuts every answer off unless the output allowance is at least ``enough_tokens``."""

    def __init__(self, responder: Any, enough_tokens: int) -> None:
        super().__init__(responder)
        self.enough_tokens = enough_tokens
        self.allowances: List[int] = []

    def generate(self, tier: ModelTier, prompt: str, **options: Any) -> NodeResult:  # type: ignore[override]
        result = super().generate(tier, prompt, **options)
        if options.get("node_type", NodeType.MODEL) is not NodeType.MODEL:
            return result.model_copy(update={"finish_reason": "stop"})
        allowance = int(options.get("max_output_tokens") or 0)
        self.allowances.append(allowance)
        if allowance < self.enough_tokens:
            return result.model_copy(update={"finish_reason": "length", "incomplete": True})
        return result.model_copy(update={"finish_reason": "stop"})


def route_truncating(enough_tokens: int) -> tuple:
    # The reply claims 99% confidence, so only the truncation can stop it being accepted.
    llm = TruncatingLLM(scripted(answer_tail="\nCONFIDENCE: 99"), enough_tokens)
    router = NeuroRouter(llm=llm, retriever=knowledge_base())
    return router.route(QueryRequest(query=SIMPLE_Q)), llm


def test_truncated_answer_is_not_accepted_and_is_retried_with_more_room() -> None:
    response, llm = route_truncating(enough_tokens=2000)

    first, second = response.attempts
    assert first.confidence.incomplete
    assert first.confidence.overall >= first.confidence.threshold  # the number alone would pass
    assert not first.confidence.passed
    assert first.decision.action is EscalationAction.ESCALATE and first.decision.more_output_tokens
    assert "cut off" in first.decision.reason

    assert llm.allowances[1] == 2 * llm.allowances[0]  # the retry gets twice the output room
    assert not second.confidence.incomplete and second.confidence.passed
    assert response.answer_status is AnswerStatus.ACCEPTED


def test_answer_that_stays_truncated_is_returned_marked_incomplete() -> None:
    response, llm = route_truncating(enough_tokens=10**9)  # never enough

    assert len(response.attempts) == 3  # bounded by the escalation limit
    # More room on every retry, but never more than a model's own output cap.
    assert llm.allowances[0] < llm.allowances[1] < llm.allowances[2]
    tiers = [record.graph.get_node(record.graph.output_node_id).tier for record in response.attempts]
    caps = get_settings().output_cap
    assert all(allowance <= caps(tier) for allowance, tier in zip(llm.allowances, tiers))
    # The large model accepts fewer output tokens than the medium model had
    # already been given, so the third attempt stays on the medium model with
    # more room instead of paying for a model that would be cut off sooner.
    assert tiers == [ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.MEDIUM]
    assert caps(ModelTier.LARGE) <= llm.allowances[1]
    assert "accepts at most" in response.attempts[1].decision.reason
    assert all(not record.confidence.passed for record in response.attempts)
    assert response.answer  # the partial answer is still returned
    assert response.answer_status is AnswerStatus.INCOMPLETE
    assert response.confidence.incomplete
    assert any("cut off" in warning for warning in response.warnings)
    execution_details = [
        step.detail for step in response.path if step.stage is PipelineStage.EXECUTION
    ]
    assert any("cut off at the output token limit" in detail for detail in execution_details)


# --------------------------------------------------------------------------- #
# 7. Simple query: a verifier is intentionally not required
# --------------------------------------------------------------------------- #


def test_simple_route_without_a_verifier_is_not_penalised() -> None:
    response = route(SIMPLE_Q, scripted(answer_tail="\nCONFIDENCE: 93"))

    assert len(response.attempts) == 1 and response.escalation_count == 0
    assert response.attempts[0].graph.route_name == "direct_small"
    confidence = response.confidence
    assert confidence.verifier_status is VerifierStatus.NOT_USED
    assert not confidence.verification_required
    assert confidence.missing_signals == [] and confidence.blockers == []
    assert confidence.signals.verifier_agreement is None
    # (0.25 * 0.93 + 0.15 * 1.0) / 0.40: the unused verifier weight is re-scaled away.
    assert confidence.overall == pytest.approx(0.956, abs=0.001)
    assert "verifier" not in confidence.method
    assert confidence.passed
    assert response.answer_status is AnswerStatus.ACCEPTED and response.warnings == []


# --------------------------------------------------------------------------- #
# 8. Successful verification and normal acceptance
# --------------------------------------------------------------------------- #


def test_verified_high_risk_answer_is_accepted_normally() -> None:
    response = route(HIGH_RISK_Q, scripted())

    assert len(response.attempts) == 1
    record = response.attempts[0]
    assert record.graph.route_name == "large+verifier"
    assert record.confidence.verification_required
    assert record.confidence.verifier_status is VerifierStatus.VALID
    assert record.confidence.signals.verifier_agreement == 0.95
    assert record.confidence.missing_signals == [] and record.confidence.blockers == []
    assert record.confidence.overall >= 0.85 and record.confidence.passed
    assert record.decision.action is EscalationAction.ACCEPT
    assert response.termination_reason is TerminationReason.CONFIDENCE_MET
    assert response.answer_status is AnswerStatus.ACCEPTED and response.warnings == []


# --------------------------------------------------------------------------- #
# 9. Budget exhaustion before verification recovery
# --------------------------------------------------------------------------- #


def test_budget_exhaustion_stops_recovery_and_marks_the_answer_unverified() -> None:
    llm = FakeLLM(scripted(verdict=None))
    router = NeuroRouter(llm=llm, retriever=knowledge_base())
    response = router.route(
        QueryRequest(query=HIGH_RISK_Q, budget=BudgetConstraints(max_cost_usd=0.0006))
    )

    last = response.attempts[-1]
    assert response.confidence.verifier_status is VerifierStatus.FAILED
    assert last.decision.action is EscalationAction.TERMINATE
    assert response.termination_reason is TerminationReason.BUDGET_EXHAUSTED
    # The attempt the budget could not pay for was planned but never sent.
    assert all(result.cost_usd == 0 for result in last.execution.node_results)
    assert response.total_cost_usd <= 0.0006  # no attempt was made beyond the budget
    assert len(response.attempts) < 3  # stopped before the escalation limit
    assert response.answer == HIGH_RISK_A
    assert response.answer_status is AnswerStatus.UNVERIFIED
    assert not response.confidence.passed
    assert any("budget" in warning for warning in response.warnings)


def test_escalator_does_not_retry_a_blocked_answer_once_the_budget_is_spent() -> None:
    router = NeuroRouter(llm=FakeLLM(scripted(verdict=None)), retriever=knowledge_base())
    request = QueryRequest(query=HIGH_RISK_Q)
    estimate = router.estimator.estimate(request)
    graph = router.generator.generate(request, estimate)
    execution = router.executor.execute(graph, request)
    confidence = router.checker.check(request, estimate, graph, execution)
    spent: Dict[str, Any] = {"spent_latency_ms": 10.0, "spent_tokens": 300}

    affordable = Escalator().decide(
        request, estimate, graph, execution, confidence, attempt=1, spent_cost_usd=0.0001,
        budget=BudgetConstraints(max_cost_usd=0.01, max_latency_ms=8000, max_total_tokens=16000),
        **spent,
    )
    exhausted = Escalator().decide(
        request, estimate, graph, execution, confidence, attempt=1, spent_cost_usd=0.01,
        budget=BudgetConstraints(max_cost_usd=0.01, max_latency_ms=8000, max_total_tokens=16000),
        **spent,
    )

    assert affordable.action is EscalationAction.ESCALATE
    assert exhausted.action is EscalationAction.TERMINATE
    assert exhausted.termination_reason is TerminationReason.BUDGET_EXHAUSTED


# --------------------------------------------------------------------------- #
# Observability through the API
# --------------------------------------------------------------------------- #


@pytest.fixture()
def client() -> Iterator[TestClient]:
    router = NeuroRouter(llm=FakeLLM(scripted(verdict=None)), retriever=knowledge_base())
    app.dependency_overrides[get_router] = lambda: router
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_route_endpoint_reports_status_missing_signals_and_blockers(client: TestClient) -> None:
    body = client.post("/route", json={"query": HIGH_RISK_Q}).json()

    assert body["answer"] == HIGH_RISK_A
    assert body["answer_status"] == "unverified"
    assert body["warnings"]
    assert body["confidence"]["passed"] is False
    assert body["confidence"]["verifier_status"] == "failed"
    assert body["confidence"]["verification_required"] is True
    assert body["confidence"]["missing_signals"] == ["verifier_agreement"]
    assert body["confidence"]["blockers"]
    # Fields that existed before are still there.
    for field in ("overall", "threshold", "signals", "method", "reasoning"):
        assert field in body["confidence"]
    assert body["attempts"][0]["execution"]["node_results"][0]["finish_reason"] is None
