"""Regression tests for the problems found in the first live run (4 Dec 2026).

Covered: irrelevant retrieval, document-dependent questions without evidence,
the verifier's instructions, output-token caps, worst-case cost budgeting,
fallback when a model is unavailable, honest retry counts and masked IDs.

Every provider response here is scripted. Nothing calls the real API: the
tests that exercise the real Groq SDK give it a mock HTTP transport.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import httpx
import pytest
from pydantic import SecretStr

from app.components.models import LLMClient
from app.config import TIER_ORDER, ModelTier, Settings, get_settings
from app.core.budgeting import max_call_cost, padded_input_tokens
from app.core.estimator import ComplexityEstimator
from app.core.executor import GraphExecutor, build_answer_prompt, build_verifier_prompt
from app.core.graph import ANSWER_NODE, VERIFY_NODE, GraphGenerator
from app.core.pipeline import NeuroRouter
from app.models.schemas import (
    AnswerStatus,
    BudgetConstraints,
    ComplexityLevel,
    EscalationAction,
    FinalResponse,
    NodeStatus,
    NodeType,
    PipelineStage,
    QueryRequest,
    RetrievedDocument,
    RiskLevel,
    TerminationReason,
    VerifierStatus,
)
from app.utils.helpers import estimate_tokens
from tests.fakes import PRO_PLAN_DOC, CutOff, Failure, FakeLLM, FakeRetriever, knowledge_base
from tests.test_integration import ANSWERS, COMPLEX_Q, MODERATE_Q, SIMPLE_Q, confident
from tests.test_live_readiness import FAKE_KEY, status_error
from tests.test_models import FakeGroq, make_response
from tests.test_stages import make_estimate

PRO_PLAN_Q = "How many requests per minute does the Pro plan allow?"
MISSING_DOC_Q = "Does Acme Cloud offer a student discount?"
HIGH_RISK_Q = "What is the maximum safe daily dose of ibuprofen for an adult?"
GOOD_VERDICT = "SCORE: 95\nREASON: Correct and complete."

#: A passage that matches the complex question only loosely, as in the live run (0.24).
LOOSE_DOC = RetrievedDocument(
    doc_id="pricing::3",
    content="Acme Cloud bills each team monthly and offers volume discounts.",
    source="01_pricing.md",
    score=0.24,
)
#: The text of the live 429 that stopped the large model. The ID is made up.
OTPM_MESSAGE = (
    "Request too large for model `qwen/qwen3.8-27b` in organization `org_01jx7fake9id2abc` "
    "service tier `on_demand` on output tokens per minute (OTPM): Limit 1000, Requested 1024. "
    "The request's expected output tokens exceed the enforced limit; reduce max_tokens and try again."
)


def loose_knowledge_base() -> FakeRetriever:
    return FakeRetriever({"team": LOOSE_DOC, "pro plan": PRO_PLAN_DOC})


def route(
    query: str,
    responder: Callable[..., Any] = confident,
    retriever: Optional[FakeRetriever] = None,
    settings: Optional[Settings] = None,
    **options: Any,
) -> tuple[FinalResponse, FakeLLM]:
    llm = FakeLLM(responder)
    router = NeuroRouter(settings=settings, llm=llm, retriever=retriever or knowledge_base())
    return router.route(QueryRequest(query=query, **options)), llm


def execution_details(response: FinalResponse) -> List[str]:
    return [step.detail for step in response.path if step.stage is PipelineStage.EXECUTION]


def unavailable(*tiers: ModelTier, kind: str = "rate_limit", verdict: Optional[str] = GOOD_VERDICT):
    """A responder whose listed tiers always fail with a provider error."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if tier in tiers:
            return Failure(kind, f"Simulated {kind} on the {tier.value} model")
        if node_type is NodeType.VERIFIER:
            return verdict
        return "A careful and complete answer to the question that was asked.\nCONFIDENCE: 95"

    return responder


# --------------------------------------------------------------------------- #
# 1. Irrelevant retrieval is skipped
# --------------------------------------------------------------------------- #


def test_estimator_reports_the_real_score_but_does_not_retrieve_below_the_minimum() -> None:
    estimator = ComplexityEstimator(retriever=loose_knowledge_base())
    estimate = estimator.estimate(QueryRequest(query=COMPLEX_Q))

    assert estimate.signals["kb_relevance"] == 0.24  # reported, not hidden
    assert estimate.needs_retrieval is False
    assert "0.24 is below the minimum 0.35" in estimate.retrieval_reason
    assert "minimum to use it: 0.35" in estimate.reasoning
    assert estimate.document_dependent is False


def test_loosely_related_passage_never_reaches_the_answer_or_verifier_prompt() -> None:
    response, llm = route(COMPLEX_Q, retriever=loose_knowledge_base())

    assert NodeType.RETRIEVAL not in response.components_used
    assert all(LOOSE_DOC.content not in str(call["prompt"]) for call in llm.calls)
    graph_step = next(s for s in response.path if s.stage is PipelineStage.GRAPH_GENERATION)
    assert "retrieval skipped: best knowledge-base match 0.24 is below the minimum 0.35" in (
        graph_step.detail.lower()
    )
    assert response.complexity.retrieval_reason  # also kept on the response for the trace
    assert response.answer_status is AnswerStatus.ACCEPTED


def test_executor_drops_passages_below_the_minimum_even_if_the_retriever_returns_them() -> None:
    class CarelessRetriever(FakeRetriever):
        def retrieve(self, query: str, top_k: Any = None, min_relevance: Any = None) -> Any:
            return [LOOSE_DOC]

    llm = FakeLLM(confident)
    request = QueryRequest(query=COMPLEX_Q)
    graph = GraphGenerator().generate(
        request, make_estimate(ComplexityLevel.MODERATE, needs_retrieval=True)
    )
    execution = GraphExecutor(llm=llm, retriever=CarelessRetriever()).execute(graph, request)

    retrieval = execution.node_results[0]
    assert retrieval.documents == []
    assert "0 relevant passages found (none reached the minimum relevance 0.35)" == retrieval.output
    assert LOOSE_DOC.content not in str(llm.calls[0]["prompt"])


def test_minimum_relevance_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().rag.min_relevance == 0.35
    monkeypatch.setenv("RAG_MIN_RELEVANCE", "0.2")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.rag.min_relevance == 0.2
        estimate = ComplexityEstimator(settings, retriever=loose_knowledge_base()).estimate(
            QueryRequest(query=COMPLEX_Q)
        )
        assert estimate.needs_retrieval is True  # 0.24 now clears the lower bar
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# 2. Relevant retrieval is preserved
# --------------------------------------------------------------------------- #


def test_relevant_passages_are_still_retrieved_and_recorded_in_the_trace() -> None:
    response, llm = route(PRO_PLAN_Q)

    assert response.attempts[0].graph.route_name == "rag_small"
    assert PRO_PLAN_DOC.content in str(llm.calls_for(NodeType.MODEL)[0]["prompt"])
    detail = execution_details(response)[0]
    assert "1 relevant passages found" in detail
    assert "relevance 0.75; minimum 0.35" in detail and PRO_PLAN_DOC.source in detail
    assert "meets the minimum 0.35" in response.complexity.retrieval_reason
    assert response.complexity.document_dependent is False  # no subject named, docs matched


def test_moderate_knowledge_base_question_still_uses_rag_medium() -> None:
    response, _ = route(MODERATE_Q)

    assert response.attempts[0].graph.route_name == "rag_medium"
    assert response.answer == ANSWERS[MODERATE_Q]
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert response.confidence.signals.retrieval_grounding is not None


# --------------------------------------------------------------------------- #
# 3. Document-dependent question without evidence
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (MISSING_DOC_Q, True),
        ("According to our documentation, how long is the refund window?", True),
        ("What does the company's SLA say about downtime credits?", True),
        (SIMPLE_Q, False),
        ("Explain how photosynthesis works", False),
        (COMPLEX_Q, False),
    ],
)
def test_document_dependent_questions_are_told_apart_from_general_ones(
    query: str, expected: bool
) -> None:
    assert ComplexityEstimator().is_document_dependent(query) is expected


def test_question_about_the_documents_with_no_evidence_reports_insufficient_grounding() -> None:
    def invents(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        return "Yes, students get 50% off every plan.\nCONFIDENCE: 97"  # confidently made up

    response, llm = route(MISSING_DOC_Q, invents)

    assert response.complexity.document_dependent and not response.complexity.needs_retrieval
    prompt = str(llm.calls_for(NodeType.MODEL)[0]["prompt"])
    assert "knowledge base holds no passage relevant" in prompt
    assert "Do not state or guess any fact specific to that organisation" in prompt

    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING
    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert response.confidence.insufficient_grounding and not response.confidence.passed
    assert any("no relevant passage was found" in warning for warning in response.warnings)
    # A stronger model cannot supply missing documents, so nothing was retried.
    assert len(response.attempts) == 1 and len(llm.calls_for(NodeType.MODEL)) == 1


def test_general_question_without_passages_is_not_treated_as_ungrounded() -> None:
    response, llm = route(SIMPLE_Q)

    assert "knowledge base holds no passage" not in str(llm.calls[0]["prompt"])
    assert not response.confidence.insufficient_grounding
    assert response.answer_status is AnswerStatus.ACCEPTED


# --------------------------------------------------------------------------- #
# 4. Verifier instructions
# --------------------------------------------------------------------------- #


def test_general_knowledge_answers_are_judged_on_their_merits() -> None:
    instructions, prompt = build_verifier_prompt("Why is the sky blue?", "Rayleigh scattering.", [])

    for point in ("facts correct", "reasoning sound", "cover what was asked", "stay on"):
        assert point in instructions
    assert "well-established general knowledge" in instructions
    assert "CONTEXT" not in prompt
    # Missing evidence is not proof, and the verifier is never told to approve.
    assert "A claim you cannot confirm is not thereby correct" in instructions
    assert "Do not raise the score to be agreeable" in instructions


def test_document_answers_are_checked_against_evidence_and_unrelated_context_is_ignored() -> None:
    instructions, prompt = build_verifier_prompt(PRO_PLAN_Q, "600 per minute.", [PRO_PLAN_DOC])

    assert "CONTEXT:" in prompt and PRO_PLAN_DOC.content in prompt
    assert "a claim they contradict" in instructions
    assert "not wrong merely because unrelated context does not mention it" in instructions
    assert "source of truth" not in instructions  # the wording that failed a correct answer live


def test_verifier_is_told_when_a_document_question_has_no_evidence() -> None:
    instructions, _ = build_verifier_prompt(MISSING_DOC_Q, "Yes, 50% off.", [], True)
    assert "is unsupported: count it as an error" in instructions


def test_complex_general_answer_is_accepted_on_a_good_verdict_and_rejected_on_a_bad_one() -> None:
    accepted, llm = route(COMPLEX_Q, retriever=loose_knowledge_base())
    assert "general knowledge" in str(llm.calls_for(NodeType.VERIFIER)[0]["prompt"])
    assert accepted.confidence.signals.retrieval_grounding is None  # nothing to be marked down by
    assert accepted.answer_status is AnswerStatus.ACCEPTED

    def doubtful(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 20\nREASON: The migration steps are in the wrong order."
        return f"{ANSWERS[COMPLEX_Q]}\nCONFIDENCE: 93"

    rejected, _ = route(COMPLEX_Q, doubtful)
    assert rejected.answer_status is not AnswerStatus.ACCEPTED


def test_verifier_output_allowance_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().generation.verifier_max_output_tokens == 1024
    _, llm = route(COMPLEX_Q)
    assert llm.calls_for(NodeType.VERIFIER)[0]["max_output_tokens"] == 1024

    monkeypatch.setenv("VERIFIER_MAX_OUTPUT_TOKENS", "640")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        _, llm = route(COMPLEX_Q, settings=settings)
        assert llm.calls_for(NodeType.VERIFIER)[0]["max_output_tokens"] == 640
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# 5. High-risk verification stays mandatory
# --------------------------------------------------------------------------- #


def test_budget_never_removes_the_verifier_of_a_high_risk_query() -> None:
    generator = GraphGenerator()
    request = QueryRequest(query=HIGH_RISK_Q)
    estimate = make_estimate(ComplexityLevel.SIMPLE).model_copy(
        update={
            "risk": RiskLevel.HIGH,
            "needs_verification": True,
            "recommended_tier": ModelTier.LARGE,
        }
    )
    for limit in (0.004, 0.001, 0.0005, 0.00001):
        graph = generator.generate(request, estimate, budget=BudgetConstraints(max_cost_usd=limit))
        assert graph.get_node(VERIFY_NODE).params["required"] is True
        assert "verifier removed" not in graph.rationale


def test_high_risk_answer_is_not_accepted_when_its_verifier_cannot_run() -> None:
    response, _ = route(HIGH_RISK_Q, unavailable(verdict=None))

    assert response.answer and response.answer_status is AnswerStatus.UNVERIFIED
    assert response.confidence.verification_required
    assert response.confidence.verifier_status is VerifierStatus.FAILED
    assert not response.confidence.passed


# --------------------------------------------------------------------------- #
# 6. A request larger than the account's limit
# --------------------------------------------------------------------------- #


def sdk_client(handler: Callable[[httpx.Request], httpx.Response], **changes: Any) -> LLMClient:
    """A real Groq SDK client whose HTTP requests go to ``handler`` instead of the network."""
    settings = get_settings().model_copy(update={"groq_api_key": SecretStr(FAKE_KEY), **changes})
    return LLMClient(settings, transport=httpx.MockTransport(handler))


def error_response(status: int, message: str, **headers: str) -> httpx.Response:
    return httpx.Response(
        status,
        headers=headers,
        json={"error": {"message": message, "type": "tokens", "code": "rate_limit_exceeded"}},
    )


def completion(text: str = "OK") -> httpx.Response:
    return httpx.Response(
        200,
        headers={"x-ratelimit-remaining-tokens": "7000", "x-ratelimit-limit-tokens": "8000"},
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def test_large_model_requests_are_capped_at_the_configured_output_limit() -> None:
    large = get_settings().get_model(ModelTier.LARGE)
    assert large.request_output_cap == 1000 and large.output_cap == 1000

    fake = FakeGroq(make_response("ok"))
    result = LLMClient(client=fake).generate(ModelTier.LARGE, "hello", max_output_tokens=2700)
    assert fake.calls[0]["max_completion_tokens"] == 1000
    assert result.output_allowance == 1000


def test_output_caps_can_be_changed_or_removed_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OUTPUT_CAP_LARGE", "0")  # 0 = no cap beyond the model's own limit
    monkeypatch.setenv("OUTPUT_CAP_MEDIUM", "700")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        large = settings.get_model(ModelTier.LARGE)
        assert large.request_output_cap is None and large.output_cap == large.max_output_tokens
        assert settings.output_cap(ModelTier.MEDIUM) == 700
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


def test_request_above_the_limit_is_not_retried_and_the_limit_is_remembered() -> None:
    sent: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if body["max_completion_tokens"] > 1000:
            return error_response(429, OTPM_MESSAGE, **{"x-should-retry": "false"})
        return completion()

    uncapped = dict(get_settings().models)
    uncapped[ModelTier.LARGE] = uncapped[ModelTier.LARGE].model_copy(
        update={"request_output_cap": None}
    )
    client = sdk_client(handler, models=uncapped)
    model_id = uncapped[ModelTier.LARGE].model_id

    first = client.generate(ModelTier.LARGE, "hello", max_output_tokens=1024)

    assert first.status is NodeStatus.FAILED
    assert first.error_kind == "request_too_large"  # not a temporary rate limit
    assert len(sent) == 1 and "not retried" in (first.error or "")
    assert "asked for up to 1024 tokens and the limit is 1000" in (first.error or "")
    assert "Waiting will not help: lower OUTPUT_CAP_LARGE" in (first.error or "")
    assert client.output_limits == {model_id: 1000}

    # The same request is not sent again: the next one fits the learned limit.
    second = client.generate(ModelTier.LARGE, "hello", max_output_tokens=1024)
    assert second.status is NodeStatus.SUCCESS
    assert sent[1]["max_completion_tokens"] == 1000 and second.output_allowance == 1000
    assert client.rate_limits[model_id]["x-ratelimit-remaining-tokens"] == "7000"


def test_cut_off_answer_at_the_cap_gets_one_shorter_retry_and_no_attempt_after_it() -> None:
    def always_cut_off(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if node_type is NodeType.VERIFIER:
            return GOOD_VERDICT
        return CutOff("A long answer that stops in the middle of a\nCONFIDENCE: 95")

    response, llm = route(COMPLEX_Q, always_cut_off)

    # The allowance cannot grow past the cap, so the same model is asked once
    # for a shorter answer. When that is cut off too, nothing else is tried.
    large_calls = [c for c in llm.calls_for(NodeType.MODEL) if c["tier"] is ModelTier.LARGE]
    assert [c["max_output_tokens"] for c in large_calls] == [1000, 1000]
    assert len(llm.calls_for(NodeType.MODEL)) == 2 and len(response.attempts) == 1
    assert response.answer_status is AnswerStatus.INCOMPLETE
    assert response.termination_reason is TerminationReason.NO_HIGHER_TIER
    assert "largest output allowance (1000 tokens)" in response.attempts[-1].decision.reason


def test_answer_is_asked_to_be_short_when_reasoning_leaves_little_room() -> None:
    _, llm = route(COMPLEX_Q)
    large_prompt = str(llm.calls_for(NodeType.MODEL)[0]["prompt"])
    assert "Keep the whole answer under about 216 words" in large_prompt  # (1000 - 640) * 0.6

    _, llm = route(SIMPLE_Q)
    assert "Keep the whole answer under" not in str(llm.calls[0]["prompt"])


# --------------------------------------------------------------------------- #
# 7. Cost estimates include reasoning tokens and verifier calls
# --------------------------------------------------------------------------- #


def test_worst_case_cost_covers_any_reply_within_the_allowance() -> None:
    for tier in TIER_ORDER:
        model = get_settings().get_model(tier)
        allowance = model.output_cap
        worst = max_call_cost(model, 500, allowance)
        assert worst == pytest.approx(
            model.estimate_cost(padded_input_tokens(500), allowance)
        )
        # Reasoning tokens are part of the completion tokens Groq reports, so a
        # reply that spends the whole allowance (reasoning + text) costs no more.
        for prompt_tokens in (480, 500, 545, 629):  # up to +10% and +80 over the estimate
            assert model.estimate_cost(prompt_tokens, allowance) <= worst


def test_reasoning_tokens_are_billed_once_as_part_of_the_completion() -> None:
    reply = make_response("Paris.", prompt_tokens=200, completion_tokens=300)  # 290 were reasoning
    reply.usage.completion_tokens_details = {"reasoning_tokens": 290}
    result = LLMClient(client=FakeGroq(reply)).generate(ModelTier.LARGE, "hello")

    large = get_settings().get_model(ModelTier.LARGE)
    assert result.usage.completion_tokens == 300
    assert result.cost_usd == pytest.approx(large.estimate_cost(200, 300))


def test_graph_worst_case_includes_the_verifier_reading_the_whole_answer() -> None:
    settings = get_settings()
    request = QueryRequest(query=COMPLEX_Q)
    graph = GraphGenerator().generate(request, make_estimate(ComplexityLevel.COMPLEX))

    answer, verifier = graph.get_node(ANSWER_NODE), graph.get_node(VERIFY_NODE)
    answer_allowance = answer.params["max_output_tokens"]
    assert answer_allowance == settings.output_cap(ModelTier.LARGE)
    assert graph.estimated_max_cost_usd == pytest.approx(
        answer.estimated_max_cost_usd + verifier.estimated_max_cost_usd
    )
    assert graph.estimated_max_cost_usd >= graph.estimated_cost_usd

    prompt_tokens = estimate_tokens(COMPLEX_Q) + 150
    medium = settings.get_model(ModelTier.MEDIUM)
    assert verifier.estimated_max_cost_usd == pytest.approx(
        max_call_cost(medium, prompt_tokens + answer_allowance, verifier.params["max_output_tokens"])
    )


# --------------------------------------------------------------------------- #
# 8. Budget enforcement
# --------------------------------------------------------------------------- #


def assert_every_call_was_affordable(llm: FakeLLM, limit: float) -> None:
    """When each call was sent, what was already spent plus its worst case fitted the budget."""
    settings = get_settings()
    spent = 0.0
    for call in llm.calls:
        worst = max_call_cost(
            settings.get_model(call["tier"]),  # type: ignore[arg-type]
            estimate_tokens(str(call["prompt"])),
            int(call["max_output_tokens"]),  # type: ignore[arg-type]
        )
        assert spent + worst <= limit, (call["node_id"], call["tier"], spent, worst)
        spent += float(call.get("cost_usd", 0.0))  # type: ignore[arg-type]


@pytest.mark.parametrize("limit", [0.0004, 0.001, 0.003, 0.01])
@pytest.mark.parametrize("query", [SIMPLE_Q, MODERATE_Q, COMPLEX_Q, HIGH_RISK_Q])
def test_calls_that_are_sent_cannot_exceed_the_cost_budget(query: str, limit: float) -> None:
    def low_confidence(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        # Unsure answers force as many escalations as the budget allows.
        if node_type is NodeType.VERIFIER:
            return "SCORE: 40\nREASON: Unsure."
        return "It might be this, but I am not sure about the details.\nCONFIDENCE: 40"

    response, llm = route(query, low_confidence, budget=BudgetConstraints(max_cost_usd=limit))

    assert_every_call_was_affordable(llm, limit)
    assert response.total_cost_usd <= limit


def test_call_that_cannot_be_afforded_is_not_sent() -> None:
    response, llm = route(SIMPLE_Q, budget=BudgetConstraints(max_cost_usd=0.00001))

    assert llm.calls == []  # nothing was spent
    assert response.total_cost_usd == 0
    assert response.answer_status is AnswerStatus.FAILED
    assert response.termination_reason is TerminationReason.BUDGET_EXHAUSTED
    failed = response.attempts[0].execution.node_results[0]
    assert failed.error_kind == "budget" and "cost budget is left" in (failed.error or "")
    assert len(response.attempts) == 1  # and not retried


def test_tight_budget_shortens_the_answer_before_dropping_anything() -> None:
    uncapped = dict(get_settings().models)
    uncapped[ModelTier.LARGE] = uncapped[ModelTier.LARGE].model_copy(
        update={"request_output_cap": None}
    )
    settings = get_settings().model_copy(update={"models": uncapped})
    request = QueryRequest(query=COMPLEX_Q)
    estimate = make_estimate(ComplexityLevel.COMPLEX).model_copy(
        update={"estimated_output_tokens": 900}
    )

    free = GraphGenerator(settings).generate(request, estimate)
    assert free.get_node(ANSWER_NODE).params["max_output_tokens"] == 2700  # 3 x 900
    assert free.estimated_max_cost_usd > 0.01  # the overshoot seen in the live run

    fitted = GraphGenerator(settings).generate(
        request, estimate, budget=BudgetConstraints(max_cost_usd=0.01)
    )
    assert fitted.estimated_max_cost_usd <= 0.01
    assert fitted.get_node(ANSWER_NODE).tier is ModelTier.LARGE
    assert 1540 <= fitted.get_node(ANSWER_NODE).params["max_output_tokens"] < 2700
    assert NodeType.VERIFIER in [node.node_type for node in fitted.nodes]
    assert "answer limited to" in fitted.rationale


def test_default_cost_budget_is_unchanged() -> None:
    assert get_settings().budget.max_cost_usd == 0.01


# --------------------------------------------------------------------------- #
# 9. Fallback when a model is unavailable
# --------------------------------------------------------------------------- #


def test_unavailable_large_model_falls_back_to_medium_and_is_marked() -> None:
    response, llm = route(COMPLEX_Q, unavailable(ModelTier.LARGE))

    first, second = response.attempts
    assert first.decision.action is EscalationAction.FALLBACK
    assert first.decision.to_tier is ModelTier.MEDIUM and first.decision.add_verification
    assert "Simulated rate_limit on the large model" in first.decision.reason  # original failure
    assert second.graph.get_node(ANSWER_NODE).tier is ModelTier.MEDIUM
    assert "fallback" in second.graph.rationale.lower()

    assert response.answer and response.final_tier is ModelTier.MEDIUM
    assert response.fallback_used and response.fallback_count == 1
    assert response.escalation_count == 0
    assert response.fallback_reason == first.decision.reason
    # Accepted on its merits, and still labelled as a fallback answer.
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert response.warnings and response.warnings[0].startswith("Fallback answer.")
    assert any(step.detail.startswith("FALLBACK:") for step in response.path)
    # The model that failed was called once and never again.
    assert sum(1 for call in llm.calls if call["tier"] is ModelTier.LARGE) == 1


def test_high_risk_fallback_answer_is_never_accepted_without_verification() -> None:
    response, _ = route(HIGH_RISK_Q, unavailable(ModelTier.LARGE, verdict=None))

    assert response.fallback_used and response.answer
    assert response.answer_status is AnswerStatus.UNVERIFIED
    assert not response.confidence.passed
    assert response.warnings[0].startswith("Fallback answer.")


def test_high_risk_fallback_answer_can_be_accepted_once_verified() -> None:
    response, llm = route(HIGH_RISK_Q, unavailable(ModelTier.LARGE))

    assert response.fallback_used and response.final_tier is ModelTier.MEDIUM
    assert response.confidence.verifier_status is VerifierStatus.VALID
    assert response.confidence.overall >= response.confidence.threshold == 0.85
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert llm.calls_for(NodeType.VERIFIER)


def test_failed_tiers_are_never_called_twice_and_retries_are_bounded() -> None:
    response, llm = route(COMPLEX_Q, unavailable(*TIER_ORDER, kind="server_error"))

    tiers_called = [call["tier"] for call in llm.calls]
    assert sorted(tiers_called, key=TIER_ORDER.index) == TIER_ORDER  # each tier exactly once
    assert len(response.attempts) <= get_settings().budget.max_escalations + 1
    assert response.answer == "" and response.answer_status is AnswerStatus.FAILED
    assert response.termination_reason is TerminationReason.ERROR


def test_failure_that_any_model_would_repeat_is_not_retried() -> None:
    response, llm = route(COMPLEX_Q, unavailable(*TIER_ORDER, kind="auth"))

    assert len(llm.calls) == 1 and len(response.attempts) == 1
    assert "Another model would fail the same way" in response.attempts[0].decision.reason
    assert response.termination_reason is TerminationReason.ERROR


def test_moving_up_after_a_small_model_failure_is_an_escalation_not_a_fallback() -> None:
    response, _ = route(SIMPLE_Q, unavailable(ModelTier.SMALL))

    assert response.attempts[0].decision.action is EscalationAction.ESCALATE
    assert response.final_tier is ModelTier.MEDIUM
    assert not response.fallback_used and response.fallback_count == 0
    assert response.escalation_count == 1


def test_unavailable_verifier_model_is_replaced_instead_of_called_again() -> None:
    def medium_down(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if tier is ModelTier.MEDIUM:
            return Failure("rate_limit", "Simulated rate_limit on the medium model")
        if node_type is NodeType.VERIFIER:
            return GOOD_VERDICT
        return "Take no more than the labelled daily dose and ask a doctor.\nCONFIDENCE: 95"

    response, llm = route(HIGH_RISK_Q, medium_down)

    verifier_tiers = [call["tier"] for call in llm.calls_for(NodeType.VERIFIER)]
    assert verifier_tiers == [ModelTier.MEDIUM, ModelTier.SMALL]
    assert response.confidence.verifier_status is VerifierStatus.VALID
    assert response.answer_status is AnswerStatus.ACCEPTED


# --------------------------------------------------------------------------- #
# 10. Retry counts are reported as they happened
# --------------------------------------------------------------------------- #


def always_rate_limited(sent: List[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return error_response(
            429,
            "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7900, Requested 500.",
            **{"retry-after-ms": "1"},
        )

    return handler


def test_error_reports_the_number_of_requests_that_were_really_sent() -> None:
    sent: List[httpx.Request] = []
    client = sdk_client(always_rate_limited(sent))
    result = client.generate(ModelTier.SMALL, "hello")

    retries = get_settings().generation.max_retries
    assert len(sent) == retries + 1
    assert result.error_kind == "rate_limit"  # temporary, unlike a request that is too large
    assert f"after {retries + 1} attempts" in (result.error or "")
    assert "retries" not in (result.error or "")


def test_error_says_not_retried_when_only_one_request_was_sent() -> None:
    sent: List[httpx.Request] = []
    generation = get_settings().generation.model_copy(update={"max_retries": 0})
    client = sdk_client(always_rate_limited(sent), generation=generation)
    result = client.generate(ModelTier.SMALL, "hello")

    assert len(sent) == 1
    assert "Rate limit reached (HTTP 429, not retried)" in (result.error or "")


def test_error_makes_no_claim_about_retries_when_the_count_is_unknown() -> None:
    error = status_error(__import__("groq").RateLimitError, 429, "Limit 8000, Used 7900")
    result = LLMClient(client=FakeGroq(error)).generate(ModelTier.SMALL, "hello")

    assert "Rate limit reached (HTTP 429)" in (result.error or "")
    assert "attempts" not in (result.error or "") and "retried" not in (result.error or "")


# --------------------------------------------------------------------------- #
# 11. Sensitive identifiers are masked
# --------------------------------------------------------------------------- #


def test_organization_id_is_masked_in_provider_errors() -> None:
    error = status_error(__import__("groq").RateLimitError, 429, OTPM_MESSAGE)
    result = LLMClient(client=FakeGroq(error)).generate(ModelTier.LARGE, "hello")

    assert "org_01jx7fake9id2abc" not in (result.error or "")
    assert "organization `[id hidden]`" in (result.error or "")
    # The useful part of the message is kept.
    assert "Limit 1000, Requested 1024" in (result.error or "") or "limit is 1000" in (
        result.error or ""
    )


def test_masking_covers_keys_and_ids_but_leaves_ordinary_words() -> None:
    client = LLMClient(get_settings().model_copy(update={"groq_api_key": SecretStr(FAKE_KEY)}))
    text = client._redact(
        f"key {FAKE_KEY} for proj_9f8e7d6c5b and user_a1b2c3d4 sent user_message to the "
        "organization endpoint"
    )

    assert FAKE_KEY not in text and "gsk_" not in text
    assert "proj_9f8e7d6c5b" not in text and "user_a1b2c3d4" not in text
    assert text.count("[id hidden]") == 2 and "[key hidden]" in text
    assert "user_message" in text and "organization endpoint" in text


def test_masked_error_reaches_the_response_without_the_id() -> None:
    def large_fails(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if tier is ModelTier.LARGE:
            client = LLMClient(
                client=FakeGroq(status_error(__import__("groq").RateLimitError, 429, OTPM_MESSAGE))
            )
            failed = client.generate(ModelTier.LARGE, "hello")
            return Failure(failed.error_kind or "unknown", failed.error or "")
        return confident(tier, prompt, node_type)

    response, _ = route(COMPLEX_Q, large_fails)

    assert "org_01" not in response.model_dump_json()
    assert response.fallback_used and "[id hidden]" in (response.fallback_reason or "")
