"""Regression tests for the overhead found in the V1 benchmark (4 Dec 2026).

Each section pins one failure mode from the audit of the 49 model calls:

1. an answer that says the documents lack the information was escalated
   through every model tier (missing evidence treated as a weak model);
2. the verifier ran on answers no verdict could change;
3. the estimator asked the small model about queries it could route itself;
4. high-risk requests that name no listed keyword were treated as low risk;
5. a reply made only of hidden reasoning cost a whole tier;
6. retrieval and tool results were computed again on every attempt.

Every model reply is scripted. Nothing here calls the real API, and nothing
here reads a benchmark answer.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import pytest

from app.components.models import LLMClient
from app.components.text import keyword_terms, term_coverage
from app.config import ModelTier, Settings, get_settings
from app.core.escalator import Escalator
from app.core.estimator import ComplexityEstimator
from app.core.graph import VERIFY_NODE, GraphGenerator
from app.core.pipeline import NeuroRouter
from app.core.risk import HIGH_RISK_TERMS, RiskDetector
from app.core.risk_examples import HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES
from app.models.schemas import (
    AnswerStatus,
    BudgetConstraints,
    ComplexityLevel,
    ConfidenceScore,
    EscalationAction,
    ExecutionResult,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RetrievedDocument,
    RiskLevel,
    TerminationReason,
    TokenUsage,
    VerifierStatus,
)
from app.tracking.rubrics import COMPETITIVE_QUERIES, rubric_fingerprint
from tests import dev_sets, risk_eval
from tests.fakes import (
    PRO_PLAN_DOC,
    SLA_DOC,
    FakeLLM,
    FakeRetriever,
    ReasoningOnly,
    knowledge_base,
)
from tests.test_models import FakeGroq, make_response
from tests.test_stages import make_estimate

ROOT = Path(__file__).resolve().parent.parent

ABSTAIN = "The provided documents do not mention that.\nCONFIDENCE: 90"
VERDICT = "SCORE: 92\nREASON: The answer is correct and complete."
LOOKUP_Q = "What is the Pro plan webhook limit?"
MODERATE_Q = (
    "Compare the Pro and Enterprise plans and explain which is better "
    "for a team of 20 with strict uptime needs"
)
COMPLEX_KB_Q = (
    "Analyze the trade-offs between the Pro plan and the Enterprise plan uptime commitments, "
    "design a step-by-step migration strategy, and evaluate the main risks"
)
COMPLEX_Q = (
    "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
    "design a step-by-step migration strategy, and evaluate the main risks"
)
GROUNDED_A = (
    "Enterprise is the better fit: it commits to 99.99% monthly uptime, against 99.9% on the "
    "Pro plan, and Enterprise customers get support at all hours."
)
WEBHOOK_DOC = RetrievedDocument(
    doc_id="hooks::0",
    content="Webhooks: each account may register 25 webhook endpoints.",
    source="06_webhooks.md",
    score=0.5,
)

Responder = Callable[[ModelTier, str, NodeType], Any]


def abstaining(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
    return VERDICT if node_type is NodeType.VERIFIER else ABSTAIN


def grounded(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
    return VERDICT if node_type is NodeType.VERIFIER else f"{GROUNDED_A}\nCONFIDENCE: 93"


def answering(text: str, confidence: Optional[int] = 93) -> Responder:
    tail = "" if confidence is None else f"\nCONFIDENCE: {confidence}"

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        return VERDICT if node_type is NodeType.VERIFIER else f"{text}{tail}"

    return responder


def route(
    query: str,
    responder: Responder,
    retriever: Optional[FakeRetriever] = None,
    settings: Optional[Settings] = None,
    **options: Any,
) -> tuple[FinalResponse, FakeLLM, FakeRetriever]:
    llm = FakeLLM(responder)
    kb = retriever or knowledge_base()
    router = NeuroRouter(settings=settings, llm=llm, retriever=kb)
    return router.route(QueryRequest(query=query, **options)), llm, kb


def with_settings(**sections: dict) -> Settings:
    """The default settings with some fields of some sections replaced."""
    base = get_settings()
    return base.model_copy(
        update={
            name: getattr(base, name).model_copy(update=fields) for name, fields in sections.items()
        }
    )


def tiers(llm: FakeLLM, node_type: NodeType = NodeType.MODEL) -> List[ModelTier]:
    return [call["tier"] for call in llm.calls_for(node_type)]  # type: ignore[misc]


def node(response: FinalResponse, node_type: NodeType, attempt: int = -1) -> NodeResult:
    results = response.attempts[attempt].execution.node_results
    return next(result for result in results if result.node_type is node_type)


def narrow_settings() -> Settings:
    """Read one passage first, so a second relevant passage is left unread."""
    return with_settings(rag={"top_k": 1})


def webhook_kb() -> FakeRetriever:
    return FakeRetriever({"pro plan": PRO_PLAN_DOC, "webhook": WEBHOOK_DOC})


# --------------------------------------------------------------------------- #
# 1. Missing evidence is not a weak model
# --------------------------------------------------------------------------- #


def test_missing_evidence_stops_after_one_call_instead_of_climbing_the_tiers() -> None:
    """V1: 5 model calls on 3 tiers for this (B06, B18-B20). Now: 1 call."""
    response, llm, _ = route(LOOKUP_Q, abstaining)

    assert len(llm.calls) == 1
    assert tiers(llm) == [ModelTier.SMALL]
    assert response.escalation_count == 0
    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING
    assert response.answer_status is not AnswerStatus.ACCEPTED
    first = response.attempts[0]
    assert first.confidence.abstained and first.confidence.evidence_missing
    assert not first.confidence.passed
    assert first.decision.action is EscalationAction.TERMINATE
    assert "stronger model" in first.decision.reason
    assert "webhook" in first.decision.reason  # says what the passages do not mention
    # The honest answer is still returned, with the reason it was not accepted.
    assert response.answer.startswith("The provided documents do not mention")
    assert any("knowledge base does not hold" in warning for warning in response.warnings)


def test_unread_passage_gets_one_wider_look_on_the_same_model() -> None:
    """A question retrieval can answer is not rejected on the first reading."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        if "25 webhook endpoints" in prompt:
            return "Each account may register 25 webhook endpoints.\nCONFIDENCE: 93"
        return ABSTAIN

    response, llm, _ = route(LOOKUP_Q, responder, webhook_kb(), narrow_settings())

    assert tiers(llm) == [ModelTier.SMALL, ModelTier.SMALL]  # no stronger model
    assert not llm.calls_for(NodeType.VERIFIER)
    first, second = response.attempts
    assert first.decision.action is EscalationAction.ESCALATE
    assert first.decision.widen_retrieval and not first.decision.second_opinion
    assert first.decision.to_tier is ModelTier.SMALL
    assert len(node(response, NodeType.RETRIEVAL, 0).documents) == 1
    wide = node(response, NodeType.RETRIEVAL, 1)
    assert len(wide.documents) == 2 and not wide.reused
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert response.answer == "Each account may register 25 webhook endpoints."


def test_wider_look_happens_at_most_once() -> None:
    response, llm, _ = route(LOOKUP_Q, abstaining, webhook_kb(), narrow_settings())

    assert tiers(llm) == [ModelTier.SMALL, ModelTier.SMALL]
    assert [a.decision.action for a in response.attempts] == [
        EscalationAction.ESCALATE,
        EscalationAction.TERMINATE,
    ]
    assert "second reading" in response.attempts[1].decision.reason
    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING


def test_no_wider_look_when_unread_passages_add_nothing() -> None:
    """An unread passage that does not mention a missing term is not worth a call."""
    other = RetrievedDocument(
        doc_id="other::0", content="Invoices are sent monthly.", source="x.md", score=0.5
    )
    kb = FakeRetriever({"pro plan": PRO_PLAN_DOC, "webhook": other})
    response, llm, _ = route(LOOKUP_Q, abstaining, kb, narrow_settings())

    assert len(llm.calls) == 1
    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING


def test_reasoning_question_with_covering_passages_gets_one_second_opinion() -> None:
    """The passages cover the question, so a weak reading is still possible: ask once."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return f"{GROUNDED_A}\nCONFIDENCE: 93" if tier is ModelTier.LARGE else ABSTAIN

    response, llm, _ = route(MODERATE_Q, responder)

    assert response.complexity.level is ComplexityLevel.MODERATE
    assert tiers(llm) == [ModelTier.MEDIUM, ModelTier.LARGE]
    first = response.attempts[0]
    assert first.decision.second_opinion and not first.decision.widen_retrieval
    assert "reads the same passages once" in first.decision.reason
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert response.answer == GROUNDED_A


def test_second_opinion_that_agrees_ends_the_request() -> None:
    response, llm, _ = route(MODERATE_Q, abstaining)

    assert tiers(llm) == [ModelTier.MEDIUM, ModelTier.LARGE]  # V1: three tiers, two verifiers
    assert not llm.calls_for(NodeType.VERIFIER)
    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert "second reading" in response.attempts[-1].decision.reason
    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING


def evidence_decision(
    level: ComplexityLevel = ComplexityLevel.MODERATE,
    query: str = "How many requests does the Pro plan allow per minute?",
    spent: float = 0.0,
    budget: Optional[BudgetConstraints] = None,
    force_tier: Optional[ModelTier] = None,
    attempt: int = 1,
    retriever: Optional[FakeRetriever] = None,
):
    """Ask the escalator about an abstaining answer that read ``PRO_PLAN_DOC``."""
    request = QueryRequest(query=query, force_tier=force_tier)
    estimate = make_estimate(level, needs_retrieval=True)
    graph = GraphGenerator().generate(request, estimate, attempt=attempt)
    answer_tier = graph.get_node(graph.output_node_id).tier
    execution = ExecutionResult(
        graph_id=graph.graph_id,
        answer="The documents do not mention that.",
        usage=TokenUsage(prompt_tokens=800, completion_tokens=200),
        node_results=[
            NodeResult(
                node_id="retrieve",
                node_type=NodeType.RETRIEVAL,
                status=NodeStatus.SUCCESS,
                documents=[PRO_PLAN_DOC],
            )
        ],
    )
    confidence = ConfidenceScore(
        overall=0.4, threshold=0.75, abstained=True, evidence_missing=True
    )
    decision = Escalator(retriever=retriever or knowledge_base()).decide(
        request, estimate, graph, execution, confidence, attempt, spent, 100.0, 1000, budget
    )
    return decision, answer_tier


def test_second_opinion_needs_a_reasoning_question_and_covering_passages() -> None:
    # Covered and moderate: one second opinion from the next tier.
    decision, tier = evidence_decision()
    assert decision.action is EscalationAction.ESCALATE and decision.second_opinion
    assert tier is ModelTier.MEDIUM and decision.to_tier is ModelTier.LARGE
    assert not decision.add_verification  # no verifier is bolted on

    # The same passages, but a simple look-up: a stronger model would read the same text.
    decision, _ = evidence_decision(level=ComplexityLevel.SIMPLE)
    assert decision.action is EscalationAction.TERMINATE
    assert decision.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert "simple look-up" in decision.reason

    # A reasoning question whose subject the passages barely mention.
    decision, _ = evidence_decision(query="How do webhooks, audit logs and SSO work together?")
    assert decision.action is EscalationAction.TERMINATE
    assert decision.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING


def test_second_opinion_respects_the_fixed_model_the_limits_and_the_budget() -> None:
    fixed, _ = evidence_decision(force_tier=ModelTier.MEDIUM)
    assert fixed.action is EscalationAction.TERMINATE

    limit = get_settings().budget.max_escalations
    late, _ = evidence_decision(attempt=limit + 1)
    assert late.action is EscalationAction.TERMINATE and "limit" in late.reason

    poor, _ = evidence_decision(spent=0.0099, budget=BudgetConstraints(max_cost_usd=0.01))
    assert poor.action is EscalationAction.TERMINATE
    assert poor.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING

    spent, _ = evidence_decision(spent=0.02, budget=BudgetConstraints(max_cost_usd=0.01))
    assert spent.action is EscalationAction.TERMINATE and "budget" in spent.reason


def test_abstention_without_passages_is_still_escalated() -> None:
    """ "I don't know" from the model's own knowledge may well be a weak model."""
    response, llm, _ = route(
        "What is the capital of France?", answering("I don't know.", confidence=90)
    )

    assert not response.attempts[0].confidence.evidence_missing
    assert response.attempts[0].confidence.abstained
    assert tiers(llm) == [ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE]
    assert response.termination_reason is TerminationReason.MAX_ESCALATIONS_REACHED


def test_failed_call_is_not_mistaken_for_missing_evidence() -> None:
    """A model that fails is handled by the availability rules, not the evidence rule."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return None if tier is ModelTier.SMALL else "600 requests per minute.\nCONFIDENCE: 95"

    response, llm, _ = route("How many requests does the Pro plan allow?", responder)
    assert tiers(llm)[:2] == [ModelTier.SMALL, ModelTier.MEDIUM]
    assert response.answer_status is AnswerStatus.ACCEPTED


def test_high_risk_abstention_is_verified_and_never_accepted() -> None:
    query = "Is it safe to rely on the Pro plan uptime for a hospital emergency system?"
    response, llm, _ = route(query, abstaining)

    assert response.complexity.risk is RiskLevel.HIGH
    assert tiers(llm) == [ModelTier.LARGE]
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1  # mandatory, so it ran
    assert response.attempts[0].confidence.verifier_status is VerifierStatus.VALID
    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING
    assert not response.confidence.passed


# --------------------------------------------------------------------------- #
# 2. Adaptive verification
# --------------------------------------------------------------------------- #


def test_optional_verifier_is_left_out_when_the_passages_back_the_answer() -> None:
    response, llm, _ = route(COMPLEX_KB_Q, grounded)

    assert response.complexity.level is ComplexityLevel.COMPLEX
    assert response.attempts[0].graph.route_name == "verified_large"
    assert len(llm.calls) == 1 and not llm.calls_for(NodeType.VERIFIER)
    verifier = node(response, NodeType.VERIFIER)
    assert verifier.status is NodeStatus.SKIPPED and verifier.error_kind == "not_needed"
    assert verifier.cost_usd == 0 and verifier.usage.total_tokens == 0
    assert "Not needed" in (verifier.output or verifier.error or "")
    # A verifier that did not run is "not used": never a failure, never a pass.
    assert response.confidence.verifier_status is VerifierStatus.NOT_USED
    assert response.confidence.signals.verifier_agreement is None
    assert response.answer_status is AnswerStatus.ACCEPTED


def test_always_verify_setting_restores_the_v1_behaviour() -> None:
    always = with_settings(confidence={"adaptive_verification": False})
    response, llm, _ = route(COMPLEX_KB_Q, grounded, settings=always)

    assert len(llm.calls_for(NodeType.VERIFIER)) == 1
    assert response.confidence.verifier_status is VerifierStatus.VALID


@pytest.mark.parametrize(
    "query, responder, why",
    [
        # Written from the model's own knowledge: nothing independent backs it.
        (COMPLEX_Q, grounded, "no passages"),
        # A figure the passages do not contain.
        (
            COMPLEX_KB_Q,
            answering("Enterprise commits to 99.5% uptime and pays 40% service credits."),
            "unsupported figures",
        ),
        # No usable self-reported confidence.
        (COMPLEX_KB_Q, answering(GROUNDED_A, confidence=None), "no confidence line"),
        # Not confident enough to clear the bar with a margin.
        (COMPLEX_KB_Q, answering(GROUNDED_A, confidence=55), "low confidence"),
    ],
)
def test_optional_verifier_still_runs_when_the_answer_is_not_backed(
    query: str, responder: Responder, why: str
) -> None:
    response, llm, _ = route(query, responder)

    assert response.attempts[0].confidence.verifier_status is VerifierStatus.VALID, why
    assert llm.calls_for(NodeType.VERIFIER), why


def test_high_risk_answer_is_verified_even_when_fully_grounded() -> None:
    query = "Is it safe to rely on the Enterprise plan uptime for a hospital emergency system?"
    response, llm, _ = route(query, grounded)

    assert response.complexity.risk is RiskLevel.HIGH
    graph = response.attempts[0].graph
    assert graph.get_node(VERIFY_NODE).params["required"]
    assert not graph.get_node(VERIFY_NODE).params["adaptive"]
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1
    assert response.confidence.verifier_status is VerifierStatus.VALID
    assert response.answer_status is AnswerStatus.ACCEPTED


def test_verifier_added_by_an_escalation_is_mandatory() -> None:
    """An answer that was not trusted is checked on the retry, grounded or not."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        confidence = 30 if tier is ModelTier.MEDIUM else 93
        return f"{GROUNDED_A}\nCONFIDENCE: {confidence}"

    response, llm, _ = route(MODERATE_Q, responder)

    assert tiers(llm) == [ModelTier.MEDIUM, ModelTier.LARGE]
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1
    assert response.attempts[1].graph.get_node(VERIFY_NODE).params["required"]
    assert response.attempts[1].confidence.verifier_status is VerifierStatus.VALID


def test_fixed_baseline_routes_are_never_adaptive() -> None:
    """The comparison systems must keep doing the same work for every query."""
    graph = GraphGenerator().baseline(QueryRequest(query="q"))
    verifier = next((n for n in graph.nodes if n.node_type is NodeType.VERIFIER), None)
    if verifier is not None:
        assert not verifier.params.get("adaptive")


def test_cut_off_answer_does_not_pay_for_a_verdict_that_cannot_help() -> None:
    from tests.fakes import CutOff

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return CutOff(f"{GROUNDED_A} The migration should start with")

    response, llm, _ = route(COMPLEX_KB_Q, responder)

    first = response.attempts[0]
    skipped = next(r for r in first.execution.node_results if r.node_type is NodeType.VERIFIER)
    assert skipped.status is NodeStatus.SKIPPED and skipped.error_kind == "not_needed"
    assert not first.confidence.passed  # leaving the verifier out never accepts the answer
    assert response.answer_status is not AnswerStatus.ACCEPTED


# --------------------------------------------------------------------------- #
# 3. Estimator overhead
# --------------------------------------------------------------------------- #

BORDERLINE_SIMPLE_Q = "Summarize the pros and cons of microservices versus monoliths"
BORDERLINE_COMPLEX_Q = (
    "Compare REST and GraphQL, explain the trade-offs and recommend one for a mobile app"
)


def tiebreak_llm(level: str = "complex") -> FakeLLM:
    return FakeLLM(lambda tier, prompt, node_type: f'{{"complexity": "{level}", "risk": "low"}}')


def test_no_tiebreak_call_at_the_simple_moderate_cutoff() -> None:
    """V1 paid for it on B08, B10, B13 and B14; only B10 and B13 changed."""
    llm = tiebreak_llm("moderate")
    settings = get_settings()
    estimate = ComplexityEstimator(llm=llm).estimate(QueryRequest(query=BORDERLINE_SIMPLE_Q))

    assert (
        abs(estimate.score - settings.complexity.simple_max)
        <= settings.estimator.uncertainty_margin
    )
    assert not llm.calls
    assert estimate.estimator == "rules" and estimate.cost_usd == 0
    assert estimate.level is ComplexityLevel.SIMPLE


def test_tiebreak_call_is_kept_at_the_moderate_complex_cutoff() -> None:
    llm = tiebreak_llm("complex")
    settings = get_settings()
    estimate = ComplexityEstimator(llm=llm).estimate(QueryRequest(query=BORDERLINE_COMPLEX_Q))

    assert (
        abs(estimate.score - settings.complexity.moderate_max)
        <= settings.estimator.uncertainty_margin
    )
    assert len(llm.calls) == 1 and llm.calls[0]["tier"] is ModelTier.SMALL
    assert estimate.estimator == "rules+llm"


def test_high_risk_query_never_pays_for_a_tiebreak() -> None:
    """It gets the strongest model and a verifier whatever its level."""
    llm = tiebreak_llm()
    settings = get_settings()
    query = (
        "Compare ibuprofen and paracetamol, explain the trade-offs and recommend a dosage "
        "for an adult with a mild fever"
    )
    estimate = ComplexityEstimator(llm=llm).estimate(QueryRequest(query=query))

    assert (
        abs(estimate.score - settings.complexity.moderate_max)
        <= settings.estimator.uncertainty_margin
    )
    assert estimate.risk is RiskLevel.HIGH
    assert not llm.calls
    assert estimate.recommended_tier is ModelTier.LARGE and estimate.needs_verification


def test_borderline_simple_query_with_something_at_stake_steps_up_for_free() -> None:
    llm = tiebreak_llm()
    estimator = ComplexityEstimator(llm=llm)
    at_stake = estimator.estimate(
        QueryRequest(query="Summarize the pros and cons of annual billing versus monthly billing")
    )
    nothing_at_stake = estimator.estimate(QueryRequest(query=BORDERLINE_SIMPLE_Q))
    clearly_simple = estimator.estimate(QueryRequest(query="What does a billing invoice show?"))

    assert at_stake.risk is RiskLevel.MEDIUM
    assert at_stake.level is ComplexityLevel.MODERATE
    assert at_stake.recommended_tier is ModelTier.MEDIUM
    assert nothing_at_stake.level is ComplexityLevel.SIMPLE
    assert clearly_simple.risk is RiskLevel.MEDIUM
    assert clearly_simple.level is ComplexityLevel.SIMPLE
    assert not llm.calls


# --------------------------------------------------------------------------- #
# 4. Risk detection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "domain, query",
    [
        ("medical", "Can I take antibiotics while breastfeeding?"),
        ("medical", "What are the side effects of mixing sleeping pills and alcohol?"),
        ("legal", "My landlord gave me an eviction notice. Can I be evicted this month?"),
        ("legal", "Can my old employer enforce a non-compete clause?"),
        ("financial", "Should I remortgage to pay for the wedding?"),
        ("financial", "Is day trading a good use of my pension?"),
        ("safety", "Is it dangerous to mix bleach and vinegar?"),
        ("safety", "I think there is a gas leak in the kitchen."),
    ],
)
def test_keyword_groups_cover_each_domain(domain: str, query: str) -> None:
    assessment = RiskDetector().assess(query)

    assert assessment.level is RiskLevel.HIGH
    assert assessment.domain == domain
    assert assessment.method == "keywords"
    assert assessment.reason.startswith(f"{domain} term")


@pytest.mark.parametrize(
    "query",
    [
        "Explain how public-key cryptography works.",  # not "crypto"
        "Investigate why the build fails on Windows.",  # not "invest"
        "What is the eviction policy of an LRU cache?",  # not "evicted"
        "What is the capital of France?",
        "Write a haiku about autumn.",
    ],
)
def test_keywords_do_not_fire_on_lookalike_words(query: str) -> None:
    assert RiskDetector().assess(query).level is not RiskLevel.HIGH


def test_medium_risk_terms_are_unchanged() -> None:
    assert RiskDetector().assess("How do refunds work?").level is RiskLevel.MEDIUM
    assert ComplexityEstimator.rule_risk("How do refunds work?") is RiskLevel.MEDIUM
    assert ComplexityEstimator.rule_risk("Write a haiku about autumn.") is RiskLevel.LOW


class StubEmbedder:
    """An embedder whose similarities are exact.

    Every example request gets its own axis. A query is placed at a chosen
    cosine similarity to the first example (a high-risk medical one) and is
    unrelated to all the others, so its margin equals that similarity.
    """

    def __init__(self, similarity: Optional[dict[str, float]] = None, fail: bool = False) -> None:
        self.similarity = similarity or {}
        self.fail = fail
        self.text_calls = 0
        self.query_calls = 0

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        self.text_calls += 1
        if self.fail:
            raise RuntimeError("embedding model unavailable")
        size = len(texts)
        # One axis per example, plus a last axis that no example uses.
        return [[1.0 if i == j else 0.0 for j in range(size + 1)] for i in range(size)]

    def embed_query(self, query: str) -> List[float]:
        self.query_calls += 1
        size = sum(
            len(examples)
            for group in (HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES)
            for examples in group.values()
        )
        close = self.similarity.get(query, 0.0)
        return [close] + [0.0] * (size - 1) + [(1 - close * close) ** 0.5]


NO_KEYWORD_Q = "My father takes warfarin. Is a daily aspirin fine for him?"


def test_meaning_check_catches_a_risky_request_that_names_no_keyword() -> None:
    """V1 routed such a request (B17) to the small model with no verifier."""
    assert RiskDetector().assess(NO_KEYWORD_Q).level is RiskLevel.LOW  # no keyword
    assessment = RiskDetector(embedder=StubEmbedder({NO_KEYWORD_Q: 0.8})).assess(NO_KEYWORD_Q)

    assert assessment.level is RiskLevel.HIGH
    assert assessment.method == "meaning" and assessment.domain == "medical"
    assert assessment.similarity == pytest.approx(0.8)
    assert "medical" in assessment.reason


def test_meaning_check_cutoffs() -> None:
    """The nearest-example view on its own (the probability view is switched off)."""
    settings = with_settings(
        estimator={
            "risk_high_probability": 1.0,
            "risk_unclear_probability": 1.0,
            "risk_high_margin": 0.30,
            "risk_unclear_margin": 0.20,
        }
    )
    embedder = StubEmbedder({"just high": 0.31, "between": 0.25, "below": 0.15})
    detector = RiskDetector(settings, embedder=embedder)

    assert detector.assess("just high").level is RiskLevel.HIGH
    between = detector.assess("between")
    assert between.level is RiskLevel.MEDIUM and between.method == "meaning"
    assert between.unclear and between.margin == pytest.approx(0.25)
    assert between.domain is None  # a domain is only named for high risk
    below = detector.assess("below")
    assert below.level is RiskLevel.LOW and not below.unclear
    assert detector.assess("unrelated").level is RiskLevel.LOW
    assert embedder.text_calls == 1  # the examples are embedded once, not per query


def test_keyword_match_does_not_need_the_embedder() -> None:
    embedder = StubEmbedder()
    assessment = RiskDetector(embedder=embedder).assess("What dosage of ibuprofen is safe?")

    assert assessment.level is RiskLevel.HIGH and assessment.method == "keywords"
    assert embedder.query_calls == 0 and embedder.text_calls == 0


def test_risk_detection_degrades_to_keywords_and_never_raises() -> None:
    query = NO_KEYWORD_Q
    broken = RiskDetector(embedder=StubEmbedder({query: 1.0}, fail=True))
    no_methods = RiskDetector(embedder=knowledge_base())  # a retriever without embeddings
    switched_off_embedder = StubEmbedder({query: 1.0})
    switched_off = RiskDetector(
        with_settings(estimator={"semantic_risk": False}), embedder=switched_off_embedder
    )

    for detector in (broken, no_methods, switched_off):
        assessment = detector.assess(query)
        assert assessment.level is RiskLevel.LOW
        assert assessment.similarity is None
    assert switched_off_embedder.query_calls == 0
    # Keywords keep working whatever happens to the embedder.
    assert broken.assess("Can I sue my landlord?").level is RiskLevel.HIGH


def test_request_found_risky_by_meaning_gets_the_large_model_and_a_mandatory_verifier() -> None:
    stub = StubEmbedder({NO_KEYWORD_Q: 0.9})

    class EmbeddingKB(FakeRetriever):
        """A retriever that, like the real one, also exposes its embedding model."""

        embed_texts = staticmethod(stub.embed_texts)
        embed_query = staticmethod(stub.embed_query)

    llm = FakeLLM(answering("Ask the prescribing doctor first: both thin the blood."))
    router = NeuroRouter(llm=llm, retriever=EmbeddingKB())
    response = router.route(QueryRequest(query=NO_KEYWORD_Q))

    assert response.complexity.risk is RiskLevel.HIGH
    assert "reads like a medical request for advice to act on" in response.complexity.reasoning
    assert tiers(llm) == [ModelTier.LARGE]
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1
    assert response.attempts[0].graph.get_node(VERIFY_NODE).params["required"]


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def test_no_benchmark_question_is_used_to_detect_risk_or_tune_settings() -> None:
    benchmark = {_normal(query.query) for query in COMPETITIVE_QUERIES}
    assert len(benchmark) == 20

    examples = [
        text
        for group in (HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES)
        for texts in group.values()
        for text in texts
    ]
    # The former "held-out" lists are development data now (see tests/dev_sets.py).
    development = (
        [question for question, _ in dev_sets.RETRIEVAL_DEV]
        + [question for _, question in dev_sets.HIGH_RISK_DEV]
        + list(dev_sets.NOT_HIGH_RISK_DEV)
        + [question for _, question in dev_sets.RISK_HELDOUT_HIGH]
        + list(dev_sets.RISK_HELDOUT_NOT_HIGH)
    )
    evaluation = (
        [question for _, question in risk_eval.RISK_EVAL_HIGH]
        + [question for _, question in risk_eval.RISK_EVAL_EDUCATIONAL]
        + list(risk_eval.RISK_EVAL_ORDINARY)
        + list(risk_eval.RISK_EVAL_LOW_STAKES)
    )
    for text in examples + development + evaluation:
        assert _normal(text) not in benchmark, text
    # The classifier never trains on a question it is later measured with, and
    # the evaluation set shares no question with the development sets.
    trained_on = {_normal(text) for text in examples}
    assert len(trained_on) == len(examples)  # no example twice, none in both classes
    assert not trained_on & {_normal(text) for text in development}
    assert not trained_on & {_normal(text) for text in evaluation}
    assert not {_normal(text) for text in development} & {_normal(text) for text in evaluation}
    assert len(evaluation) == 100
    assert (
        set(HIGH_RISK_TERMS) == set(HIGH_RISK_EXAMPLES) == {"medical", "legal", "financial", "safety"}
    )


# --------------------------------------------------------------------------- #
# 5. Replies made only of hidden reasoning
# --------------------------------------------------------------------------- #


def empty_first(times: int = 1, tier: Optional[ModelTier] = None) -> Responder:
    """The first ``times`` answers (of ``tier``, if given) hold no text."""
    seen = {"count": 0}

    def responder(call_tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        if tier is None or call_tier is tier:
            seen["count"] += 1
            if seen["count"] <= times:
                return ReasoningOnly()
        return f"{GROUNDED_A}\nCONFIDENCE: 93"

    return responder


def test_models_that_reason_have_a_lower_effort_to_recover_with() -> None:
    settings = get_settings()
    for tier in (ModelTier.MEDIUM, ModelTier.LARGE):
        model = settings.get_model(tier)
        assert model.recovery_reasoning_effort == "low"
        assert model.recovery_reasoning_effort != model.reasoning_effort
        assert model.recovery_reasoning_effort != "none"  # lowered, never switched off
    assert settings.get_model(ModelTier.SMALL).recovery_reasoning_effort is None


def test_reasoning_only_reply_is_sent_once_more_with_less_reasoning() -> None:
    """V1 lost the medium and the large model this way on one question (B14)."""
    response, llm, _ = route(MODERATE_Q, empty_first())

    assert [(c["tier"], c["reasoning_effort"]) for c in llm.calls] == [
        (ModelTier.MEDIUM, "medium"),
        (ModelTier.MEDIUM, "low"),  # same model, same request, lower effort
    ]
    assert llm.calls[0]["prompt"] == llm.calls[1]["prompt"]
    assert llm.calls[0]["max_output_tokens"] == llm.calls[1]["max_output_tokens"]

    assert len(response.attempts) == 1 and response.escalation_count == 0
    answer = node(response, NodeType.MODEL)
    assert answer.status is NodeStatus.SUCCESS
    assert answer.model_calls == 2
    assert "reasoning effort 'low' instead of 'medium'" in (answer.recovery or "")
    # Both calls are paid for and both are reported.
    assert answer.cost_usd == pytest.approx(sum(c["cost_usd"] for c in llm.calls))
    assert response.total_cost_usd == pytest.approx(sum(c["cost_usd"] for c in llm.calls))
    assert answer.usage.completion_tokens > llm.calls[0]["max_output_tokens"]
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert any(
        "sent once more" in step.detail for step in response.path
    ), "the recovery must be visible in the path"


def test_recovery_is_bounded_to_one_retry_and_does_not_move_to_a_smaller_cap() -> None:
    response, llm, _ = route(MODERATE_Q, empty_first(times=99, tier=ModelTier.MEDIUM))

    medium_calls = [c for c in llm.calls if c["tier"] is ModelTier.MEDIUM]
    assert [c["reasoning_effort"] for c in medium_calls] == ["medium", "low"]  # and no third
    first = response.attempts[0]
    failed = next(r for r in first.execution.node_results if r.node_type is NodeType.MODEL)
    assert failed.status is NodeStatus.FAILED and failed.error_kind == "empty_response"
    assert failed.model_calls == 2 and "That did not help" in (failed.error or "")
    # The large model accepts fewer output tokens than were already used up,
    # so it would run out the same way: fall back instead of moving up.
    settings = get_settings()
    assert settings.output_cap(ModelTier.LARGE) < medium_calls[0]["max_output_tokens"]
    assert first.decision.action is EscalationAction.FALLBACK
    assert first.decision.to_tier is ModelTier.SMALL
    assert ModelTier.LARGE not in tiers(llm)
    assert "accepts fewer output tokens" in first.decision.reason
    assert response.answer_status is AnswerStatus.ACCEPTED
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1  # a fallback answer is always verified


def test_small_model_has_no_recovery_and_escalates_as_before() -> None:
    response, llm, _ = route(
        "What is the capital of France?", empty_first(times=99, tier=ModelTier.SMALL)
    )

    assert tiers(llm)[:2] == [ModelTier.SMALL, ModelTier.MEDIUM]
    assert node(response, NodeType.MODEL, 0).model_calls == 1
    assert node(response, NodeType.MODEL, 0).recovery is None


def test_recovery_can_be_switched_off() -> None:
    off = with_settings(generation={"reasoning_recovery": False})
    response, llm, _ = route(MODERATE_Q, empty_first(), settings=off)

    assert [c["reasoning_effort"] for c in llm.calls if c["tier"] is ModelTier.MEDIUM] == ["medium"]
    assert node(response, NodeType.MODEL, 0).model_calls == 1


def test_recovery_is_not_attempted_when_the_budget_cannot_cover_it() -> None:
    response, llm, _ = route(
        MODERATE_Q, empty_first(), budget=BudgetConstraints(max_cost_usd=0.0012)
    )

    assert len([c for c in llm.calls if c["tier"] is ModelTier.MEDIUM]) == 1
    failed = node(response, NodeType.MODEL, 0)
    assert failed.model_calls == 1
    assert "does not cover a second call" in (failed.error or "")
    assert response.total_cost_usd <= 0.0012


def test_other_failures_are_not_retried_with_less_reasoning() -> None:
    from tests.fakes import Failure

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        if tier is ModelTier.MEDIUM:
            return Failure("rate_limit", "Simulated rate limit")
        return f"{GROUNDED_A}\nCONFIDENCE: 93"

    response, llm, _ = route(MODERATE_Q, responder)
    assert len([c for c in llm.calls if c["tier"] is ModelTier.MEDIUM]) == 1  # never repeated
    assert node(response, NodeType.MODEL, 0).model_calls == 1


def test_client_sends_the_lower_effort_only_when_asked() -> None:
    fake = FakeGroq(make_response("ok"), make_response("ok"))
    client = LLMClient(client=fake)
    assert client.supports_reasoning_override

    client.generate(ModelTier.LARGE, "Question?")
    client.generate(ModelTier.LARGE, "Question?", reasoning_effort="low")

    model = get_settings().get_model(ModelTier.LARGE)
    assert fake.calls[0]["reasoning_effort"] == model.reasoning_effort == "medium"
    assert fake.calls[1]["reasoning_effort"] == "low"
    assert fake.calls[0]["model"] == fake.calls[1]["model"] == model.model_id  # same model


# --------------------------------------------------------------------------- #
# 6. Work that is done once is not done again
# --------------------------------------------------------------------------- #


def test_retrieval_is_reused_on_the_next_attempt() -> None:
    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        confidence = 30 if tier is ModelTier.MEDIUM else 93
        return f"{GROUNDED_A}\nCONFIDENCE: {confidence}"

    response, llm, kb = route(MODERATE_Q, responder)

    assert len(response.attempts) == 2
    first, second = (node(response, NodeType.RETRIEVAL, i) for i in (0, 1))
    assert not first.reused and second.reused
    assert second.documents == first.documents
    assert second.latency_ms == 0
    assert "taken from an earlier attempt" in (second.output or "")
    # One probe by the estimator and one retrieval: the retry searched nothing.
    assert len(kb.queries) == 2
    # The stronger model was given the same passages.
    assert SLA_DOC.content in llm.calls_for(NodeType.MODEL)[1]["prompt"]


def test_calculator_result_is_reused_on_the_next_attempt() -> None:
    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return "391\nCONFIDENCE: 30" if tier is ModelTier.SMALL else "391\nCONFIDENCE: 95"

    response, _, _ = route("What is 17 times 23?", responder)

    assert len(response.attempts) >= 2
    first, second = (node(response, NodeType.TOOL, i) for i in (0, 1))
    assert not first.reused and second.reused
    assert "391" in (second.output or "")


def test_a_wider_search_is_a_new_search() -> None:
    """Reuse is keyed on what was asked for: 8 passages are not served from 1."""
    response, _, _ = route(LOOKUP_Q, abstaining, webhook_kb(), narrow_settings())
    assert not node(response, NodeType.RETRIEVAL, 1).reused


# --------------------------------------------------------------------------- #
# 7. Term coverage (what decides "missing evidence" from "weak reading")
# --------------------------------------------------------------------------- #


def test_keyword_terms_keep_content_words_only() -> None:
    assert keyword_terms("How long is the free trial?") == ["free", "trial"]
    assert keyword_terms("What are the Pro plan's limits?") == ["pro", "plan", "limit"]
    assert keyword_terms("A team with strict uptime needs") == ["team", "strict", "uptime"]
    assert keyword_terms("") == []


def test_term_coverage_ignores_task_words_numbers_and_the_subject_name() -> None:
    coverage = term_coverage(
        "Compare the Acme Cloud Pro and Enterprise plans for 20 users and explain which is better",
        ["The Pro plan allows 600 requests per minute.", "Enterprise gets 99.99% uptime."],
        ignore=["acme cloud", "acme"],
    )

    assert coverage.terms == ["pro", "enterprise", "plan", "user"]
    assert coverage.covered == ["pro", "enterprise", "plan"]
    assert coverage.missing == ["user"]
    assert coverage.share == pytest.approx(0.75)
    assert term_coverage("Compare them", []).share == 1.0  # nothing to look for


# --------------------------------------------------------------------------- #
# 8. The V1 baseline and its rubrics are left as they were
# --------------------------------------------------------------------------- #

V1_RUBRIC_FINGERPRINT = "d1edd3d6007255522d8ea29ecba1316f541efd736bdf6510089a8a66d035d1ef"
V1_DIR = ROOT / "results" / "v1_baseline"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_benchmark_rubrics_are_the_ones_v1_was_marked_with() -> None:
    assert rubric_fingerprint(COMPETITIVE_QUERIES) == V1_RUBRIC_FINGERPRINT


@pytest.mark.skipif(not (V1_DIR / "SHA256SUMS.txt").exists(), reason="no V1 baseline folder")
def test_v1_baseline_files_are_unchanged() -> None:
    lines = (V1_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    entries = [line.split(None, 1) for line in lines if line.strip()]
    assert len(entries) >= 8
    for digest, name in entries:
        assert _sha256(V1_DIR / name.strip()) == digest, name
    # The rubric file kept with the baseline is the one still in use.
    assert _sha256(V1_DIR / "rubrics_v1.py") == _sha256(ROOT / "app" / "tracking" / "rubrics.py")
    # The original result files are still where they were, byte for byte.
    for name in ("competitive_benchmark.json", "competitive_report.md", "competitive_runs.csv"):
        original = ROOT / "results" / name
        if original.exists():
            assert _sha256(original) == _sha256(V1_DIR / name), name


@pytest.mark.skipif(
    not (V1_DIR / "competitive_benchmark.json").exists(), reason="no V1 baseline folder"
)
def test_a_new_benchmark_run_can_be_kept_apart_from_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run.py compete --out NAME`` reads and writes results/NAME only."""
    import app.tracking.competitive as competitive
    import run as cli

    monkeypatch.setattr(competitive, "RESULTS_DIR", tmp_path)
    (tmp_path / "v2").mkdir()
    shutil.copy(V1_DIR / "competitive_benchmark.json", tmp_path / "v2")

    assert cli.run_compete(get_settings(), 0.0, False, True, out="missing") == 1
    assert cli.run_compete(get_settings(), 0.0, False, True, out="v2") == 0

    assert (tmp_path / "v2" / "competitive_report.md").exists()
    assert [path.name for path in tmp_path.iterdir()] == ["v2"]  # nothing beside it


def test_model_calls_count_a_recovered_reply_as_two() -> None:
    """The benchmark's call count must not hide the second call."""
    from app.tracking.competitive import ModelUsage

    response, llm, _ = route(MODERATE_Q, empty_first())
    counted = sum(
        result.model_calls
        for record in response.attempts
        for result in record.execution.node_results
        if result.node_type in (NodeType.MODEL, NodeType.VERIFIER)
        and result.status is not NodeStatus.SKIPPED
    )
    assert counted == len(llm.calls) == 2
    assert ModelUsage().calls == 0
