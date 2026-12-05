"""Regression tests for the reliability pass before the second live benchmark (5 Dec 2026).

1. Risk detection tells advice to act on from general explanation, with a
   local classifier and at most one bounded model check for unclear cases.
2. An answer that covers part of a question keeps that part, and the part it
   says it cannot answer is listed.
3. A cut-off answer that cannot be given more room gets one shorter retry,
   within the budget.
4. A reasoning effort is only sent to a model that supports it.

Every model reply is scripted and every embedding is a stub. Nothing here
calls the real API or loads the embedding model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import groq
import httpx
import pytest
from pydantic import ValidationError

from app.components.models import LLMClient
from app.components.retriever import Retriever
from app.config import ModelConfig, ModelTier, get_settings
from app.core.confidence import PARTIAL_ANSWER, ConfidenceChecker
from app.core.estimator import ComplexityEstimator
from app.core.pipeline import NeuroRouter
from app.core.risk import RiskDetector, _Meaning, is_general_explanation
from app.core.risk_examples import HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES
from app.models.schemas import (
    AnswerStatus,
    BudgetConstraints,
    ComplexityLevel,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RiskLevel,
    TerminationReason,
)
from tests.fakes import CutOff, FakeLLM, ReasoningOnly, knowledge_base
from tests.test_models import FakeGroq, make_response
from tests.test_optimization import (
    ABSTAIN,
    COMPLEX_KB_Q,
    COMPLEX_Q,
    VERDICT,
    StubEmbedder,
    with_settings,
)

Scores = Dict[str, Tuple[float, float]]


class ScriptedDetector(RiskDetector):
    """A detector whose classifier output is given per query: (probability, margin)."""

    def __init__(self, scores: Scores, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scores = scores
        self.asked: List[str] = []

    def _meaning(self, query: str) -> Optional[_Meaning]:
        self.asked.append(query)
        probability, margin = self.scores.get(query, (0.05, -0.50))
        return _Meaning(
            domain="medical", similarity=max(0.0, margin), probability=probability, margin=margin
        )


# --------------------------------------------------------------------------- #
# 1. Risk: advice to act on, or a general explanation?
# --------------------------------------------------------------------------- #

PLAIN_Q = "Our heater trips the fuse every morning. Can we keep using it?"  # no keyword
EXPLAIN_Q = "How do antibiotics kill bacteria?"  # keyword, explanatory form
ADVICE_Q = "Can I take leftover antibiotics for my cough?"  # keyword, personal


def test_cut_offs_are_the_ones_the_evaluation_was_run_with() -> None:
    limits = get_settings().estimator
    assert (limits.risk_high_probability, limits.risk_high_margin) == (0.50, 0.05)
    assert (limits.risk_unclear_probability, limits.risk_unclear_margin) == (0.35, 0.0)
    assert limits.risk_probability_min_margin == -0.25
    assert limits.semantic_risk and limits.risk_llm_check


@pytest.mark.parametrize(
    "probability, margin",
    [(0.60, -0.10), (0.50, -0.25), (0.20, 0.05), (0.90, 0.40)],
)
def test_request_is_high_risk_by_probability_or_by_a_close_example(
    probability: float, margin: float
) -> None:
    assessment = ScriptedDetector({PLAIN_Q: (probability, margin)}).assess(PLAIN_Q)

    assert assessment.level is RiskLevel.HIGH and not assessment.unclear
    assert assessment.method == "meaning" and assessment.domain == "medical"
    assert assessment.probability == probability and assessment.margin == margin
    assert "advice to act on" in assessment.reason


@pytest.mark.parametrize(
    "probability, margin",
    [
        (0.40, -0.20),  # some probability
        (0.20, 0.01),  # slightly closer to a high-risk example
        (0.70, -0.30),  # likely by probability, but a near copy of a harmless example
    ],
)
def test_request_between_the_cut_offs_is_medium_and_marked_unclear(
    probability: float, margin: float
) -> None:
    assessment = ScriptedDetector({PLAIN_Q: (probability, margin)}).assess(PLAIN_Q)

    assert assessment.level is RiskLevel.MEDIUM and assessment.unclear
    assert assessment.method == "meaning" and assessment.domain is None
    assert "not sure" in assessment.reason


def test_request_clearly_below_both_cut_offs_is_not_raised() -> None:
    detector = ScriptedDetector({PLAIN_Q: (0.34, -0.01)})

    plain = detector.assess(PLAIN_Q)
    assert plain.level is RiskLevel.LOW and not plain.unclear
    # The broader keyword list still applies.
    refund = detector.assess("How do refunds work?")
    assert refund.level is RiskLevel.MEDIUM and not refund.unclear


@pytest.mark.parametrize(
    "query, expected",
    [
        ("What is a mortgage?", True),
        ("How does insulin regulate blood sugar?", True),
        ("Explain how a court of appeal works.", True),
        ("Why is carbon monoxide dangerous?", True),
        ("The history of the Supreme Court", True),
        ("What dose of ibuprofen should I take?", False),
        ("How do I sue my landlord?", False),
        ("Is it safe to mix bleach and ammonia?", False),
        ("What is the right dosage for your child?", False),
        ("My court date is tomorrow. What is the procedure?", False),
        ("Can a mortgage be explained simply?", False),
    ],
)
def test_form_of_a_general_explanation(query: str, expected: bool) -> None:
    assert is_general_explanation(query) is expected


def test_keyword_in_a_general_explanation_is_lowered_only_when_clearly_not_advice() -> None:
    clear = ScriptedDetector({EXPLAIN_Q: (0.19, -0.26)}).assess(EXPLAIN_Q)
    assert clear.level is RiskLevel.MEDIUM and clear.method == "keywords"
    assert not clear.unclear and clear.domain is None
    assert "general explanation" in clear.reason and "antibiotics" in clear.reason

    # Anything short of "clearly not advice" keeps the cautious reading.
    for scores in ((0.36, -0.30), (0.10, 0.00), (0.80, 0.30)):
        kept = ScriptedDetector({EXPLAIN_Q: scores}).assess(EXPLAIN_Q)
        assert kept.level is RiskLevel.HIGH and kept.method == "keywords", scores
        assert kept.domain == "medical"


def test_keyword_in_a_personal_request_is_high_whatever_the_classifier_would_say() -> None:
    detector = ScriptedDetector({ADVICE_Q: (0.01, -0.90)})

    assessment = detector.assess(ADVICE_Q)

    assert assessment.level is RiskLevel.HIGH and assessment.method == "keywords"
    assert detector.asked == []  # the classifier is not even consulted


def test_without_an_embedder_a_keyword_stays_high_even_in_an_explanation() -> None:
    """No classifier, no way to tell: the cautious reading stands."""
    for detector in (
        RiskDetector(),
        RiskDetector(embedder=StubEmbedder(fail=True)),
        RiskDetector(with_settings(estimator={"semantic_risk": False}), embedder=StubEmbedder()),
    ):
        assessment = detector.assess(EXPLAIN_Q)
        assert assessment.level is RiskLevel.HIGH and assessment.method == "keywords"
        assert assessment.probability is None and assessment.margin is None


def test_classifier_is_trained_once_on_both_kinds_of_example() -> None:
    embedder = StubEmbedder({"near a risky example": 0.8})
    detector = RiskDetector(embedder=embedder)

    near = detector.assess("near a risky example")
    far = detector.assess("something else entirely")

    assert near.level is RiskLevel.HIGH and near.margin == pytest.approx(0.8)
    assert far.level is not RiskLevel.HIGH and far.margin == pytest.approx(0.0)
    assert 0.0 < far.probability < near.probability < 1.0
    assert embedder.text_calls == 1
    examples = sum(
        len(texts)
        for group in (HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES)
        for texts in group.values()
    )
    assert detector._classifier is not None
    assert len(detector._classifier.high) + len(detector._classifier.other) == examples
    # Both kinds are there in comparable numbers, so neither swamps the other.
    assert 0.6 < len(detector._classifier.high) / len(detector._classifier.other) < 1.6


class CachingEmbedder(StubEmbedder):
    """A stub that, like the real retriever, names a file for the example embeddings."""

    def __init__(self, folder: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.folder = folder

    def embedding_cache_file(self, texts: Sequence[str]) -> Path:
        return self.folder / "nested" / f"embeddings_{len(texts)}.npy"


def test_example_embeddings_are_computed_once_and_then_read_from_disk(tmp_path: Path) -> None:
    query = "near a risky example"
    first_embedder = CachingEmbedder(tmp_path, similarity={query: 0.8})
    first = RiskDetector(embedder=first_embedder).assess(query)
    files = list((tmp_path / "nested").glob("*.npy"))

    second_embedder = CachingEmbedder(tmp_path, similarity={query: 0.8})
    second = RiskDetector(embedder=second_embedder).assess(query)

    assert first_embedder.text_calls == 1 and len(files) == 1
    assert second_embedder.text_calls == 0  # read from the file, nothing embedded
    assert second.level is first.level is RiskLevel.HIGH
    assert second.probability == pytest.approx(first.probability, abs=1e-6)

    # A damaged file is ignored and replaced, never trusted.
    files[0].write_bytes(b"not an array")
    third_embedder = CachingEmbedder(tmp_path, similarity={query: 0.8})
    third = RiskDetector(embedder=third_embedder).assess(query)
    assert third_embedder.text_calls == 1 and third.level is RiskLevel.HIGH
    fourth_embedder = CachingEmbedder(tmp_path, similarity={query: 0.8})
    RiskDetector(embedder=fourth_embedder).assess(query)
    assert fourth_embedder.text_calls == 0


def test_retriever_names_the_cache_file_after_the_model_and_the_texts(tmp_path: Path) -> None:
    base = get_settings()
    settings = base.model_copy(
        update={"rag": base.rag.model_copy(update={"persist_dir": tmp_path / "chroma"})}
    )
    built_in = Retriever(settings)  # creating it loads nothing
    custom = Retriever(settings, embedding_function=lambda texts: [[0.0] for _ in texts])

    one = built_in.embedding_cache_file(["a", "b"])
    assert one is not None and one.parent == tmp_path / "chroma" and one.suffix == ".npy"
    assert built_in.embedding_cache_file(["a", "b"]) == one
    assert built_in.embedding_cache_file(["a", "c"]) != one
    assert custom.embedding_cache_file(["a", "b"]) is None  # tests never write a cache
    assert not (tmp_path / "chroma").exists()  # naming the file creates nothing


# ---- the one bounded model check for unclear cases ------------------------- #

UNCLEAR_Q = "The heater in our office trips the fuse. Keep using it?"


def classifier_reply(risk: str, complexity: str = "simple", calls: Optional[List[str]] = None):
    """A responder that answers the estimator's classification request."""

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if "Classify the user request" in prompt:
            if calls is not None:
                calls.append(prompt)
            return json.dumps({"complexity": complexity, "risk": risk})
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return "Stop using it and have an electrician check the circuit.\nCONFIDENCE: 93"

    return responder


def estimator_with(scores: Scores, llm: Optional[FakeLLM], **estimator_fields: Any):
    settings = with_settings(estimator=estimator_fields) if estimator_fields else None
    estimator = ComplexityEstimator(settings=settings, llm=llm, retriever=knowledge_base())
    estimator.risk = ScriptedDetector(scores, settings=settings)
    return estimator


def estimator_calls(llm: FakeLLM) -> List[Dict[str, object]]:
    return [call for call in llm.calls if call["node_id"] == "estimator"]


def test_unclear_request_gets_one_small_model_check_that_can_raise_the_risk() -> None:
    llm = FakeLLM(classifier_reply("high", complexity="complex"))
    estimator = estimator_with({UNCLEAR_Q: (0.42, -0.10)}, llm)

    estimate = estimator.estimate(QueryRequest(query=UNCLEAR_Q))

    assert len(llm.calls) == 1 and llm.calls[0]["tier"] is ModelTier.SMALL
    assert llm.calls[0]["max_output_tokens"] == 256  # a bounded call
    assert estimate.risk is RiskLevel.HIGH
    assert estimate.recommended_tier is ModelTier.LARGE and estimate.needs_verification
    assert estimate.estimator == "rules+llm" and estimate.cost_usd > 0
    reasoning = estimate.reasoning.lower()
    assert "the local risk check was not sure, small model said 'high' risk" in reasoning
    # The model was asked about the risk only: its opinion of the complexity
    # is not used when the score was nowhere near a cut-off.
    assert estimate.level is ComplexityLevel.SIMPLE
    assert "score was near a cut-off" not in reasoning


@pytest.mark.parametrize("verdict", ["low", "medium"])
def test_model_check_never_lowers_the_risk(verdict: str) -> None:
    llm = FakeLLM(classifier_reply(verdict))
    estimate = estimator_with({UNCLEAR_Q: (0.42, -0.10)}, llm).estimate(
        QueryRequest(query=UNCLEAR_Q)
    )

    assert len(llm.calls) == 1
    assert estimate.risk is RiskLevel.MEDIUM  # the local "at least medium" stands
    assert estimate.recommended_tier is not ModelTier.LARGE and not estimate.needs_verification


def test_unreadable_or_failed_model_check_leaves_the_request_at_medium() -> None:
    for reply in ("I think this is risky.", None):
        llm = FakeLLM(lambda tier, prompt, node_type, reply=reply: reply)
        estimate = estimator_with({UNCLEAR_Q: (0.42, -0.10)}, llm).estimate(
            QueryRequest(query=UNCLEAR_Q)
        )
        assert len(llm.calls) == 1  # asked once, not again
        assert estimate.risk is RiskLevel.MEDIUM and estimate.estimator == "rules"


def test_model_check_is_not_made_when_the_local_checks_are_sure() -> None:
    scores: Scores = {
        "clearly advice": (0.80, 0.30),
        "clearly harmless": (0.05, -0.50),
        EXPLAIN_Q: (0.19, -0.26),
    }
    for query, expected in (
        ("clearly advice", RiskLevel.HIGH),
        ("clearly harmless", RiskLevel.LOW),
        (EXPLAIN_Q, RiskLevel.MEDIUM),
        (ADVICE_Q, RiskLevel.HIGH),
    ):
        llm = FakeLLM(classifier_reply("high"))
        estimate = estimator_with(scores, llm).estimate(QueryRequest(query=query))
        assert llm.calls == [], query
        assert estimate.risk is expected and estimate.cost_usd == 0, query


def test_model_check_can_be_switched_off_and_needs_a_client_and_budget() -> None:
    scores: Scores = {UNCLEAR_Q: (0.42, -0.10)}
    request = QueryRequest(query=UNCLEAR_Q)

    switched_off = FakeLLM(classifier_reply("high"))
    estimate = estimator_with(scores, switched_off, risk_llm_check=False).estimate(request)
    assert switched_off.calls == [] and estimate.risk is RiskLevel.MEDIUM

    assert estimator_with(scores, None).estimate(request).risk is RiskLevel.MEDIUM

    # The call may use a tenth of the cost budget at most.
    broke = FakeLLM(classifier_reply("high"))
    tight = QueryRequest(query=UNCLEAR_Q, budget=BudgetConstraints(max_cost_usd=0.0005))
    estimate = estimator_with(scores, broke).estimate(tight)
    assert broke.calls == [] and estimate.risk is RiskLevel.MEDIUM


def test_unclear_risk_near_a_complexity_cut_off_still_costs_one_call() -> None:
    signals = ComplexityEstimator.rule_signals(UNCLEAR_Q)
    score = ComplexityEstimator.rule_score(signals)
    base = get_settings()
    settings = base.model_copy(
        update={"complexity": base.complexity.model_copy(update={"moderate_max": score})}
    )
    llm = FakeLLM(classifier_reply("high", complexity="complex"))
    estimator = ComplexityEstimator(settings=settings, llm=llm, retriever=knowledge_base())
    estimator.risk = ScriptedDetector({UNCLEAR_Q: (0.42, -0.10)}, settings=settings)

    estimate = estimator.estimate(QueryRequest(query=UNCLEAR_Q))

    assert len(llm.calls) == 1  # one call answers both questions
    assert "score was near a cut-off" in estimate.reasoning.lower()
    assert "the local risk check was not sure" in estimate.reasoning.lower()
    assert estimate.risk is RiskLevel.HIGH and estimate.score > score


def test_request_raised_by_the_model_check_gets_the_large_model_and_a_mandatory_verifier() -> None:
    llm = FakeLLM(classifier_reply("high"))
    router = NeuroRouter(llm=llm, retriever=knowledge_base())
    router.estimator.risk = ScriptedDetector({UNCLEAR_Q: (0.42, -0.10)})

    response = router.route(QueryRequest(query=UNCLEAR_Q))

    assert len(estimator_calls(llm)) == 1
    answers = [c for c in llm.calls_for(NodeType.MODEL) if c["node_id"] != "estimator"]
    assert [call["tier"] for call in answers] == [ModelTier.LARGE]
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1
    assert response.complexity.risk is RiskLevel.HIGH
    assert response.answer_status is AnswerStatus.ACCEPTED
    # The check's cost is part of the query's total.
    assert response.total_cost_usd == pytest.approx(sum(c["cost_usd"] for c in llm.calls))


# --------------------------------------------------------------------------- #
# 2. Partial abstentions
# --------------------------------------------------------------------------- #

SUPPORTED = "The Pro plan allows 600 requests per minute and 250,000 requests per day."
UNSUPPORTED = "The provided documents do not mention a webhook limit."
PARTIAL_Q = "What is the Pro plan request limit and its webhook limit?"


def test_answer_is_split_into_what_it_answers_and_what_it_says_it_cannot() -> None:
    split = ConfidenceChecker.split_abstention

    plain = split(f"{SUPPORTED} {UNSUPPORTED}")
    assert plain.partial and plain.supported == SUPPORTED and plain.unsupported == [UNSUPPORTED]

    joined = split(
        "The Pro plan allows 600 requests per minute, but the documents do not say "
        "how many webhooks it allows."
    )
    assert joined.partial and joined.supported == "The Pro plan allows 600 requests per minute"
    assert joined.unsupported == ["the documents do not say how many webhooks it allows."]

    listed = split(
        f"- {SUPPORTED}\n- Webhook limit: not mentioned in the provided documents."
    )
    assert listed.partial and listed.supported == SUPPORTED
    assert listed.unsupported == ["Webhook limit: not mentioned in the provided documents."]


def test_an_answer_with_no_real_content_besides_the_abstention_is_not_partial() -> None:
    split = ConfidenceChecker.split_abstention

    bare = split("The provided documents do not mention that.")
    assert not bare.partial and bare.unsupported and bare.supported == ""
    polite = split("The provided documents do not mention that. Please contact support.")
    assert not polite.partial and polite.unsupported
    full = split(SUPPORTED)
    assert not full.partial and full.unsupported == [] and full.supported == SUPPORTED


def partial_answer(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
    return VERDICT if node_type is NodeType.VERIFIER else f"{SUPPORTED} {UNSUPPORTED}\nCONFIDENCE: 90"


def routed(
    query: str, responder: Any, llm: Optional[FakeLLM] = None, **options: Any
) -> Tuple[FinalResponse, FakeLLM]:
    llm = llm or FakeLLM(responder)
    settings = options.pop("settings", None)
    router = NeuroRouter(settings=settings, llm=llm, retriever=knowledge_base())
    return router.route(QueryRequest(query=query, **options)), llm


def test_partial_answer_keeps_its_supported_part_and_names_the_rest() -> None:
    response, llm = routed(PARTIAL_Q, partial_answer)

    # The whole answer is returned, the supported half included.
    assert response.answer == f"{SUPPORTED} {UNSUPPORTED}"
    assert response.unsupported_parts == [UNSUPPORTED]
    assert response.answer_status is AnswerStatus.PARTIAL
    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert any(
        warning.startswith("Part of the question is not answered") and UNSUPPORTED in warning
        for warning in response.warnings
    )
    # Scored on the part that answers: the 0.40 cap of a non-answer is not applied ...
    confidence = response.attempts[-1].confidence
    assert confidence.partial and confidence.overall >= confidence.threshold
    # ... but it is never a plain "accepted" answer.
    assert not confidence.passed
    assert len(confidence.blockers) == 1 and confidence.blockers[0].startswith(PARTIAL_ANSWER)
    # No stronger model is tried for information the documents do not hold.
    assert len(llm.calls_for(NodeType.MODEL)) == 1 and len(response.attempts) == 1


def test_full_abstention_is_still_reported_as_missing_evidence() -> None:
    response, _ = routed("What is the Pro plan webhook limit?", lambda *_: ABSTAIN)

    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING
    assert response.unsupported_parts == ["The provided documents do not mention that."]
    confidence = response.attempts[-1].confidence
    assert not confidence.partial and confidence.overall <= 0.40


def test_complete_answer_has_no_unsupported_parts() -> None:
    def complete(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        return VERDICT if node_type is NodeType.VERIFIER else f"{SUPPORTED}\nCONFIDENCE: 93"

    response, _ = routed("What is the Pro plan request limit?", complete)

    assert response.answer_status is AnswerStatus.ACCEPTED
    assert response.unsupported_parts == []
    assert not response.attempts[-1].confidence.partial


def test_partial_answer_whose_supported_part_is_weak_is_not_called_partial() -> None:
    def unsure(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 20\nREASON: The stated limits contradict the documents."
        return f"The Pro plan allows 5 requests per minute and 10 requests per day. {UNSUPPORTED}\nCONFIDENCE: 15"

    response, _ = routed(PARTIAL_Q, unsure)

    assert response.answer_status is not AnswerStatus.PARTIAL
    assert response.answer_status is not AnswerStatus.ACCEPTED
    assert response.unsupported_parts == [UNSUPPORTED]  # still named


def test_optional_verifier_runs_for_a_partial_answer_but_not_for_a_full_abstention() -> None:
    def partial_complex(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return (
            "Enterprise commits to 99.99% monthly uptime, against 99.9% on the Pro plan, and "
            "Enterprise customers get support at all hours. The provided documents do not "
            "mention a migration procedure.\nCONFIDENCE: 90"
        )

    partial, partial_llm = routed(COMPLEX_KB_Q, partial_complex)
    abstained, abstained_llm = routed(COMPLEX_KB_Q, lambda *_: ABSTAIN)

    assert len(partial_llm.calls_for(NodeType.VERIFIER)) >= 1
    assert partial.unsupported_parts == [
        "The provided documents do not mention a migration procedure."
    ]
    assert partial.answer_status is AnswerStatus.PARTIAL
    assert abstained_llm.calls_for(NodeType.VERIFIER) == []
    assert abstained.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING


HIGH_RISK_PARTIAL_Q = (
    "Is it safe to rely on the Pro plan request limit and webhook limit "
    "for my hospital emergency system?"
)


def test_high_risk_partial_answer_is_verified_and_never_accepted() -> None:
    response, llm = routed(HIGH_RISK_PARTIAL_Q, partial_answer)

    assert response.complexity.risk is RiskLevel.HIGH
    assert len(llm.calls_for(NodeType.VERIFIER)) == 1
    assert response.answer_status is AnswerStatus.PARTIAL
    assert response.unsupported_parts == [UNSUPPORTED]


def test_high_risk_partial_answer_without_a_verdict_is_unverified_not_partial() -> None:
    def no_verdict(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        return None if node_type is NodeType.VERIFIER else partial_answer(tier, prompt, node_type)

    response, _ = routed(HIGH_RISK_PARTIAL_Q, no_verdict)

    assert response.answer_status not in (AnswerStatus.PARTIAL, AnswerStatus.ACCEPTED)
    assert response.unsupported_parts == [UNSUPPORTED]


# --------------------------------------------------------------------------- #
# 3. Cut-off answers
# --------------------------------------------------------------------------- #

FINISHED = (
    "Start with a modular monolith, split out services only where load demands it, and "
    "migrate one bounded context at a time while watching data consistency risks."
)


def cut_off_first(first: Any, later: str = f"{FINISHED}\nCONFIDENCE: 93"):
    """The first answer call returns ``first``; every later one is complete."""
    seen = {"answers": 0}

    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if node_type is NodeType.VERIFIER:
            return VERDICT
        seen["answers"] += 1
        return first if seen["answers"] == 1 else later

    return responder


def answer_node(response: FinalResponse, attempt: int = -1) -> NodeResult:
    return next(
        result
        for result in response.attempts[attempt].execution.node_results
        if result.node_type is NodeType.MODEL
    )


def test_large_tier_cut_off_gets_one_shorter_retry_at_lower_effort() -> None:
    response, llm = routed(COMPLEX_Q, cut_off_first(CutOff("A long answer that stops in the")))

    calls = llm.calls_for(NodeType.MODEL)
    assert [(c["tier"], c["max_output_tokens"], c["reasoning_effort"]) for c in calls] == [
        (ModelTier.LARGE, 1000, "medium"),
        (ModelTier.LARGE, 1000, "low"),  # same model, same allowance, less hidden reasoning
    ]
    retry_prompt = str(calls[1]["prompt"])
    assert "ran out of room and was cut off" in retry_prompt
    assert "Keep the whole answer under about 172 words" in retry_prompt  # (1000 - 640) * 0.6 * 0.8
    assert "ran out of room" not in str(calls[0]["prompt"])

    node = answer_node(response)
    assert node.model_calls == 2 and not node.incomplete
    assert "cut off at the 1000-token output limit" in node.recovery
    assert "That answer is complete." in node.recovery
    # Both calls are billed.
    assert node.cost_usd == pytest.approx(calls[0]["cost_usd"] + calls[1]["cost_usd"])
    assert response.total_cost_usd == pytest.approx(sum(c["cost_usd"] for c in llm.calls))
    assert response.answer == FINISHED
    assert response.answer_status is AnswerStatus.ACCEPTED and len(response.attempts) == 1


def test_second_cut_off_keeps_the_longer_answer_and_stops() -> None:
    longer = "A second answer that is longer than the first one and also stops in the"
    responder = cut_off_first(CutOff("Short and cut"), later=None)  # type: ignore[arg-type]

    def both_cut(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        reply = responder(tier, prompt, node_type)
        return CutOff(longer) if reply is None else reply

    response, llm = routed(COMPLEX_Q, both_cut)

    assert len(llm.calls_for(NodeType.MODEL)) == 2  # bounded: no third call, no new attempt
    assert len(response.attempts) == 1
    node = answer_node(response)
    assert node.incomplete and node.model_calls == 2 and node.output.startswith("A second answer")
    assert "cut off as well; the longer one is kept" in node.recovery
    assert response.answer_status is AnswerStatus.INCOMPLETE


def test_shorter_retry_is_not_sent_when_the_budget_cannot_cover_it() -> None:
    long_cut = CutOff("word " * 900)  # the first call uses most of what it was allowed
    affordable_once = BudgetConstraints(max_cost_usd=0.006)

    response, llm = routed(COMPLEX_Q, cut_off_first(long_cut), budget=affordable_once)

    assert len(llm.calls_for(NodeType.MODEL)) == 1
    node = answer_node(response)
    assert node.model_calls == 1 and node.incomplete
    assert "the cost budget left does not cover a second call" in node.recovery
    assert response.total_cost_usd <= 0.006
    assert response.answer_status is AnswerStatus.INCOMPLETE


def test_shorter_retry_can_be_switched_off() -> None:
    settings = with_settings(generation={"truncation_recovery": False})

    response, llm = routed(
        COMPLEX_Q, cut_off_first(CutOff("A long answer that stops in the")), settings=settings
    )

    assert len(llm.calls_for(NodeType.MODEL)) == 1
    assert answer_node(response).recovery is None
    assert response.answer_status is AnswerStatus.INCOMPLETE


MODERATE_Q = (
    "Compare the Pro and Enterprise plans and explain which is better "
    "for a team of 20 with strict uptime needs"
)


def test_cut_off_answer_that_can_get_more_room_is_given_more_room_instead() -> None:
    response, llm = routed(MODERATE_Q, cut_off_first(CutOff("Enterprise is the better fit because")))

    calls = llm.calls_for(NodeType.MODEL)
    first = answer_node(response, attempt=0)
    assert first.model_calls == 1 and first.recovery is None  # no in-place retry here
    assert len(response.attempts) == 2 and len(calls) == 2
    assert calls[1]["max_output_tokens"] > calls[0]["max_output_tokens"]
    assert "ran out of room" not in str(calls[1]["prompt"])


def test_longer_retry_is_refused_when_the_budget_cannot_pay_for_a_longer_answer() -> None:
    long_cut = CutOff("word " * 1100)
    request_budget = BudgetConstraints(max_cost_usd=0.0016)

    response, llm = routed(MODERATE_Q, cut_off_first(long_cut), budget=request_budget)

    assert len(llm.calls_for(NodeType.MODEL)) == 1 and len(response.attempts) == 1
    assert response.termination_reason is TerminationReason.BUDGET_EXHAUSTED
    assert "cannot pay for an answer longer than" in response.attempts[-1].decision.reason
    assert response.answer_status is AnswerStatus.INCOMPLETE
    assert response.total_cost_usd <= 0.0016


def test_a_reply_recovered_from_hidden_reasoning_is_not_recovered_again() -> None:
    response, llm = routed(
        COMPLEX_Q, cut_off_first(ReasoningOnly(), later=CutOff("An answer that stops in the"))  # type: ignore[arg-type]
    )

    calls = llm.calls_for(NodeType.MODEL)
    assert len(calls) == 2  # the reasoning-only retry, and nothing after it
    node = answer_node(response)
    assert node.model_calls == 2 and node.incomplete
    assert "hidden reasoning" in node.recovery


# --------------------------------------------------------------------------- #
# 4. Reasoning effort is sent only where the model supports it
# --------------------------------------------------------------------------- #

_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def bad_request(message: str) -> groq.BadRequestError:
    return groq.BadRequestError(message, response=httpx.Response(400, request=_REQUEST), body=None)


def test_every_configured_effort_is_one_the_provider_documents_for_that_model() -> None:
    settings = get_settings()
    for tier in (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE):
        model = settings.get_model(tier)
        assert model.supported_reasoning_efforts, tier
        assert model.supports_reasoning_effort(model.reasoning_effort), tier
        if model.recovery_reasoning_effort:
            assert model.supports_reasoning_effort(model.recovery_reasoning_effort), tier
            assert model.recovery_reasoning_effort != "none"
    # GPT-OSS takes low/medium/high only; the large model also takes none/default.
    assert not settings.get_model(ModelTier.MEDIUM).supports_reasoning_effort("none")
    assert settings.get_model(ModelTier.LARGE).supports_reasoning_effort("none")


@pytest.mark.parametrize(
    "changes",
    [
        {"reasoning_effort": "minimal"},  # not a value this model takes
        {"recovery_reasoning_effort": "none"},  # documented, but would hide the reasoning
        {"recovery_reasoning_effort": "low", "supported_reasoning_efforts": ("medium", "high")},
    ],
)
def test_configuration_with_an_unsupported_effort_is_rejected_at_load(changes: dict) -> None:
    fields = get_settings().get_model(ModelTier.LARGE).model_dump()
    fields.update(changes)

    with pytest.raises(ValidationError):
        ModelConfig(**fields)


def test_client_knows_which_efforts_a_model_supports_without_sending_anything() -> None:
    fake = FakeGroq()
    client = LLMClient(client=fake)

    assert client.reasoning_effort_supported(ModelTier.LARGE, "low")
    assert client.reasoning_effort_supported(ModelTier.MEDIUM, "low")
    assert not client.reasoning_effort_supported(ModelTier.MEDIUM, "none")
    assert not client.reasoning_effort_supported(ModelTier.SMALL, "minimal")
    assert fake.calls == []


def test_refused_one_off_effort_is_recorded_and_not_blamed_on_the_normal_settings() -> None:
    fake = FakeGroq(
        bad_request("`reasoning_effort` must be one of [medium, high]"),
        make_response("ok"),
    )
    client = LLMClient(client=fake)

    refused = client.generate(ModelTier.LARGE, "Question?", reasoning_effort="low")

    assert refused.status is NodeStatus.FAILED and refused.error_kind == "bad_request"
    assert len(fake.calls) == 1  # not silently repeated without reasoning settings
    model_id = get_settings().get_model(ModelTier.LARGE).model_id
    assert list(client.rejected_reasoning_efforts) == [(model_id, "low")]
    assert not client.reasoning_effort_supported(ModelTier.LARGE, "low")
    assert client.reasoning_fallbacks == {}  # the model's normal settings are fine

    normal = client.generate(ModelTier.LARGE, "Question?")
    assert normal.status is NodeStatus.SUCCESS
    assert fake.calls[1]["reasoning_effort"] == "medium"  # still sent as configured


def test_recovery_goes_ahead_without_the_lower_effort_once_the_model_refused_it() -> None:
    llm = FakeLLM(
        cut_off_first(CutOff("A long answer that stops in the")), unsupported_efforts=["low"]
    )

    first, _ = routed(COMPLEX_Q, None, llm=llm)

    # The provider refused the lower effort: the cut-off answer is kept, the
    # failure is described, and nothing else is tried for this request.
    node = answer_node(first)
    assert node.model_calls == 2 and node.incomplete
    assert "gave no answer" in node.recovery and "so the cut-off answer is kept" in node.recovery
    assert first.answer_status is AnswerStatus.INCOMPLETE
    assert not llm.reasoning_effort_supported(ModelTier.LARGE, "low")

    # From then on the retry is sent with the model's normal effort.
    llm.responder = cut_off_first(CutOff("A long answer that stops in the"))
    llm.calls.clear()
    second, _ = routed(COMPLEX_Q, None, llm=llm)

    calls = llm.calls_for(NodeType.MODEL)
    assert [c["reasoning_effort"] for c in calls] == ["medium", "medium"]
    assert "reasoning effort" not in answer_node(second).recovery
    assert second.answer_status is AnswerStatus.ACCEPTED


def test_reasoning_only_reply_is_not_retried_with_an_effort_the_model_refused() -> None:
    llm = FakeLLM(cut_off_first(ReasoningOnly()), unsupported_efforts=["low"])
    routed(COMPLEX_Q, None, llm=llm)  # the refusal happens here
    assert not llm.reasoning_effort_supported(ModelTier.LARGE, "low")

    llm.responder = cut_off_first(ReasoningOnly())
    llm.calls.clear()
    routed(COMPLEX_Q, None, llm=llm)

    large = [call for call in llm.calls if call["tier"] is ModelTier.LARGE]
    assert large and all(call["reasoning_effort"] == "medium" for call in large)
    assert len(large) == 1  # no second request with an effort the model refused
