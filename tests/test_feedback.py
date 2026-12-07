"""Feedback-driven optimization: history, bounded adjustments, safety and controls.

Everything here is offline. Model replies are scripted (``FakeLLM``), the
documents are canned (``FakeRetriever``) and time is a clock the test moves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Optional, Union

import pytest
from fastapi.testclient import TestClient

from app.config import FeedbackSettings, ModelTier, Settings, get_settings
from app.core.pipeline import NeuroRouter
from app.main import app, get_router
from app.models.schemas import (
    BudgetConstraints,
    FinalResponse,
    KnowledgeBase,
    NodeStatus,
    NodeType,
    QueryRequest,
    RiskLevel,
)
from app.tracking.feedback import (
    EVENT_MODEL_RESTORED,
    EVENT_MODEL_SET_ASIDE,
    EVENT_PREFERENCE_ENDED,
    EVENT_PREFERENCE_EXPIRED,
    EVENT_PREFERENCE_RETIRED,
    EVENT_PREFERENCE_STARTED,
    EVENT_SAFETY_REJECTED,
    KIND_DEPRIORITIZED,
    KIND_EXPLORATION,
    KIND_LATENCY,
    KIND_START,
    SHARED_SCOPE,
    FeedbackOptimizer,
    Observation,
    StrategyKey,
    route_choice,
    safety_violations,
    wilson_low,
)
from app.tracking.feedback_sim import simulation_settings
from app.tracking.metrics import RequestMetrics
from app.utils.helpers import use_clock
from tests.fakes import Failure, FakeLLM, knowledge_base

SMALL, MEDIUM, LARGE = ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE

SIMPLE_Q = "What is the capital of France?"
LOOKUP_Q = "How many requests per minute does the Pro plan allow?"
MODERATE_Q = (
    "Compare the Starter and Pro plans of Acme Cloud on monthly price and API rate limits, "
    "and explain which one suits a small startup."
)
COMPLEX_Q = (
    "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
    "design a step-by-step migration strategy, and evaluate the main risks."
)
HIGH_RISK_Q = (
    "What is the maximum safe daily dose of ibuprofen for an adult, and when should "
    "someone see a doctor?"
)
GOOD = (
    "The Pro plan allows 600 requests per minute and 250,000 requests per day. This is the "
    "complete and well supported answer to the question that was asked.\nCONFIDENCE: 95"
)
WEAK = "It might be something, but that is hard to say.\nCONFIDENCE: 25"
VERDICT = "SCORE: 93\nREASON: Supported."


class Clock:
    """Time the test controls, in seconds."""

    def __init__(self) -> None:
        self.seconds = 1_000.0

    def __call__(self) -> float:
        return self.seconds

    def advance(self, seconds: float) -> None:
        self.seconds += seconds


class World:
    """A router with scripted models whose behaviour a test can change."""

    #: Seconds a model call takes when the world is timed (see ``timed``).
    CALL_SECONDS = {ModelTier.SMALL: 0.3, ModelTier.MEDIUM: 0.9, ModelTier.LARGE: 2.5}

    def __init__(self, **feedback: object) -> None:
        self.clock = Clock()
        #: When set, latency is measured on the test's clock and every model
        #: call takes a fixed time, so comparisons of observed latency do not
        #: depend on how fast this machine happens to be.
        self.timed = False
        self.settings: Settings = simulation_settings(True, dict(feedback))
        #: Models that answer weakly, and models that fail with an error kind.
        self.weak: set = set()
        self.failing: dict = {}
        self.llm = FakeLLM(self._reply)
        self.optimizer = FeedbackOptimizer(self.settings, now=self.clock)
        self.router = NeuroRouter(
            self.settings, llm=self.llm, retriever=knowledge_base(), feedback=self.optimizer
        )

    def _reply(self, tier: ModelTier, prompt: str, node_type: NodeType) -> Union[str, Failure]:
        if self.timed:
            self.clock.advance(self.CALL_SECONDS[tier])
        if tier in self.failing:
            return Failure(self.failing[tier], "Simulated provider failure")
        if node_type is NodeType.VERIFIER:
            return VERDICT
        return WEAK if tier in self.weak else GOOD

    def ask(self, query: str, gap_s: float = 5.0, **options: object) -> FinalResponse:
        self.clock.advance(gap_s)
        request = QueryRequest(query=query, **options)
        if not self.timed:
            return self.router.route(request)
        with use_clock(self.clock):
            return self.router.route(request)

    def calls_to(self, tier: ModelTier) -> int:
        return sum(1 for call in self.llm.calls if call["tier"] is tier)

    def seed(
        self,
        tier: ModelTier,
        count: int,
        category: str = "documents",
        complexity: str = "moderate",
        risk: str = "low",
        scope: str = SHARED_SCOPE,
        accepted: Optional[int] = None,
        escalated: int = 0,
        cost: float = 0.0004,
        latency: float = 900.0,
        record_first: bool = True,
        forced: bool = False,
    ) -> None:
        """Put ``count`` observations of a starting model straight into the history.

        The first ``escalated`` observations were escalated, and the first
        ``accepted`` ended accepted, so a first attempt was accepted when it
        ended accepted without an escalation. ``record_first=False`` leaves the
        first attempt unrecorded, as in history saved by an older version.
        """
        accepted = count if accepted is None else accepted
        key = StrategyKey(category, complexity, risk, tier.value, f"seeded-{tier.value}")
        for index in range(count):
            first_ok = index < accepted and index >= escalated
            self.optimizer._group(scope, key).append(
                Observation(
                    at=self.clock(),
                    cost_usd=cost,
                    latency_ms=latency,
                    tokens=500,
                    reliability=0.9 if index < accepted else 0.4,
                    accepted=index < accepted,
                    answered=True,
                    escalations=1 if index < escalated else 0,
                    first_accepted=first_ok if record_first else None,
                    first_reliability=(0.9 if first_ok else 0.4) if record_first else None,
                    forced=forced,
                )
            )

    def advice_for(self, query: str, **options: object):
        """The advice for a query, without routing it."""
        request = QueryRequest(query=query, **options)
        estimate = self.router.estimator.estimate(request)
        original = self.router.generator.generate(request, estimate)
        return request, estimate, original, self.optimizer.advise(request, estimate, original)


def start_tier(response: FinalResponse) -> ModelTier:
    graph = response.attempts[0].graph
    return graph.get_node(graph.output_node_id).tier


def feedback_step(response: FinalResponse) -> Optional[str]:
    steps = [step.detail for step in response.path if step.component == "feedback optimizer"]
    return steps[0] if steps else None


# --------------------------------------------------------------------------- #
# Switch: off by default, per-request override
# --------------------------------------------------------------------------- #


def test_feedback_is_off_by_default_and_then_touches_nothing() -> None:
    assert Settings().feedback.enabled is False
    settings = simulation_settings(False)
    optimizer = FeedbackOptimizer(settings)
    router = NeuroRouter(settings, llm=FakeLLM(lambda *_: GOOD), retriever=knowledge_base(), feedback=optimizer)

    responses = [router.route(QueryRequest(query=SIMPLE_Q)) for _ in range(12)]

    assert all(response.feedback is None for response in responses)
    assert all(feedback_step(response) is None for response in responses)
    state = optimizer.snapshot()
    assert state.observations == 0 and state.decisions == 0 and not state.strategies
    assert all(tier.calls == 0 for tier in state.tiers)
    assert "feedback" not in responses[0].attempts[0].graph.rationale.lower()


def test_a_request_can_switch_feedback_on_or_off_for_itself() -> None:
    off = World()
    off.settings.feedback.enabled = False
    assert off.ask(SIMPLE_Q).feedback is None
    assert off.ask(SIMPLE_Q, feedback_optimization=True).feedback is not None

    on = World()
    assert on.ask(SIMPLE_Q).feedback is not None
    assert on.ask(SIMPLE_Q, feedback_optimization=False).feedback is None
    assert on.optimizer.snapshot().observations == 1  # only the query that had it on


def test_the_environment_can_switch_it_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FEEDBACK_OPTIMIZATION", "1")
    monkeypatch.setenv("FEEDBACK_EXPLORE_EVERY", "20")
    monkeypatch.setenv("FEEDBACK_STATE_FILE", str(tmp_path / "history.json"))
    get_settings.cache_clear()
    try:
        feedback = get_settings().feedback
        assert feedback.enabled and feedback.explore_every == 20
        assert feedback.state_file == tmp_path / "history.json"
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
    assert get_settings().feedback.enabled is False


# --------------------------------------------------------------------------- #
# Cold start and insufficient evidence
# --------------------------------------------------------------------------- #


def test_a_cold_start_keeps_the_rule_based_route_and_says_why() -> None:
    world = World()

    response = world.ask(LOOKUP_Q)

    decision = response.feedback
    assert decision is not None and decision.influenced is False and decision.source == "rules"
    assert decision.kinds == [] and decision.original == decision.adjusted
    assert decision.original.route_name == "rag_small"
    assert "Only 0 of the 8 recent observations" in decision.reason
    assert (decision.category, decision.complexity, decision.risk) == ("documents", "simple", "low")
    assert feedback_step(response).startswith("Rule-based decision.")
    assert "feedback-driven" not in response.attempts[0].graph.rationale


def test_too_few_observations_change_nothing_and_enough_escalations_do() -> None:
    world = World()
    world.weak = {SMALL}  # every first attempt is rejected and escalated

    first = [world.ask(LOOKUP_Q) for _ in range(8)]
    assert all(start_tier(response) is SMALL for response in first)
    assert all(response.escalation_count == 1 for response in first)
    assert all(not response.feedback.influenced for response in first)
    assert "Only 7 of the 8" in first[-1].feedback.reason

    ninth = world.ask(LOOKUP_Q)

    decision = ninth.feedback
    assert decision.influenced and decision.source == "feedback" and decision.kinds == [KIND_START]
    assert decision.original.tier is SMALL and decision.adjusted.tier is MEDIUM
    assert decision.original.route_name == "rag_small" and decision.adjusted.route_name == "rag_medium"
    assert "8 of the last 8" in decision.reason and "escalated" in decision.reason
    assert start_tier(ninth) is MEDIUM and ninth.escalation_count == 0
    record = next(item for item in decision.evidence if item.subject.endswith("with the small model"))
    assert record.samples == 8 and record.escalation_rate == 1.0
    assert record.verified_total == 0  # nobody checked these answers
    assert "feedback-driven: start with the medium model" in ninth.attempts[0].graph.rationale
    assert feedback_step(ninth).startswith("Feedback-driven decision.")
    # Grounding is untouched: the adjusted route still reads the documents.
    assert decision.adjusted.retrieval and NodeType.RETRIEVAL in ninth.components_used
    # Starting higher is not a weaker start, so no warning is added.
    assert not any("Historical feedback" in warning for warning in ninth.warnings)


def test_other_kinds_of_query_are_not_affected_by_one_kind_of_history() -> None:
    world = World()
    world.weak = {SMALL}
    for _ in range(9):
        world.ask(LOOKUP_Q)

    other = world.ask("What is 17 * 23?")

    assert other.feedback.influenced is False and other.feedback.category == "calculation"


# --------------------------------------------------------------------------- #
# Noise and thresholds
# --------------------------------------------------------------------------- #


def test_the_cautious_estimate_ignores_a_few_unlucky_answers() -> None:
    assert wilson_low(0, 0) == 0.0
    assert wilson_low(8, 8) < 1.0 and wilson_low(8, 8) > 0.8
    assert wilson_low(3, 8) < 0.4 <= wilson_low(5, 8)
    assert wilson_low(6, 12) < 0.4 <= wilson_low(7, 12)


@pytest.mark.parametrize(("escalated", "moves"), [(2, False), (4, False), (5, True), (8, True)])
def test_escalations_must_clearly_outnumber_chance(escalated: int, moves: bool) -> None:
    world = World()
    world.seed(SMALL, 8, complexity="simple", escalated=escalated)

    *_, advice = world.advice_for(LOOKUP_Q)

    assert (advice.hints.start_tier is MEDIUM) is moves
    if not moves:
        assert "no clearly more efficient starting model" in advice.kept_reason


def test_a_cheaper_model_is_preferred_only_with_a_reliable_record() -> None:
    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    world.seed(SMALL, 8, cost=0.0001, latency=300)

    *_, advice = world.advice_for(MODERATE_Q)

    assert advice.hints.start_tier is SMALL and advice.start_kind == KIND_START
    assert "75% less" in advice.reasons[0] and "67% less" in advice.reasons[0]
    assert "100% of answers accepted by the confidence check" in advice.reasons[0]

    shaky = World()
    shaky.seed(MEDIUM, 8, cost=0.0004, latency=900)
    shaky.seed(SMALL, 8, accepted=6, cost=0.0001, latency=300)
    *_, advice = shaky.advice_for(MODERATE_Q)
    assert advice.hints.start_tier is None
    assert "too few of its first attempts were accepted" in advice.kept_reason


def test_a_small_advantage_is_not_enough_to_leave_the_rule_based_route() -> None:
    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    world.seed(SMALL, 8, cost=0.00036, latency=830)  # about 9% better

    *_, advice = world.advice_for(MODERATE_Q)

    assert advice.hints.start_tier is None
    assert "not clearly more efficient" in advice.kept_reason


def test_one_slow_outlier_does_not_decide_the_comparison() -> None:
    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    world.seed(SMALL, 7, cost=0.00039, latency=880)
    world.seed(SMALL, 1, cost=0.00039, latency=60_000)  # one stuck call

    *_, advice = world.advice_for(MODERATE_Q)

    assert advice.hints.start_tier is None  # neither chased nor punished for one outlier


# --------------------------------------------------------------------------- #
# Heuristic reliability against verified correctness
# --------------------------------------------------------------------------- #


def test_verified_answers_are_counted_apart_from_the_heuristic_score() -> None:
    world = World()
    responses = [world.ask(MODERATE_Q) for _ in range(4)]

    assert world.optimizer.record_verdict(responses[0].request_id, True)
    assert world.optimizer.record_verdict(responses[1].request_id, False)
    assert world.optimizer.record_verdict("req_unknown", True) is False

    row = world.optimizer.snapshot().strategies[0]
    assert row.samples == 4 and row.accept_rate == 1.0 and row.avg_reliability > 0.75
    assert (row.verified_total, row.verified_correct) == (2, 1)


def test_verified_wrong_answers_veto_a_cheaper_model_that_looks_fine() -> None:
    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    world.seed(SMALL, 8, cost=0.0001, latency=300)  # all accepted by the heuristic
    group = world.optimizer._group(
        SHARED_SCOPE, StrategyKey("documents", "moderate", "low", "small", "seeded-small")
    )
    for observation, verdict in zip(group, [False, False, True]):
        observation.verified = verdict

    *_, advice = world.advice_for(MODERATE_Q)

    assert advice.hints.start_tier is None
    assert "only 1 of 3 answers that were checked by a person were correct" in advice.kept_reason


# --------------------------------------------------------------------------- #
# Model health: repeated failures, pause, recovery
# --------------------------------------------------------------------------- #


def test_a_model_that_keeps_failing_is_set_aside_and_tried_again_later() -> None:
    world = World()
    world.failing = {LARGE: "rate_limit"}

    during = [world.ask(COMPLEX_Q) for _ in range(3)]
    assert all(start_tier(response) is LARGE and response.fallback_used for response in during)
    assert world.calls_to(LARGE) == 3

    skipped = world.ask(COMPLEX_Q)

    decision = skipped.feedback
    assert decision.influenced and decision.kinds == [KIND_DEPRIORITIZED]
    assert decision.original.tier is LARGE and decision.adjusted.tier is MEDIUM
    assert "failed 3 times in a row (rate limit)" in decision.reason and "set aside for 60 s" in decision.reason
    assert world.calls_to(LARGE) == 3  # no doomed call was made
    assert skipped.fallback_count == 0 and skipped.answer
    assert decision.adjusted.verifier  # a complex query keeps its verifier
    assert "feedback-driven: the large model failed" in skipped.attempts[0].graph.rationale
    assert skipped.warnings[0].startswith("Historical feedback started this query with the medium model")
    state = world.optimizer.snapshot()
    large = next(tier for tier in state.tiers if tier.tier is LARGE)
    assert large.deprioritized and large.failures == 3 and 0 < large.seconds_left <= 60

    # After the pause the model is tried again. It still fails: the pause doubles.
    world.clock.advance(61)
    retry = world.ask(COMPLEX_Q, gap_s=0)
    assert start_tier(retry) is LARGE and world.calls_to(LARGE) == 4
    again = world.ask(COMPLEX_Q)
    assert start_tier(again) is MEDIUM and "set aside for 120 s" in again.feedback.reason

    # It recovers: one success after the pause clears it.
    world.failing = {}
    world.clock.advance(121)
    recovered = world.ask(COMPLEX_Q, gap_s=0)
    assert start_tier(recovered) is LARGE and not recovered.fallback_used
    assert not next(t for t in world.optimizer.snapshot().tiers if t.tier is LARGE).deprioritized
    assert KIND_DEPRIORITIZED not in world.ask(COMPLEX_Q).feedback.kinds


def test_failures_that_are_about_the_request_do_not_set_a_model_aside() -> None:
    world = World()
    world.failing = {LARGE: "empty_response"}

    for _ in range(5):
        world.ask(COMPLEX_Q)

    assert not any(tier.deprioritized for tier in world.optimizer.snapshot().tiers)


def test_old_failures_do_not_add_up() -> None:
    world = World()
    world.failing = {LARGE: "timeout"}
    for _ in range(2):
        world.ask(COMPLEX_Q)
    world.clock.advance(world.settings.feedback.failure_window_s + 1)
    world.ask(COMPLEX_Q)

    assert not any(tier.deprioritized for tier in world.optimizer.snapshot().tiers)


def test_when_every_model_is_failing_nothing_is_preferred() -> None:
    world = World()
    world.failing = {SMALL: "server_error", MEDIUM: "server_error", LARGE: "server_error"}
    for _ in range(4):
        world.ask(COMPLEX_Q)
    assert all(tier.deprioritized for tier in world.optimizer.snapshot().tiers)

    *_, advice = world.advice_for(COMPLEX_Q)

    assert advice.hints.empty and "Every model has been failing" in advice.reasons[0]


# --------------------------------------------------------------------------- #
# Safety: high risk, verification, grounding, budgets, forced model
# --------------------------------------------------------------------------- #


def test_a_high_risk_query_is_never_moved_to_a_weaker_model() -> None:
    world = World()
    world.failing = {LARGE: "rate_limit"}
    for _ in range(3):
        world.ask(COMPLEX_Q)
    assert next(t for t in world.optimizer.snapshot().tiers if t.tier is LARGE).deprioritized
    calls = world.calls_to(LARGE)

    response = world.ask(HIGH_RISK_Q)

    assert response.complexity.risk is RiskLevel.HIGH
    decision = response.feedback
    assert decision.influenced is False and decision.original == decision.adjusted
    assert decision.original.tier is LARGE and decision.original.verifier_required
    assert "never moved to a weaker model" in decision.reason
    assert start_tier(response) is LARGE and world.calls_to(LARGE) == calls + 1
    # The existing fallback handles the failure, and says so.
    assert response.fallback_used and response.warnings[0].startswith("Fallback answer")


def test_history_never_changes_a_high_risk_route_however_good_the_evidence() -> None:
    world = World()
    for tier, cost in ((LARGE, 0.004), (MEDIUM, 0.0004), (SMALL, 0.0001)):
        world.seed(tier, 12, category="general", complexity="simple", risk="high", cost=cost)
    # Measured speed that would otherwise shorten the plan.
    for _ in range(6):
        world.optimizer._health[LARGE].record(
            __import__("app.tracking.feedback", fromlist=["_Call"])._Call(world.clock(), True, ratio=4.0),
            world.settings.feedback,
        )

    request, estimate, original, advice = world.advice_for(HIGH_RISK_Q)

    assert estimate.risk is RiskLevel.HIGH
    assert advice.hints.empty and "High-risk query" in advice.kept_reason
    response = world.ask(HIGH_RISK_Q)
    assert response.feedback.influenced is False
    assert response.feedback.adjusted.verifier_required and start_tier(response) is LARGE
    assert response.confidence.threshold == world.settings.confidence.accept_high_risk
    assert response.confidence.verification_required


def test_the_safety_gate_rejects_what_must_never_change() -> None:
    world = World()
    generator = world.router.generator
    request = QueryRequest(query=HIGH_RISK_Q)
    estimate = world.router.estimator.estimate(request)
    original = generator.generate(request, estimate)
    weaker = generator.fixed_route(request, MEDIUM, use_retrieval=False, use_verifier=False)

    problems = safety_violations(original, weaker, estimate.risk)
    assert "the mandatory verifier would be lost" in problems
    assert "a high-risk query would get a weaker model" in problems
    assert "a high-risk answer would get a weaker verifier" in problems
    assert safety_violations(original, original, estimate.risk) == []

    lookup = QueryRequest(query=LOOKUP_Q)
    lookup_estimate = world.router.estimator.estimate(lookup)
    grounded = generator.generate(lookup, lookup_estimate)
    ungrounded = generator.fixed_route(lookup, SMALL)
    assert "document retrieval would be dropped" in safety_violations(
        grounded, ungrounded, lookup_estimate.risk
    )
    two_steps = generator.fixed_route(lookup, LARGE, use_retrieval=True)
    assert "the model would move by more than one step" in safety_violations(
        grounded, two_steps, lookup_estimate.risk
    )
    assert safety_violations(grounded, two_steps, lookup_estimate.risk, models_set_aside=True) == []
    tight = BudgetConstraints(max_cost_usd=grounded.estimated_max_cost_usd * 1.01)
    assert "the worst-case cost would exceed the cost budget" in safety_violations(
        grounded, two_steps, lookup_estimate.risk, tight, models_set_aside=True
    )


def test_a_rejected_suggestion_runs_the_rule_based_route_and_says_so() -> None:
    world = World()
    request = QueryRequest(query=HIGH_RISK_Q)
    estimate = world.router.estimator.estimate(request)
    original = world.router.generator.generate(request, estimate)
    advice = world.optimizer.advise(request, estimate, original)
    advice.hints.start_tier = SMALL  # something the optimizer itself would never suggest
    weaker = world.router.generator.fixed_route(request, SMALL)

    graph, decision = world.optimizer.decide(advice, original, weaker)

    assert graph is original and advice.hints.empty
    assert decision.influenced is False and decision.source == "rules"
    assert decision.adjusted == decision.original
    assert "was not applied because" in decision.reason and "rule-based route is kept" in decision.reason


def test_a_model_fixed_by_the_request_is_left_alone_and_not_recorded() -> None:
    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    world.seed(SMALL, 8, cost=0.0001, latency=300)
    before = world.optimizer.snapshot().observations

    response = world.ask(MODERATE_Q, force_tier=LARGE)

    assert start_tier(response) is LARGE
    assert response.feedback.influenced is False
    assert "fixed by the request" in response.feedback.reason
    assert world.optimizer.snapshot().observations == before  # a forced route is not evidence


def test_the_budget_rules_still_apply_to_an_adjusted_route() -> None:
    world = World()
    world.seed(SMALL, 8, complexity="simple", escalated=8)  # history says: start higher
    request = QueryRequest(query=LOOKUP_Q)
    estimate = world.router.estimator.estimate(request)
    generator = world.router.generator
    small = generator.generate(request, estimate)
    # Room for the small route, not for the medium one.
    budget = BudgetConstraints(max_cost_usd=small.estimated_max_cost_usd * 1.05)
    original = generator.generate(request, estimate, budget=budget)
    advice = world.optimizer.advise(request, estimate, original)
    assert advice.hints.start_tier is MEDIUM

    adjusted = generator.generate(request, estimate, budget=budget, feedback=advice.hints)
    graph, decision = world.optimizer.decide(advice, original, adjusted, budget)

    assert graph.estimated_max_cost_usd <= budget.max_cost_usd
    assert route_choice(graph).tier is SMALL and decision.influenced is False


def test_retrieval_and_the_confidence_bar_are_the_same_with_and_without_history() -> None:
    plain, learned = World(), World()
    learned.weak = plain.weak = {SMALL}
    for _ in range(9):
        learned.ask(LOOKUP_Q)

    static, adjusted = plain.ask(LOOKUP_Q), learned.ask(LOOKUP_Q)

    assert adjusted.feedback.influenced and not static.feedback.influenced
    assert adjusted.confidence.threshold == static.confidence.threshold
    documents = lambda r: [d.doc_id for a in r.attempts for n in a.execution.node_results for d in n.documents]  # noqa: E731
    assert set(documents(adjusted)) == set(documents(static)) and documents(adjusted)


# --------------------------------------------------------------------------- #
# Measured speed
# --------------------------------------------------------------------------- #


def _slow_calls(world: World, tier: ModelTier, ratio: float, count: int) -> None:
    from app.tracking.feedback import _Call

    for _ in range(count):
        world.optimizer._health[tier].record(_Call(world.clock(), True, ratio=ratio), world.settings.feedback)


def test_measured_speed_corrects_the_latency_estimate_within_limits() -> None:
    world = World()
    health = world.optimizer._health[MEDIUM]
    config = world.settings.feedback

    _slow_calls(world, MEDIUM, 3.0, 4)
    assert health.latency_scale(world.clock(), config) is None  # too few calls
    _slow_calls(world, MEDIUM, 3.0, 1)
    assert health.latency_scale(world.clock(), config) == 3.0

    _slow_calls(world, MEDIUM, 50.0, 20)
    assert health.latency_scale(world.clock(), config) == config.latency_scale_max  # capped

    _slow_calls(world, MEDIUM, 1.1, 20)
    assert health.latency_scale(world.clock(), config) is None  # close enough to the estimate

    _slow_calls(world, MEDIUM, 3.0, 20)
    world.clock.advance(config.latency_max_age_s + 1)
    assert health.latency_scale(world.clock(), config) is None  # old measurements expire


def test_a_slow_model_changes_the_route_only_through_the_latency_budget() -> None:
    world = World()
    _slow_calls(world, MEDIUM, 4.0, 6)

    relaxed = world.ask(MODERATE_Q)
    assert relaxed.feedback.influenced is False and start_tier(relaxed) is MEDIUM
    assert "Latency estimates were corrected" in relaxed.feedback.reason
    assert relaxed.feedback.adjusted.estimated_latency_ms > relaxed.feedback.original.estimated_latency_ms

    _slow_calls(world, MEDIUM, 4.0, 6)
    tight = world.ask(MODERATE_Q, budget=BudgetConstraints(max_latency_ms=2500))
    assert tight.feedback.influenced and tight.feedback.kinds == [KIND_LATENCY]
    assert tight.feedback.original.tier is MEDIUM and tight.feedback.adjusted.tier is SMALL
    assert "no longer fits the latency budget" in tight.feedback.reason
    assert "for the latency budget" in tight.attempts[0].graph.rationale


# --------------------------------------------------------------------------- #
# Recovery of a starting-model preference
# --------------------------------------------------------------------------- #


def test_a_preference_is_rechecked_and_ends_when_the_rule_based_model_recovers() -> None:
    world = World()
    world.timed = True  # observed latency is compared here, so it must not be wall-clock time
    world.weak = {SMALL}
    for _ in range(8):
        world.ask(LOOKUP_Q)
    preferred = [world.ask(LOOKUP_Q) for _ in range(4)]
    assert all(start_tier(response) is MEDIUM for response in preferred)

    # Every 5th query of the kind takes the rule-based route (the small model still fails).
    recheck = world.ask(LOOKUP_Q)
    assert start_tier(recheck) is SMALL and recheck.feedback.influenced is False
    assert "every 5th such query takes the rule-based route" in recheck.feedback.reason
    assert start_tier(world.ask(LOOKUP_Q)) is MEDIUM

    # The small model recovers. The preference ends once three re-checks exist since it
    # began (the failed one above and two good ones) and they no longer support it.
    world.weak = set()
    starts: List[ModelTier] = []
    reasons: List[str] = []
    for _ in range(30):
        response = world.ask(LOOKUP_Q)
        starts.append(start_tier(response))
        reasons.append(response.feedback.reason)
        if "the earlier preference has ended" in response.feedback.reason:
            break
    assert "the earlier preference has ended" in reasons[-1]
    assert "Recent re-checks show the small model handles" in reasons[-1]
    assert starts.count(SMALL) == 2 + 1  # two good re-checks, then the query that ended it
    assert starts.count(MEDIUM) == len(starts) - 3  # every other query kept the preference
    assert len(starts) <= 12  # back on the rule-based route within a dozen queries
    after = [world.ask(LOOKUP_Q) for _ in range(6)]
    assert all(start_tier(response) is SMALL and not response.feedback.influenced for response in after)


def test_old_observations_stop_counting() -> None:
    world = World()
    world.seed(SMALL, 8, complexity="simple", escalated=8)
    *_, advice = world.advice_for(LOOKUP_Q)
    assert advice.hints.start_tier is MEDIUM

    world.clock.advance(world.settings.feedback.max_age_s + 1)
    *_, advice = world.advice_for(LOOKUP_Q)

    assert advice.hints.start_tier is None and "Only 0 of the 8" in advice.kept_reason
    assert world.optimizer.snapshot().observations == 0


# --------------------------------------------------------------------------- #
# Exploration is opt-in
# --------------------------------------------------------------------------- #


def test_exploration_is_off_by_default_and_bounded_when_on() -> None:
    default = World()
    default.seed(MEDIUM, 8)
    hints = [default.advice_for(MODERATE_Q)[-1].hints for _ in range(12)]
    assert all(hint.start_tier is None for hint in hints)

    exploring = World(explore_every=4)
    exploring.seed(MEDIUM, 8)
    advice = [exploring.advice_for(MODERATE_Q)[-1] for _ in range(8)]
    tried = [item.hints.start_tier for item in advice]
    assert tried == [None, None, None, SMALL, None, None, None, SMALL]
    assert advice[3].start_kind == KIND_EXPLORATION and "Exploration (every 4th" in advice[3].reasons[0]

    # Never on a query that is not low risk.
    risky = World(explore_every=1)
    risky.seed(LARGE, 8, category="general", complexity="simple", risk="high")
    assert risky.advice_for(HIGH_RISK_Q)[-1].hints.empty


# --------------------------------------------------------------------------- #
# Session isolation and what is stored
# --------------------------------------------------------------------------- #

SESSION_A = "session-a-0123456789abcdef"
SESSION_B = "session-b-0123456789abcdef"


def test_history_of_uploaded_documents_stays_inside_its_session() -> None:
    world = World()
    own_a = QueryRequest(query=LOOKUP_Q, knowledge_base=KnowledgeBase.CUSTOM, session_id=SESSION_A)
    own_b = QueryRequest(query=LOOKUP_Q, knowledge_base=KnowledgeBase.CUSTOM, session_id=SESSION_B)
    shared = QueryRequest(query=LOOKUP_Q, session_id=SESSION_A)
    scope_a, scope_b = world.optimizer.scope_of(own_a), world.optimizer.scope_of(own_b)
    assert scope_a != scope_b and SHARED_SCOPE not in (scope_a, scope_b)
    assert world.optimizer.scope_of(shared) == SHARED_SCOPE
    assert SESSION_A not in scope_a  # the session ID itself is not kept

    # Session A's history says "start higher"...
    world.seed(SMALL, 8, complexity="simple", escalated=8, scope=scope_a)

    def advice(request: QueryRequest):
        estimate = world.router.estimator.estimate(QueryRequest(query=LOOKUP_Q))
        original = world.router.generator.generate(request, estimate)
        return world.optimizer.advise(request, estimate, original)

    assert advice(own_a).hints.start_tier is MEDIUM
    # ...which changes nothing for session B or for the shared knowledge base.
    assert advice(own_b).hints.start_tier is None and "Only 0 of the 8" in advice(own_b).kept_reason
    assert advice(shared).hints.start_tier is None

    assert [row.scope for row in world.optimizer.snapshot(SESSION_A).strategies] == ["session"]
    assert world.optimizer.snapshot(SESSION_B).strategies == []
    assert world.optimizer.snapshot().strategies == []

    world.seed(SMALL, 8, complexity="simple", escalated=8, scope=scope_b)
    world.optimizer.reset_session(SESSION_A)
    assert world.optimizer.snapshot(SESSION_A).strategies == []
    assert len(world.optimizer.snapshot(SESSION_B).strategies) == 1


def test_model_health_is_shared_because_it_is_about_the_provider() -> None:
    world = World()
    world.failing = {LARGE: "rate_limit"}
    for _ in range(3):
        world.ask(COMPLEX_Q, session_id=SESSION_A)

    response = world.ask(COMPLEX_Q, session_id=SESSION_B)

    assert response.feedback.kinds == [KIND_DEPRIORITIZED]


def test_only_a_limited_number_of_sessions_is_remembered() -> None:
    world = World(max_sessions=3)
    for number in range(6):
        world.seed(SMALL, 1, scope=f"session:{number}")
    world.seed(SMALL, 1)

    scopes = list(world.optimizer._strategies)

    assert SHARED_SCOPE in scopes
    assert [scope for scope in scopes if scope != SHARED_SCOPE] == ["session:3", "session:4", "session:5"]


def test_no_query_answer_or_document_text_is_stored(tmp_path: Path) -> None:
    state_file = tmp_path / "history.json"
    world = World(state_file=state_file)
    # The identifier is non-numeric on purpose: a bare number can occur by chance inside a
    # stored latency or cost value (e.g. 1.4471... ms) and fail the check below.
    secret_query = "How many requests per minute does the Pro plan allow for patient AX-4471 Jane Roe?"
    responses = [
        world.ask(secret_query, session_id=SESSION_A),
        world.ask(secret_query, knowledge_base=KnowledgeBase.CUSTOM, session_id=SESSION_A),
        world.ask(COMPLEX_Q),
    ]
    assert all(response.feedback is not None for response in responses)
    world.optimizer.save()

    optimizer = world.optimizer
    kept = "\n".join(
        [
            state_file.read_text(encoding="utf-8"),
            json.dumps(optimizer.snapshot(SESSION_A).model_dump(mode="json")),
            repr(dict(optimizer._strategies)),
            repr(optimizer._health),
            repr(optimizer._preferences),
            repr(list(optimizer._recent.values())),
        ]
    )
    for forbidden in ("Jane Roe", "AX-4471", "patient", "600 requests", "250,000", "monolith", SESSION_A):
        assert forbidden not in kept
    # What is kept: labels and numbers.
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert set(saved["strategies"][0]) == {
        "category", "complexity", "risk", "tier", "strategy", "observations",
    }
    assert all(not isinstance(value, str) for value in saved["strategies"][0]["observations"][0].values())


# --------------------------------------------------------------------------- #
# Controls: reset, state file, API, metrics
# --------------------------------------------------------------------------- #


def test_reset_forgets_everything(tmp_path: Path) -> None:
    state_file = tmp_path / "history.json"
    world = World(state_file=state_file)
    world.failing = {LARGE: "rate_limit"}
    for _ in range(4):
        world.ask(COMPLEX_Q)
    world.optimizer.save()
    assert state_file.exists() and world.optimizer.snapshot().observations > 0

    world.optimizer.reset()

    state = world.optimizer.snapshot()
    assert state.observations == 0 and state.decisions == 0 and state.adjustments == 0
    assert not any(tier.deprioritized or tier.calls for tier in state.tiers)
    assert not state_file.exists()
    world.failing = {}
    assert world.ask(COMPLEX_Q).feedback.influenced is False  # the large model is used again


def test_the_shared_history_survives_a_restart_when_a_state_file_is_set(tmp_path: Path) -> None:
    state_file = tmp_path / "nested" / "history.json"
    world = World(state_file=state_file)
    world.weak = {SMALL}
    for _ in range(8):
        world.ask(LOOKUP_Q)
    world.seed(SMALL, 5, scope="session:abc")
    world.optimizer.save()

    restarted = FeedbackOptimizer(world.settings, now=world.clock)

    rows = restarted.snapshot().strategies
    assert len(rows) == 1 and rows[0].samples == 8 and rows[0].escalation_rate == 1.0
    assert list(restarted._strategies) == [SHARED_SCOPE]  # session history is not saved

    state_file.write_text("not json", encoding="utf-8")
    assert FeedbackOptimizer(world.settings, now=world.clock).snapshot().observations == 0


@pytest.fixture()
def client() -> Iterator[TestClient]:
    world = World()
    app.dependency_overrides[get_router] = lambda: world.router
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_the_api_shows_records_verdicts_and_resets_the_history(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.get("/feedback").json()["observations"] == 0

    reply = client.post("/route", json={"query": LOOKUP_Q, "feedback_optimization": True}).json()

    assert reply["feedback"]["source"] == "rules" and reply["feedback"]["influenced"] is False
    state = client.get("/feedback").json()
    assert state["observations"] == 1 and state["enabled_by_default"] is True
    assert state["strategies"][0]["category"] == "documents"
    assert state["strategies"][0]["verified_total"] == 0

    marked = client.post("/feedback/verdict", json={"request_id": reply["request_id"], "correct": True})
    assert marked.status_code == 200
    assert client.get("/feedback").json()["strategies"][0]["verified_correct"] == 1
    assert client.post("/feedback/verdict", json={"request_id": "nope", "correct": True}).status_code == 404

    monkeypatch.delenv("ADMIN_CONTROLS", raising=False)
    get_settings.cache_clear()
    assert client.delete("/feedback").status_code == 403  # administrator control
    assert client.get("/feedback").json()["observations"] == 1
    monkeypatch.setenv("ADMIN_CONTROLS", "1")
    get_settings.cache_clear()
    assert client.delete("/feedback").json() == {"status": "reset"}
    get_settings.cache_clear()
    assert client.get("/feedback").json()["observations"] == 0


def test_the_metrics_record_carries_what_the_history_is_built_from() -> None:
    world = World()
    world.failing = {LARGE: "rate_limit"}

    record = RequestMetrics.from_response(world.ask(COMPLEX_Q))

    assert record.category == "general" and record.start_tier is LARGE
    assert record.fallbacks == 1 and record.failed_calls == 1 and record.feedback_influenced is False
    for _ in range(2):
        world.ask(COMPLEX_Q)
    assert RequestMetrics.from_response(world.ask(COMPLEX_Q)).feedback_influenced is True


def test_the_feedback_layer_adds_little_time_and_no_model_call() -> None:
    plain, learning = World(), World()
    plain.settings.feedback.enabled = False
    for _ in range(40):
        plain.ask(LOOKUP_Q)
        response = learning.ask(LOOKUP_Q)

    assert len(plain.llm.calls) == len(learning.llm.calls)  # not one extra model call
    assert 0 < response.feedback.overhead_ms < 50  # generous: it is usually well under 1 ms
    assert all(
        result.status is not NodeStatus.FAILED
        for record in response.attempts
        for result in record.execution.node_results
    )


def test_feedback_settings_are_validated() -> None:
    with pytest.raises(ValueError):
        FeedbackSettings(min_samples=0)
    with pytest.raises(ValueError):
        FeedbackSettings(min_improvement=1.5)
    with pytest.raises(ValueError):
        FeedbackSettings(recheck_window=0)
    with pytest.raises(ValueError):
        FeedbackSettings(event_log_size=0)


# --------------------------------------------------------------------------- #
# Forced fallbacks never steer normal starting-model comparisons
# --------------------------------------------------------------------------- #


def test_forced_observations_are_kept_for_diagnostics_but_never_compared() -> None:
    control = World()
    control.seed(MEDIUM, 8, cost=0.0004, latency=900)
    control.seed(SMALL, 8, cost=0.0001, latency=300)
    *_, advice = control.advice_for(MODERATE_Q)
    assert advice.hints.start_tier is SMALL  # the same numbers, freely chosen, would move the route

    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    world.seed(SMALL, 8, cost=0.0001, latency=300, forced=True)  # recorded during an outage
    *_, advice = world.advice_for(MODERATE_Q)

    assert advice.hints.start_tier is None
    small = next(item for item in advice.evidence if "small model" in item.subject)
    assert small.samples == 0 and small.forced_excluded == 8
    assert "forced by a failing model are left out" in small.note
    row = next(row for row in world.optimizer.snapshot().strategies if row.tier is SMALL)
    assert row.samples == 8 and row.forced_samples == 8  # still shown in the history


def test_outage_fallbacks_do_not_steer_routes_after_the_model_recovers() -> None:
    world = World()
    for _ in range(8):
        assert start_tier(world.ask(COMPLEX_Q)) is LARGE
    world.failing = {LARGE: "rate_limit"}
    during = [world.ask(COMPLEX_Q) for _ in range(12)]
    assert sum(KIND_DEPRIORITIZED in response.feedback.kinds for response in during) >= 8
    assert any(response.fallback_count > 0 for response in during)
    assert EVENT_MODEL_SET_ASIDE in [event.kind for event in world.optimizer.snapshot().events]

    world.failing = {}
    world.clock.advance(700)  # past the longest pause; the outage records are still fresh
    *_, advice = world.advice_for(COMPLEX_Q)
    assert advice.hints.start_tier is None
    medium = next(item for item in advice.evidence if "medium model" in item.subject)
    assert medium.samples == 0 and medium.forced_excluded >= 8

    recovered = world.ask(COMPLEX_Q)
    assert start_tier(recovered) is LARGE and not recovered.feedback.influenced
    assert EVENT_MODEL_RESTORED in [event.kind for event in world.optimizer.snapshot().events]

    # The same records, had they been free choices, would have moved the route:
    # this is the contamination the tag prevents.
    for groups in world.optimizer._strategies.values():
        for group in groups.values():
            for observation in group:
                observation.forced = False
    *_, contaminated = world.advice_for(COMPLEX_Q)
    assert contaminated.hints.start_tier is MEDIUM


def test_a_request_whose_first_model_was_unavailable_is_recorded_as_forced() -> None:
    world = World()
    world.failing = {MEDIUM: "rate_limit"}
    response = world.ask(MODERATE_Q)  # the medium model fails; another model answers

    assert response.attempts[0].execution.node_results and response.answer
    row = world.optimizer.snapshot().strategies[0]
    assert row.tier is MEDIUM and row.samples == 1 and row.forced_samples == 1
    # A failure about the request itself (not availability) is a normal record.
    world.failing = {MEDIUM: "bad_request"}
    world.ask(MODERATE_Q)
    row = world.optimizer.snapshot().strategies[0]
    assert row.samples == 2 and row.forced_samples == 1


def test_an_outage_escalation_does_not_trigger_starting_higher() -> None:
    world = World()
    world.failing = {SMALL: "timeout"}
    for _ in range(10):
        world.ask(LOOKUP_Q, gap_s=200)  # spaced out: the small model is never set aside
    *_, advice = world.advice_for(LOOKUP_Q)
    assert advice.hints.start_tier is None  # its failures were the provider's, not its answers

    for groups in world.optimizer._strategies.values():  # untagged, they would have moved it
        for group in groups.values():
            for observation in group:
                observation.forced = False
    *_, contaminated = world.advice_for(LOOKUP_Q)
    assert contaminated.hints.start_tier is MEDIUM


# --------------------------------------------------------------------------- #
# First-attempt acceptance, apart from final acceptance
# --------------------------------------------------------------------------- #


def test_first_attempt_and_final_acceptance_are_recorded_apart() -> None:
    world = World()
    world.weak = {SMALL}
    response = world.ask(LOOKUP_Q)

    assert start_tier(response) is SMALL and response.escalation_count >= 1
    metrics = RequestMetrics.from_response(response)
    assert metrics.accepted is True and metrics.answered is True  # final: a stronger model
    assert metrics.first_attempt_accepted is False and metrics.escalated is True
    assert metrics.first_attempt_reliability is not None
    assert metrics.first_attempt_reliability < metrics.confidence
    row = world.optimizer.snapshot().strategies[0]
    assert row.accept_rate == 1.0 and row.first_accept_rate == 0.0 and row.first_accept_samples == 1


def test_an_answer_accepted_on_the_first_attempt_counts_as_both() -> None:
    metrics = RequestMetrics.from_response(World().ask(LOOKUP_Q))
    assert metrics.accepted and metrics.first_attempt_accepted and not metrics.escalated
    assert metrics.first_attempt_reliability == metrics.confidence


def test_a_cheaper_model_rescued_by_escalation_is_not_preferred() -> None:
    world = World()
    world.seed(MEDIUM, 8, cost=0.0004, latency=900)
    # Every answer ended accepted, but half of them only after a stronger model took over.
    # Judged on final acceptance (the old rule) the small model would have been preferred.
    world.seed(SMALL, 8, escalated=4, cost=0.0002, latency=500)

    *_, advice = world.advice_for(MODERATE_Q)

    assert advice.hints.start_tier is None
    assert "too few of its first attempts were accepted to rely on it (50% of 8" in advice.kept_reason
    small = next(item for item in advice.evidence if "small model" in item.subject)
    assert small.accept_rate == 1.0 and small.first_accept_rate == 0.5


def test_history_without_first_attempt_records_is_not_guessed(tmp_path: Path) -> None:
    def saved(tier: str) -> dict:
        # The format saved before first attempts were recorded.
        record = {
            "at": 1_000.0,
            "cost_usd": 0.0001 if tier == "small" else 0.0004,
            "latency_ms": 300.0 if tier == "small" else 900.0,
            "tokens": 500,
            "reliability": 0.9,
            "accepted": True,
            "answered": True,
            "escalations": 0,
            "fallbacks": 0,
            "failed_calls": 0,
            "verified": None,
        }
        return {
            "category": "documents",
            "complexity": "moderate",
            "risk": "low",
            "tier": tier,
            "strategy": f"saved-{tier}",
            "observations": [dict(record) for _ in range(8)],
        }

    path = tmp_path / "history.json"
    path.write_text(
        json.dumps({"version": 1, "strategies": [saved("medium"), saved("small")]}), encoding="utf-8"
    )
    world = World(state_file=path)

    rows = {row.tier: row for row in world.optimizer.snapshot().strategies}
    assert rows[SMALL].samples == 8 and rows[SMALL].first_accept_rate is None
    assert rows[SMALL].first_accept_samples == 0 and rows[SMALL].forced_samples == 0
    *_, advice = world.advice_for(MODERATE_Q)
    assert advice.hints.start_tier is None
    assert "recorded for only 0 of the 8 observations needed" in advice.kept_reason


def test_metrics_saved_before_the_first_attempt_fields_still_load() -> None:
    data = RequestMetrics.from_response(World().ask(LOOKUP_Q)).model_dump()
    for key in ("first_attempt_accepted", "first_attempt_reliability", "escalated"):
        data.pop(key)
    old = RequestMetrics.model_validate(data)
    assert old.first_attempt_accepted is None and old.first_attempt_reliability is None
    assert old.escalated is False


# --------------------------------------------------------------------------- #
# Recovery: only recent re-checks judge a running preference
# --------------------------------------------------------------------------- #


def _queries_to_recover(recheck_window: int) -> int:
    """A long drift (the small model fails), then recovery: queries until the preference ends."""
    world = World(recheck_window=recheck_window)
    world.timed = True
    world.weak = {SMALL}
    for _ in range(40):
        world.ask(LOOKUP_Q)
    assert world.optimizer.snapshot().preferences, "a preference should be in force"
    world.weak = set()
    for count in range(1, 101):
        world.ask(LOOKUP_Q)
        if not world.optimizer.snapshot().preferences:
            return count
    return 101


def test_stale_rechecks_no_longer_delay_recovery() -> None:
    recent = _queries_to_recover(recheck_window=4)  # the default
    # A window of 12 reproduces the earlier behaviour: every re-check since the
    # preference began, up to the observation window.
    all_since_start = _queries_to_recover(recheck_window=12)
    assert recent <= 15
    assert recent < all_since_start


def test_one_dissenting_recheck_does_not_end_a_preference() -> None:
    world = World()
    context = (SHARED_SCOPE, "documents", "simple", "low")
    world.seed(SMALL, 8, complexity="simple", escalated=8)
    *_, advice = world.advice_for(LOOKUP_Q)
    assert advice.hints.start_tier is MEDIUM
    world.clock.advance(1)
    world.seed(SMALL, 3, complexity="simple", escalated=3)  # three failed re-checks...
    world.clock.advance(1)
    world.seed(SMALL, 1, complexity="simple", escalated=0)  # ...and one good one

    *_, advice = world.advice_for(LOOKUP_Q)
    assert world.optimizer._preferences[context].active is MEDIUM  # 3 of the last 4 escalated

    world.clock.advance(1)
    world.seed(SMALL, 1, complexity="simple", escalated=0)  # a second good one
    *_, advice = world.advice_for(LOOKUP_Q)
    assert advice.hints.start_tier is None
    assert "the earlier preference has ended" in advice.kept_reason


def test_a_stable_world_starts_no_preference() -> None:
    world = World()
    for _ in range(60):
        response = world.ask(LOOKUP_Q)
        assert not response.feedback.influenced
    state = world.optimizer.snapshot()
    assert state.preferences == [] and state.events == []


def test_a_persistent_drift_does_not_make_the_route_flap() -> None:
    world = World()
    world.timed = True
    world.weak = {SMALL}
    for _ in range(80):
        world.ask(LOOKUP_Q)
    kinds = [event.kind for event in world.optimizer.snapshot().events]
    assert kinds.count(EVENT_PREFERENCE_STARTED) == 1
    assert not {EVENT_PREFERENCE_RETIRED, EVENT_PREFERENCE_ENDED, EVENT_PREFERENCE_EXPIRED} & set(kinds)


# --------------------------------------------------------------------------- #
# Observability: active preferences and the policy-change log
# --------------------------------------------------------------------------- #


def test_the_snapshot_shows_active_preferences_and_their_lifecycle() -> None:
    world = World()
    world.timed = True
    world.weak = {SMALL}
    for _ in range(10):
        world.ask(LOOKUP_Q)

    state = world.optimizer.snapshot()
    assert len(state.preferences) == 1
    preference = state.preferences[0]
    assert (preference.rule_tier, preference.preferred_tier) == (SMALL, MEDIUM)
    assert (preference.category, preference.complexity, preference.risk) == ("documents", "simple", "low")
    assert "were escalated after starting with the small model" in preference.reason
    assert preference.rule_observations >= 8 and preference.stale is False
    started = [event for event in state.events if event.kind == EVENT_PREFERENCE_STARTED]
    assert len(started) == 1
    assert (started[0].from_tier, started[0].to_tier) == (SMALL, MEDIUM) and started[0].samples >= 8

    world.weak = set()
    for _ in range(20):
        world.ask(LOOKUP_Q)
    state = world.optimizer.snapshot()
    assert state.preferences == []
    assert state.events[0].kind == EVENT_PREFERENCE_RETIRED  # newest first
    assert (state.events[0].from_tier, state.events[0].to_tier) == (MEDIUM, SMALL)


def test_an_idle_preference_is_shown_as_stale_and_then_expires() -> None:
    world = World()
    world.seed(SMALL, 8, complexity="simple", escalated=8)
    world.advice_for(LOOKUP_Q)
    assert world.optimizer.snapshot().preferences[0].stale is False

    world.clock.advance(world.settings.feedback.max_age_s + 1)
    assert world.optimizer.snapshot().preferences[0].stale is True
    *_, advice = world.advice_for(LOOKUP_Q)
    assert advice.hints.start_tier is None
    state = world.optimizer.snapshot()
    assert state.preferences == [] and state.events[0].kind == EVENT_PREFERENCE_EXPIRED


def test_a_safety_rejection_is_logged() -> None:
    world = World()
    request = QueryRequest(query=HIGH_RISK_Q)
    estimate = world.router.estimator.estimate(request)
    original = world.router.generator.generate(request, estimate)
    advice = world.optimizer.advise(request, estimate, original)
    advice.hints.start_tier = SMALL  # something the optimizer itself would never suggest
    world.optimizer.decide(advice, original, world.router.generator.fixed_route(request, SMALL))

    event = world.optimizer.snapshot().events[0]
    assert event.kind == EVENT_SAFETY_REJECTED and event.to_tier is SMALL
    assert "a high-risk query would get a weaker model" in event.reason


def test_preferences_and_events_stay_inside_their_session() -> None:
    world = World()
    own_a = QueryRequest(query=LOOKUP_Q, knowledge_base=KnowledgeBase.CUSTOM, session_id=SESSION_A)
    world.seed(SMALL, 8, complexity="simple", escalated=8, scope=world.optimizer.scope_of(own_a))
    estimate = world.router.estimator.estimate(QueryRequest(query=LOOKUP_Q))
    world.optimizer.advise(own_a, estimate, world.router.generator.generate(own_a, estimate))

    mine = world.optimizer.snapshot(SESSION_A)
    assert [item.scope for item in mine.preferences] == ["session"]
    assert [item.scope for item in mine.events] == ["session"]
    for other in (world.optimizer.snapshot(SESSION_B), world.optimizer.snapshot()):
        assert other.preferences == [] and other.events == []

    world.optimizer.reset_session(SESSION_A)
    assert world.optimizer.snapshot(SESSION_A).events == []


def test_the_log_holds_no_text_and_is_bounded() -> None:
    world = World(event_log_size=3)
    world.timed = True
    for weak in ({SMALL}, set(), {SMALL}, set()):
        world.weak = weak
        for _ in range(20):
            world.ask(LOOKUP_Q)
    state = world.optimizer.snapshot()
    assert 0 < len(state.events) <= 3
    dumped = state.model_dump_json()
    assert LOOKUP_Q not in dumped and "Pro plan" not in dumped
    world.optimizer.reset()
    assert world.optimizer.snapshot().events == []


def test_the_api_shows_preferences_and_events(client: TestClient) -> None:
    state = client.get("/feedback").json()
    assert state["preferences"] == [] and state["events"] == []
    for _ in range(3):
        client.post("/route", json={"query": LOOKUP_Q, "feedback_optimization": True})
    state = client.get("/feedback").json()
    # Existing fields are unchanged; the new ones sit alongside them.
    assert {"enabled_by_default", "observations", "decisions", "adjustments", "strategies", "tiers"} <= set(state)
    assert state["preferences"] == []  # the scripted models are good: nothing to prefer
    assert {"first_accept_rate", "forced_samples"} <= set(state["strategies"][0])
