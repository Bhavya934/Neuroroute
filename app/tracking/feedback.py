"""Feedback-driven optimization: learn from what earlier queries cost.

The router's rules decide the route for a query from the query alone. This
module adds memory. It records how each route actually performed and lets
that history make small, bounded changes to later decisions:

* **Model health.** A model that keeps failing in a recoverable way (rate
  limit, timeout, server error, model unavailable) is set aside for a short
  while, so later queries do not start with a call that is likely to fail.
  After the pause it is tried again; one success clears it, another failure
  doubles the pause (up to a limit).
* **Measured speed.** When a model has been measurably slower or faster than
  the planner assumes, the planner's latency estimate for it is corrected,
  so the (soft) latency budget is planned against what is really happening.
* **Starting model.** For a kind of query (category, complexity, risk) the
  history may show that starting one model higher or lower has been cheaper
  and faster to an accepted answer. With enough fresh evidence, the first
  attempt starts there.

What it never does: it does not touch retrieval, the confidence thresholds,
the budgets, the risk classification or a mandatory verifier, and it does
not move a high-risk query to a weaker model. Every suggestion goes through
``safety_violations`` before it is used; a suggestion that fails is dropped
and the rule-based route runs.

What it stores: numbers only (cost, latency, tokens, scores, counts) under
labels such as "documents / simple / low risk / small model". No query text,
no answer and no document content is kept. History of queries over uploaded
documents is kept per session and never used for another session.

Two kinds of quality signal are kept apart:

* *Heuristic*: the router's own confidence score and whether its confidence
  check accepted the answer. These drive routing, and they can be wrong.
* *Verified*: answers a person marked correct or wrong (``record_verdict``).
  These are counted separately and can only veto a weaker starting model.

The layer is off by default (``Settings.feedback.enabled``). When it is off,
nothing is recorded and no decision is touched.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from pydantic import Field

from app.config import TIER_ORDER, FeedbackSettings, ModelTier, Settings, get_settings, tier_rank
from app.core.graph import (
    ANSWER_NODE,
    RETRIEVE_NODE,
    VERIFY_NODE,
    FeedbackHints,
    nearest_available_tier,
)
from app.models.schemas import (
    BudgetConstraints,
    ComplexityEstimate,
    ComputationGraph,
    FeedbackDecision,
    FeedbackEvidence,
    FinalResponse,
    KnowledgeBase,
    NeuroRouteModel,
    NodeStatus,
    NodeType,
    QueryRequest,
    RiskLevel,
    RouteChoice,
)
from app.tracking.metrics import RequestMetrics, query_category

#: History shared by every query over the built-in knowledge base.
SHARED_SCOPE = "shared"
#: Failures that say "this model is not usable right now" (as opposed to
#: "this request was wrong"). Only these set a model aside.
AVAILABILITY_ERRORS = frozenset({"rate_limit", "timeout", "server_error", "model_unavailable"})
#: Kinds of adjustment, as listed in ``FeedbackDecision.kinds``.
KIND_START = "start_model"
KIND_DEPRIORITIZED = "deprioritized_model"
KIND_LATENCY = "latency_estimate"
KIND_EXPLORATION = "exploration"
#: How many recent requests can still be given a verdict.
_VERDICT_MEMORY = 500
#: z-value of the conservative end of a rate (about a 90% one-sided bound).
_Z = 1.28
#: The state file is rewritten at most this often (seconds).
_SAVE_INTERVAL_S = 30.0


# --------------------------------------------------------------------------- #
# Small statistics helpers
# --------------------------------------------------------------------------- #


def wilson_low(successes: int, total: int, z: float = _Z) -> float:
    """Conservative (low) end of a rate observed as ``successes`` out of ``total``.

    With few observations the bound is far below the plain rate, which is
    what stops a handful of lucky or unlucky answers from changing a route.
    """
    if total <= 0:
        return 0.0
    rate = successes / total
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return max(0.0, (rate + z * z / (2 * total) - spread) / (1 + z * z / total))


def capped_mean(values: Sequence[float], quantile: float = 0.9) -> float:
    """Mean with the largest values capped at a quantile, so one outlier cannot dominate."""
    if not values:
        return 0.0
    ordered = sorted(values)
    cap = ordered[min(len(ordered) - 1, int(math.ceil(quantile * len(ordered))) - 1)]
    return sum(min(value, cap) for value in ordered) / len(ordered)


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StrategyKey:
    """What a group of observations is about. Labels only, never text."""

    category: str
    complexity: str
    risk: str
    tier: str
    strategy: str


@dataclass
class Observation:
    """What one routed query cost, from start to finish. Numbers only."""

    at: float
    cost_usd: float
    latency_ms: float
    tokens: int
    #: The router's own confidence score for the returned answer (heuristic).
    reliability: float
    #: The router's confidence check accepted the answer (heuristic).
    accepted: bool
    answered: bool
    escalations: int = 0
    fallbacks: int = 0
    failed_calls: int = 0
    #: Set only when a person marked the answer correct or wrong.
    verified: Optional[bool] = None

    def to_json(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class StrategyStats(NeuroRouteModel):
    """Recent performance of one starting model (and route) on one kind of query."""

    scope: str = SHARED_SCOPE
    category: str
    complexity: str
    risk: str
    tier: ModelTier
    strategy: str = Field(default="", description="Route name. Empty = all routes of this model.")
    samples: int = 0
    # --- Heuristic quality (the router's own confidence check) ---
    accept_rate: float = 0.0
    accept_rate_low: float = Field(default=0.0, description="Conservative end of accept_rate.")
    avg_reliability: float = 0.0
    # --- Verified quality (answers a person marked) ---
    verified_total: int = 0
    verified_correct: int = 0
    # --- What happened ---
    escalation_rate: float = 0.0
    escalation_rate_low: float = 0.0
    failure_rate: float = Field(default=0.0, description="Queries that ended with no answer.")
    fallback_rate: float = 0.0
    failed_calls: int = 0
    # --- What it cost, to the final answer ---
    avg_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    avg_tokens: float = 0.0


class TierState(NeuroRouteModel):
    """Recent health of one model."""

    tier: ModelTier
    calls: int = 0
    failures: int = 0
    #: Measured speed against the planner's estimate (2.0 = twice as slow).
    #: ``None`` = too few calls, or close enough to the estimate.
    latency_scale: Optional[float] = None
    deprioritized: bool = False
    seconds_left: float = 0.0
    reason: str = ""


class FeedbackState(NeuroRouteModel):
    """A readable copy of the optimization history."""

    enabled_by_default: bool = False
    observations: int = 0
    decisions: int = Field(default=0, description="Queries the feedback layer looked at.")
    adjustments: int = Field(default=0, description="Queries whose first route it changed.")
    strategies: List[StrategyStats] = Field(default_factory=list)
    tiers: List[TierState] = Field(default_factory=list)


def summarise(key: StrategyKey, observations: Sequence[Observation], scope: str = SHARED_SCOPE) -> StrategyStats:
    """Reduce a group of observations to rates and averages."""
    count = len(observations)
    stats = StrategyStats(
        scope=scope,
        category=key.category,
        complexity=key.complexity,
        risk=key.risk,
        tier=ModelTier(key.tier),
        strategy=key.strategy,
        samples=count,
    )
    if not count:
        return stats
    accepted = sum(1 for item in observations if item.accepted)
    escalated = sum(1 for item in observations if item.escalations > 0)
    verified = [item.verified for item in observations if item.verified is not None]
    stats.accept_rate = accepted / count
    stats.accept_rate_low = wilson_low(accepted, count)
    stats.avg_reliability = sum(item.reliability for item in observations) / count
    stats.verified_total = len(verified)
    stats.verified_correct = sum(1 for value in verified if value)
    stats.escalation_rate = escalated / count
    stats.escalation_rate_low = wilson_low(escalated, count)
    stats.failure_rate = sum(1 for item in observations if not item.answered) / count
    stats.fallback_rate = sum(1 for item in observations if item.fallbacks > 0) / count
    stats.failed_calls = sum(item.failed_calls for item in observations)
    stats.avg_cost_usd = sum(item.cost_usd for item in observations) / count
    stats.avg_latency_ms = capped_mean([item.latency_ms for item in observations])
    stats.avg_tokens = sum(item.tokens for item in observations) / count
    return stats


# --------------------------------------------------------------------------- #
# Model health
# --------------------------------------------------------------------------- #


@dataclass
class _Call:
    at: float
    ok: bool
    kind: Optional[str] = None
    #: Measured latency divided by the planner's estimate for the same reply.
    ratio: Optional[float] = None


@dataclass
class _TierHealth:
    """Recent calls to one model, and whether it is currently set aside."""

    calls: Deque[_Call] = field(default_factory=lambda: deque(maxlen=60))
    #: Availability failures in a row (reset by any success).
    streak: int = 0
    last_failure_at: float = 0.0
    last_kind: str = ""
    #: Times in a row the model was set aside without a success in between.
    trips: int = 0
    cooldown_until: float = 0.0
    pause_s: float = 0.0

    def record(self, call: _Call, settings: FeedbackSettings) -> None:
        self.calls.append(call)
        now = call.at
        if call.ok:
            # The model works: forget the failures and any pause.
            self.streak, self.trips, self.cooldown_until = 0, 0, 0.0
            return
        if call.kind not in AVAILABILITY_ERRORS:
            return  # the request was the problem, not the model
        if self.streak and now - self.last_failure_at > settings.failure_window_s:
            self.streak = 0  # too long ago to count together
        if self.trips and now - self.cooldown_until > settings.max_age_s:
            self.trips = 0  # an old pause is forgotten
        self.streak += 1
        self.last_failure_at, self.last_kind = now, call.kind or "unknown"
        if now < self.cooldown_until:
            return  # already set aside (a high-risk query may still have tried it)
        failed_after_pause = self.trips > 0
        if self.streak >= settings.failure_threshold or failed_after_pause:
            self.trips += 1
            self.pause_s = min(
                settings.max_cooldown_s, settings.cooldown_s * 2 ** (self.trips - 1)
            )
            self.cooldown_until = now + self.pause_s

    def cooling(self, now: float) -> bool:
        return now < self.cooldown_until

    def reason(self, tier: ModelTier, now: float) -> str:
        kind = self.last_kind.replace("_", " ")
        count = max(self.streak, 1)
        failures = f"{count} time{'s' if count != 1 else ''} in a row ({kind})"
        return (
            f"the {tier.value} model failed {failures} and is set aside for "
            f"{self.pause_s:.0f} s ({max(0.0, self.cooldown_until - now):.0f} s left)"
        )

    def latency_scale(self, now: float, settings: FeedbackSettings) -> Optional[float]:
        """Measured speed against the estimate, or ``None`` when it should not be used."""
        ratios = [
            call.ratio
            for call in self.calls
            if call.ok and call.ratio is not None and now - call.at <= settings.latency_max_age_s
        ][-settings.latency_window :]
        if len(ratios) < settings.latency_min_samples:
            return None
        limit = settings.latency_scale_max
        scale = min(limit, max(1.0 / limit, median(ratios)))
        if abs(scale - 1.0) < settings.latency_deadband:
            return None
        return scale


@dataclass
class _Preference:
    """What the layer currently prefers for one kind of query."""

    active: Optional[ModelTier] = None
    #: When the preference began. Re-checks of the rule-based route after
    #: this moment decide whether it continues.
    since: float = 0.0
    since_recheck: int = 0
    explore_counter: int = 0


@dataclass
class FeedbackAdvice:
    """What the history suggests for one query, before it is checked and applied."""

    hints: FeedbackHints
    category: str
    complexity: str
    risk: RiskLevel
    scope: str
    #: Kind of the suggested starting model: ``KIND_START`` or ``KIND_EXPLORATION``.
    start_kind: str = KIND_START
    reasons: List[str] = field(default_factory=list)
    #: Why nothing was suggested for the starting model (shown when no change is made).
    kept_reason: str = ""
    evidence: List[FeedbackEvidence] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Safety gate
# --------------------------------------------------------------------------- #


def route_choice(graph: ComputationGraph) -> RouteChoice:
    """Reduce a graph to the parts a feedback decision is allowed to compare."""
    nodes = {node.node_id: node for node in graph.nodes}
    answer = nodes[graph.output_node_id]
    verifier = nodes.get(VERIFY_NODE)
    return RouteChoice(
        route_name=graph.route_name,
        tier=answer.tier,
        retrieval=RETRIEVE_NODE in nodes,
        verifier=verifier is not None,
        verifier_required=bool(verifier is not None and verifier.params.get("required")),
        verifier_tier=verifier.tier if verifier is not None else None,
        estimated_cost_usd=graph.estimated_cost_usd,
        estimated_latency_ms=graph.estimated_latency_ms,
    )


def safety_violations(
    original: ComputationGraph,
    adjusted: ComputationGraph,
    risk: RiskLevel,
    budget: Optional[BudgetConstraints] = None,
    models_set_aside: bool = False,
) -> List[str]:
    """Return why a feedback-adjusted route must not be used (empty = it may).

    These are the lines feedback is never allowed to cross, whatever the
    history says:

    * a mandatory verifier stays, and stays mandatory;
    * retrieval stays, and so does the "answer only from the documents" rule;
    * the worst-case cost still fits the cost budget;
    * a high-risk query never gets a weaker answering or verifying model;
    * the answering model moves by at most one step, unless models are set
      aside as failing (then the route matches what a fallback would use).
    """
    before, after = route_choice(original), route_choice(adjusted)
    problems: List[str] = []
    if before.verifier_required and not (after.verifier and after.verifier_required):
        problems.append("the mandatory verifier would be lost")
    if before.retrieval and not after.retrieval:
        problems.append("document retrieval would be dropped")
    before_rule = original.get_node(ANSWER_NODE).params.get("document_dependent")
    after_rule = adjusted.get_node(ANSWER_NODE).params.get("document_dependent")
    if before_rule and not after_rule:
        problems.append("the answer would no longer be tied to the documents")
    limit = budget.max_cost_usd if budget is not None else None
    if (
        limit is not None
        and adjusted.estimated_max_cost_usd > limit
        and adjusted.estimated_max_cost_usd > original.estimated_max_cost_usd
    ):
        problems.append("the worst-case cost would exceed the cost budget")
    if before.tier is None or after.tier is None:
        return problems
    step = tier_rank(after.tier) - tier_rank(before.tier)
    if risk is RiskLevel.HIGH:
        if step < 0:
            problems.append("a high-risk query would get a weaker model")
        if before.verifier_tier is not None and (
            after.verifier_tier is None
            or tier_rank(after.verifier_tier) < tier_rank(before.verifier_tier)
        ):
            problems.append("a high-risk answer would get a weaker verifier")
    if abs(step) > 1 and not models_set_aside:
        problems.append("the model would move by more than one step")
    return problems


# --------------------------------------------------------------------------- #
# The optimizer
# --------------------------------------------------------------------------- #


class FeedbackOptimizer:
    """Keeps the performance history and turns it into bounded routing advice.

    One instance belongs to one ``NeuroRouter`` and is shared by every
    request it serves, so it is safe to use from several threads.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            now: Clock used for ages and pauses (seconds). Replaceable so that
                simulations and tests do not have to wait.
        """
        self.settings: Settings = settings or get_settings()
        self.config: FeedbackSettings = self.settings.feedback
        self._now = now
        self._lock = threading.RLock()
        #: scope -> (kind of query, model, route) -> recent observations.
        self._strategies: "OrderedDict[str, Dict[StrategyKey, Deque[Observation]]]" = OrderedDict()
        self._health: Dict[ModelTier, _TierHealth] = {tier: _TierHealth() for tier in TIER_ORDER}
        self._preferences: Dict[Tuple[str, str, str, str], _Preference] = {}
        self._recent: "OrderedDict[str, Observation]" = OrderedDict()
        self._decisions = 0
        self._adjustments = 0
        self._last_saved = 0.0
        self._load()

    # ------------------------------------------------------------------ #
    # Switch
    # ------------------------------------------------------------------ #

    def active_for(self, request: QueryRequest) -> bool:
        """Is feedback-driven optimization on for this request?"""
        if request.feedback_optimization is not None:
            return request.feedback_optimization
        return self.config.enabled

    @staticmethod
    def scope_of(request: QueryRequest) -> str:
        """Whose history a request reads and writes.

        Queries over the built-in knowledge base share one history. Queries
        that read uploaded documents use a history of their own session,
        because what works on one person's files says nothing about another's.
        """
        if request.knowledge_base is KnowledgeBase.DEFAULT:
            return SHARED_SCOPE
        digest = hashlib.sha256((request.session_id or "").encode("utf-8")).hexdigest()[:16]
        return f"session:{digest}"

    # ------------------------------------------------------------------ #
    # Advice (before the first attempt)
    # ------------------------------------------------------------------ #

    def advise(
        self, request: QueryRequest, estimate: ComplexityEstimate, original: ComputationGraph
    ) -> FeedbackAdvice:
        """Suggest adjustments to the rule-based first route, with the reasons.

        Nothing is applied here. The pipeline builds the adjusted route and
        ``decide`` checks it before it is used.
        """
        advice = FeedbackAdvice(
            hints=FeedbackHints(),
            category=query_category(estimate),
            complexity=estimate.level.value,
            risk=estimate.risk,
            scope=self.scope_of(request),
        )
        if request.force_tier is not None:
            advice.kept_reason = "The model is fixed by the request, so history is not applied."
            return advice
        before = route_choice(original)
        if before.tier is None:
            return advice
        high_risk = estimate.risk is RiskLevel.HIGH

        with self._lock:
            now = self._now()
            self._set_aside_failing_models(advice, before, high_risk, now)
            if high_risk:
                advice.kept_reason = (
                    "High-risk query: history never changes its model, its verifier or "
                    "its latency plan."
                )
                return advice
            self._correct_latency_estimates(advice, now)
            if before.tier in advice.hints.deprioritized:
                advice.kept_reason = ""
                return advice
            self._prefer_starting_model(advice, before.tier, now)
        return advice

    def _set_aside_failing_models(
        self, advice: FeedbackAdvice, before: RouteChoice, high_risk: bool, now: float
    ) -> None:
        cooling = {tier: health for tier, health in self._health.items() if health.cooling(now)}
        if not cooling:
            return
        if len(cooling) == len(TIER_ORDER):
            advice.reasons.append(
                "Every model has been failing, so none is preferred and the rule-based "
                "route is kept."
            )
            return
        for tier, health in cooling.items():
            advice.evidence.append(self._health_evidence(tier, health, now))
            if high_risk:
                # Never move a high-risk query, or its verifier, to something weaker.
                replacement = nearest_available_tier(tier, cooling)
                weaker = replacement is None or tier_rank(replacement) < tier_rank(tier)
                if tier is before.tier and weaker:
                    advice.reasons.append(
                        f"The {tier.value} model has been failing, but a high-risk query is "
                        "never moved to a weaker model, so it is still tried."
                    )
                    continue
                if tier is before.verifier_tier:
                    advice.reasons.append(
                        f"The {tier.value} model has been failing, but a high-risk answer "
                        "keeps its verifier, so it is still tried."
                    )
                    continue
            advice.hints.deprioritized[tier] = health.reason(tier, now)

    def _correct_latency_estimates(self, advice: FeedbackAdvice, now: float) -> None:
        for tier, health in self._health.items():
            scale = health.latency_scale(now, self.config)
            if scale is None:
                continue
            advice.hints.latency_scale[tier] = scale
            speed = f"{scale:.1f}x slower" if scale > 1 else f"{1 / scale:.1f}x faster"
            advice.evidence.append(
                FeedbackEvidence(
                    subject=f"speed of the {tier.value} model",
                    samples=sum(1 for call in health.calls if call.ok and call.ratio is not None),
                    note=f"Recent calls were {speed} than the planner assumes.",
                )
            )

    def _prefer_starting_model(self, advice: FeedbackAdvice, rule_tier: ModelTier, now: float) -> None:
        """Compare the rule-based starting model with its neighbours on recent history."""
        config = self.config
        context = (advice.scope, advice.category, advice.complexity, advice.risk.value)
        preference = self._preferences.setdefault(context, _Preference())
        kind = f"{advice.complexity} {advice.category} queries ({advice.risk.value} risk)"

        rule = self._tier_stats(advice, rule_tier, now)
        on_rechecks = False
        if preference.active is not None:
            # A preference is running: judge the rule-based route on what it
            # has done since, once there is enough of that.
            rechecks = self._tier_stats(advice, rule_tier, now, since=preference.since)
            if rechecks.samples >= config.recheck_min_samples:
                rule, on_rechecks = rechecks, True
        advice.evidence.append(self._evidence(rule, kind))
        if on_rechecks:
            advice.evidence[-1].note = (
                f"The {rule.samples} re-checks of the rule-based route since the preference began."
            )
        if rule.samples < config.min_samples and not on_rechecks:
            preference.active = None
            advice.kept_reason = (
                f"Only {rule.samples} of the {config.min_samples} recent observations needed "
                f"exist for {kind}, so the rule-based route is kept."
            )
            return

        index = tier_rank(rule_tier)
        lower = TIER_ORDER[index - 1] if index > 0 else None
        upper = TIER_ORDER[index + 1] if index + 1 < len(TIER_ORDER) else None
        blocked = advice.hints.deprioritized
        notes: List[str] = []
        choice: Optional[Tuple[ModelTier, str, str]] = None  # (tier, kind, reason)

        # 1. A neighbour with a record of its own: compare cost and latency to the answer.
        scored: List[Tuple[float, ModelTier, StrategyStats]] = []
        unknown: Dict[ModelTier, StrategyStats] = {}
        for neighbour in (lower, upper):
            if neighbour is None or neighbour in blocked:
                continue
            stats = self._tier_stats(advice, neighbour, now)
            if stats.samples < config.min_samples:
                unknown[neighbour] = stats
                continue
            advice.evidence.append(self._evidence(stats, kind))
            problem = self._unreliable(stats, rule, weaker=tier_rank(neighbour) < index)
            if problem:
                notes.append(f"The {neighbour.value} model is not preferred: {problem}.")
                continue
            score = self._score(stats, rule)
            margin = (
                config.keep_improvement if preference.active is neighbour else config.min_improvement
            )
            if score <= 1.0 - margin:
                scored.append((score, neighbour, stats))
            else:
                notes.append(
                    f"The {neighbour.value} model is not clearly more efficient here "
                    f"(score {score:.2f} against 1.00 for the {rule_tier.value} model)."
                )
        if scored:
            score, tier, stats = min(scored, key=lambda item: item[0])
            choice = (
                tier,
                KIND_START,
                f"On recent {kind}, starting with the {tier.value} model cost "
                f"{self._change(stats.avg_cost_usd, rule.avg_cost_usd)} and took "
                f"{self._change(stats.avg_latency_ms, rule.avg_latency_ms)} than starting with "
                f"the {rule_tier.value} model ({stats.samples} and {rule.samples} observations), "
                f"with {stats.accept_rate:.0%} of answers accepted by the confidence check.",
            )
        # 2. First attempts that keep being escalated are wasted: start one model higher.
        elif (
            upper is not None
            and upper in unknown
            and rule.escalation_rate_low >= config.escalation_trigger
        ):
            escalated = round(rule.escalation_rate * rule.samples)
            choice = (
                upper,
                KIND_START,
                f"{escalated} of the last {rule.samples} {kind} were escalated after starting "
                f"with the {rule_tier.value} model, so this one starts with the "
                f"{upper.value} model.",
            )
        # 3. Opt-in exploration: learn whether the next cheaper model is enough.
        elif (
            config.explore_every > 0
            and lower is not None
            and lower in unknown
            and advice.risk is RiskLevel.LOW
            and rule.accept_rate_low >= config.min_accept_rate
        ):
            preference.explore_counter += 1
            if preference.explore_counter % config.explore_every == 0:
                advice.start_kind = KIND_EXPLORATION
                advice.hints.start_tier = lower
                advice.hints.start_reason = "exploration"
                advice.reasons.append(
                    f"Exploration (every {self._ordinal(config.explore_every)} query of this "
                    f"kind): the {lower.value} model is tried on one of the {kind} to learn "
                    "whether it is enough. The confidence check and escalation still apply."
                )
                return

        if choice is None:
            if on_rechecks:
                # The re-checks no longer support the preference: the older
                # record of the rule-based route describes a past condition.
                self._retire(advice, rule_tier, before=preference.since)
                notes.insert(
                    0,
                    f"Recent re-checks show the {rule_tier.value} model handles {kind} again, "
                    "so the earlier preference has ended.",
                )
            preference.active = None
            preference.since_recheck = 0
            advice.kept_reason = " ".join(notes) or (
                f"History of {kind} ({rule.samples} recent observations) shows no clearly "
                "more efficient starting model, so the rule-based route is kept."
            )
            return

        tier, start_kind, reason = choice
        if preference.active is not tier:
            preference.since = now
            preference.since_recheck = 0
        preference.active = tier
        preference.since_recheck += 1
        if config.recheck_every and preference.since_recheck >= config.recheck_every:
            preference.since_recheck = 0
            advice.kept_reason = (
                f"History prefers starting {kind} with the {tier.value} model, but every "
                f"{self._ordinal(config.recheck_every)} such query takes the rule-based route "
                "so that its record stays current."
            )
            return
        advice.start_kind = start_kind
        advice.hints.start_tier = tier
        advice.hints.start_reason = "history of similar queries"
        advice.reasons.append(reason)

    def _unreliable(self, stats: StrategyStats, rule: StrategyStats, weaker: bool) -> Optional[str]:
        """Say why a starting model's record is not good enough, or ``None`` if it is."""
        config = self.config
        if stats.failure_rate > config.max_failure_rate:
            return f"{stats.failure_rate:.0%} of its queries ended with no answer"
        if (
            stats.verified_total >= config.min_verified_samples
            and stats.verified_correct / stats.verified_total < config.min_verified_accuracy
        ):
            return (
                f"only {stats.verified_correct} of {stats.verified_total} answers that were "
                "checked by a person were correct"
            )
        if weaker and stats.accept_rate_low < config.min_accept_rate:
            return (
                f"too few of its answers were accepted to rely on it ({stats.accept_rate:.0%} "
                f"of {stats.samples}; the cautious estimate {stats.accept_rate_low:.0%} is "
                f"below {config.min_accept_rate:.0%})"
            )
        if stats.accept_rate < rule.accept_rate - 0.05:
            return (
                f"fewer of its answers were accepted ({stats.accept_rate:.0%} against "
                f"{rule.accept_rate:.0%})"
            )
        return None

    def _score(self, stats: StrategyStats, rule: StrategyStats) -> float:
        """Combined cost and latency against the rule-based start (below 1 = better)."""
        cost = stats.avg_cost_usd / rule.avg_cost_usd if rule.avg_cost_usd > 0 else 1.0
        latency = stats.avg_latency_ms / rule.avg_latency_ms if rule.avg_latency_ms > 0 else 1.0
        weight = self.config.cost_weight
        return weight * cost + (1 - weight) * latency

    @staticmethod
    def _change(value: float, reference: float) -> str:
        if reference <= 0:
            return "about the same"
        change = (value / reference - 1) * 100
        if abs(change) < 0.5:
            return "about the same"
        return f"{abs(change):.0f}% {'less' if change < 0 else 'more'}"

    @staticmethod
    def _ordinal(number: int) -> str:
        if 10 <= number % 100 <= 20:
            return f"{number}th"
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
        return f"{number}{suffix}"

    # ------------------------------------------------------------------ #
    # Decision (after the adjusted route is built)
    # ------------------------------------------------------------------ #

    def decide(
        self,
        advice: FeedbackAdvice,
        original: ComputationGraph,
        adjusted: ComputationGraph,
        budget: Optional[BudgetConstraints] = None,
    ) -> Tuple[ComputationGraph, FeedbackDecision]:
        """Check the adjusted route and return the route to run with its explanation.

        If the adjusted route crosses a safety line, the original route is
        returned and ``advice.hints`` is emptied so that nothing of the
        suggestion is applied later in the request either.
        """
        before, after = route_choice(original), route_choice(adjusted)
        decision = FeedbackDecision(
            original=before,
            adjusted=before,
            evidence=advice.evidence,
            category=advice.category,
            complexity=advice.complexity,
            risk=advice.risk.value,
            history_scope=SHARED_SCOPE if advice.scope == SHARED_SCOPE else "session",
        )
        with self._lock:
            self._decisions += 1

        problems = safety_violations(
            original,
            adjusted,
            advice.risk,
            budget,
            models_set_aside=bool(advice.hints.deprioritized),
        )
        if problems:
            advice.hints = FeedbackHints()
            decision.reason = (
                "History suggested a change, but it was not applied because "
                + " and ".join(problems)
                + ". The rule-based route is kept."
            )
            return original, decision

        changed = (
            before.tier is not after.tier
            or before.verifier != after.verifier
            or before.verifier_tier is not after.verifier_tier
            or before.retrieval != after.retrieval
            or before.route_name != after.route_name
        )
        if not changed:
            # The route is the same; only latency estimates may differ.
            decision.adjusted = after
            notes = list(advice.reasons)
            if advice.kept_reason:
                notes.append(advice.kept_reason)
            if advice.hints.latency_scale:
                notes.append(
                    "Latency estimates were corrected with measured speed; the route did not change."
                )
            decision.reason = " ".join(notes) or "History gave no reason to change the rule-based route."
            return adjusted, decision

        kinds: List[str] = []
        set_aside = advice.hints.deprioritized
        if before.tier in set_aside or before.verifier_tier in set_aside:
            kinds.append(KIND_DEPRIORITIZED)
        if advice.hints.start_tier is not None and after.tier is advice.hints.start_tier:
            kinds.append(advice.start_kind)
        reasons = list(advice.reasons)
        if KIND_DEPRIORITIZED in kinds:
            used = after.tier.value if after.tier else "another"
            for tier, why in set_aside.items():
                if tier in (before.tier, before.verifier_tier):
                    reasons.insert(0, f"{why[0].upper()}{why[1:]}, so the {used} model is used.")
        if not kinds:
            kinds.append(KIND_LATENCY)
            reasons.append(
                "With latency estimates corrected by measured speed, the rule-based route no "
                "longer fits the latency budget, so the planner's own budget rules changed it."
            )
        decision.influenced = True
        decision.source = "feedback"
        decision.kinds = kinds
        decision.adjusted = after
        decision.reason = " ".join(reasons)
        with self._lock:
            self._adjustments += 1
        return adjusted, decision

    # ------------------------------------------------------------------ #
    # Recording (after the query is answered)
    # ------------------------------------------------------------------ #

    def observe(self, request: QueryRequest, response: FinalResponse) -> None:
        """Record how a finished query went. Numbers and labels only."""
        metrics = RequestMetrics.from_response(response)  # the existing reduction
        with self._lock:
            now = self._now()
            self._observe_model_calls(response, now)
            if request.force_tier is None and metrics.start_tier is not None and metrics.routes:
                key = StrategyKey(
                    category=metrics.category,
                    complexity=metrics.complexity_level.value,
                    risk=metrics.risk.value,
                    tier=metrics.start_tier.value,
                    strategy=metrics.routes[0],
                )
                observation = Observation(
                    at=now,
                    cost_usd=metrics.cost_usd,
                    latency_ms=metrics.latency_ms,
                    tokens=metrics.tokens,
                    reliability=metrics.confidence,
                    accepted=metrics.accepted,
                    answered=metrics.answered,
                    escalations=metrics.escalations,
                    fallbacks=metrics.fallbacks,
                    failed_calls=metrics.failed_calls,
                )
                self._group(self.scope_of(request), key).append(observation)
                self._recent[request.request_id] = observation
                while len(self._recent) > _VERDICT_MEMORY:
                    self._recent.popitem(last=False)
            self._save_if_due(now)

    def _observe_model_calls(self, response: FinalResponse, now: float) -> None:
        for record in response.attempts:
            for result in record.execution.node_results:
                if result.node_type not in (NodeType.MODEL, NodeType.VERIFIER) or result.reused:
                    continue
                tier = record.graph.get_node(result.node_id).tier
                if tier is None:
                    continue
                if result.status is NodeStatus.SUCCESS:
                    expected = self.settings.get_model(tier).estimate_latency_ms(
                        result.usage.completion_tokens
                    )
                    ratio = result.latency_ms / expected if expected > 0 and result.latency_ms > 0 else None
                    self._health[tier].record(_Call(now, True, ratio=ratio), self.config)
                elif result.status is NodeStatus.FAILED and result.model_id and result.error_kind != "budget":
                    self._health[tier].record(
                        _Call(now, False, kind=result.error_kind or "unknown"), self.config
                    )

    def record_verdict(self, request_id: str, correct: bool) -> bool:
        """Mark a recent answer as verified correct or wrong. False if it is not known."""
        with self._lock:
            observation = self._recent.get(request_id)
            if observation is None:
                return False
            observation.verified = bool(correct)
            return True

    # ------------------------------------------------------------------ #
    # Reading and resetting
    # ------------------------------------------------------------------ #

    def snapshot(self, session_id: Optional[str] = None) -> FeedbackState:
        """A readable copy of the history: the shared part, plus one session's own."""
        with self._lock:
            now = self._now()
            scopes = [SHARED_SCOPE]
            if session_id:
                digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
                scopes.append(f"session:{digest}")
            strategies: List[StrategyStats] = []
            for scope in scopes:
                for key, group in self._strategies.get(scope, {}).items():
                    fresh = self._fresh(group, now)
                    if fresh:
                        label = SHARED_SCOPE if scope == SHARED_SCOPE else "session"
                        strategies.append(summarise(key, fresh, label))
            strategies.sort(
                key=lambda item: (item.scope, item.category, item.complexity, item.risk, tier_rank(item.tier), item.strategy)
            )
            tiers = []
            for tier in TIER_ORDER:
                health = self._health[tier]
                cooling = health.cooling(now)
                tiers.append(
                    TierState(
                        tier=tier,
                        calls=len(health.calls),
                        failures=sum(1 for call in health.calls if not call.ok),
                        latency_scale=health.latency_scale(now, self.config),
                        deprioritized=cooling,
                        seconds_left=max(0.0, health.cooldown_until - now) if cooling else 0.0,
                        reason=health.reason(tier, now) if cooling else "",
                    )
                )
            return FeedbackState(
                enabled_by_default=self.config.enabled,
                observations=sum(item.samples for item in strategies),
                decisions=self._decisions,
                adjustments=self._adjustments,
                strategies=strategies,
                tiers=tiers,
            )

    def reset(self) -> None:
        """Forget everything: every history, every pause and every preference."""
        with self._lock:
            self._strategies.clear()
            self._health = {tier: _TierHealth() for tier in TIER_ORDER}
            self._preferences.clear()
            self._recent.clear()
            self._decisions = self._adjustments = 0
            path = self.config.state_file
            if path is not None:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass

    def reset_session(self, session_id: str) -> None:
        """Forget the history of one session's uploaded documents."""
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
        scope = f"session:{digest}"
        with self._lock:
            self._strategies.pop(scope, None)
            for context in [key for key in self._preferences if key[0] == scope]:
                del self._preferences[context]

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _group(self, scope: str, key: StrategyKey) -> Deque[Observation]:
        groups = self._strategies.get(scope)
        if groups is None:
            groups = self._strategies[scope] = {}
            sessions = [name for name in self._strategies if name != SHARED_SCOPE]
            for name in sessions[: max(0, len(sessions) - self.config.max_sessions)]:
                del self._strategies[name]  # oldest sessions first
        elif scope != SHARED_SCOPE:
            self._strategies.move_to_end(scope)
        group = groups.get(key)
        if group is None:
            group = groups[key] = deque(maxlen=self.config.window)
        return group

    def _fresh(self, group: Sequence[Observation], now: float) -> List[Observation]:
        return [item for item in group if now - item.at <= self.config.max_age_s]

    def _groups(self, advice: FeedbackAdvice, tier: ModelTier) -> List[Deque[Observation]]:
        """Every group of this kind of query that started with ``tier`` (one per route)."""
        wanted = (advice.category, advice.complexity, advice.risk.value, tier.value)
        return [
            group
            for key, group in self._strategies.get(advice.scope, {}).items()
            if (key.category, key.complexity, key.risk, key.tier) == wanted
        ]

    def _retire(self, advice: FeedbackAdvice, tier: ModelTier, before: float) -> None:
        """Drop observations of ``tier`` on this kind of query made before a moment."""
        for group in self._groups(advice, tier):
            kept = [item for item in group if item.at >= before]
            group.clear()
            group.extend(kept)

    def _tier_stats(
        self, advice: FeedbackAdvice, tier: ModelTier, now: float, since: float = 0.0
    ) -> StrategyStats:
        """Recent queries of this kind that started with ``tier``, over all its routes."""
        observations: List[Observation] = []
        for group in self._groups(advice, tier):
            observations.extend(item for item in self._fresh(group, now) if item.at >= since)
        observations.sort(key=lambda item: item.at)
        merged = StrategyKey(advice.category, advice.complexity, advice.risk.value, tier.value, "")
        return summarise(merged, observations[-self.config.window :])

    @staticmethod
    def _evidence(stats: StrategyStats, kind: str) -> FeedbackEvidence:
        if not stats.samples:
            return FeedbackEvidence(
                subject=f"starting {kind} with the {stats.tier.value} model",
                note="No recent observations.",
            )
        return FeedbackEvidence(
            subject=f"starting {kind} with the {stats.tier.value} model",
            samples=stats.samples,
            accept_rate=stats.accept_rate,
            escalation_rate=stats.escalation_rate,
            failure_rate=stats.failure_rate,
            avg_cost_usd=stats.avg_cost_usd,
            avg_latency_ms=stats.avg_latency_ms,
            avg_reliability=stats.avg_reliability,
            verified_total=stats.verified_total,
            verified_correct=stats.verified_correct,
        )

    @staticmethod
    def _health_evidence(tier: ModelTier, health: _TierHealth, now: float) -> FeedbackEvidence:
        calls = len(health.calls)
        failures = sum(1 for call in health.calls if not call.ok)
        return FeedbackEvidence(
            subject=f"recent calls to the {tier.value} model",
            samples=calls,
            failure_rate=failures / calls if calls else None,
            note=health.reason(tier, now)[0].upper() + health.reason(tier, now)[1:] + ".",
        )

    # ------------------------------------------------------------------ #
    # Optional state file (shared history only; numbers and labels)
    # ------------------------------------------------------------------ #

    def _save_if_due(self, now: float) -> None:
        if self.config.state_file is None or now - self._last_saved < _SAVE_INTERVAL_S:
            return
        self.save()

    def save(self) -> None:
        """Write the shared history to the state file, if one is configured."""
        path = self.config.state_file
        if path is None:
            return
        with self._lock:
            data = {
                "version": 1,
                "strategies": [
                    {**key.__dict__, "observations": [item.to_json() for item in group]}
                    for key, group in self._strategies.get(SHARED_SCOPE, {}).items()
                ],
            }
            self._last_saved = self._now()
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(data), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            pass  # history is an optimization; failing to save it must not fail a query

    def _load(self) -> None:
        path = self.config.state_file
        if path is None or not Path(path).exists():
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for entry in data.get("strategies", []):
                observations = entry.pop("observations", [])
                group = self._group(SHARED_SCOPE, StrategyKey(**entry))
                for item in observations:
                    group.append(Observation(**item))
        except (OSError, ValueError, TypeError):
            self._strategies.clear()  # an unreadable file is treated as no history
