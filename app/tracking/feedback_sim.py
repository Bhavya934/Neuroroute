"""Offline simulation: static routing against feedback-driven routing.

SIMULATED EVIDENCE ONLY. Nothing in this module calls a model provider, and
none of its numbers are measurements of the live system. The models are
replaced by a scripted stand-in whose speed, price behaviour, availability
and answer quality are set by the scenario; time is a simulated clock.

What is real: the router. The same ``NeuroRouter`` (estimator, graph
generator, executor, confidence check, escalator and feedback layer) runs in
both arms, with its real rules and thresholds. Only the model replies, the
documents and the clock are simulated.

How a scenario runs:

* A stream of queries is drawn from a fixed mix of kinds, by seed.
* The world changes by phase (for example: the large model is rate limited
  from query 100 to query 199). Phases are tied to the query number, so both
  arms meet the same conditions at the same query.
* Each arm routes the same stream: ``static`` with feedback off, ``feedback``
  with it on. Random draws are keyed by query, model and call number, so the
  two arms see the same luck whenever they make the same call.
* The simulator knows whether each simulated answer is right. That is the
  "simulated correctness" in the results. The router does not see it; it sees
  only what a real router sees (the reported confidence, the verifier's
  score, the overlap with the passages).

Run it with ``python run.py simulate``. Results go to
``results/feedback_sim/``.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.config import (
    PROJECT_ROOT,
    TIER_ORDER,
    FeedbackSettings,
    ModelTier,
    Settings,
)
from app.core.pipeline import NeuroRouter
from app.models.schemas import (
    BudgetConstraints,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RetrievedDocument,
    TokenUsage,
)
from app.tracking.feedback import FeedbackOptimizer
from app.tracking.metrics import failed_model_calls, query_category
from app.utils.helpers import estimate_tokens, use_clock

DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "feedback_sim"
DEFAULT_SEEDS: Tuple[int, ...] = (1, 2, 3, 4, 5)
#: Every wrong simulated answer starts with this, so the simulated verifier
#: (and the simulator's own scoring) can tell right from wrong.
WRONG_MARK = "It is probably something else:"

SMALL, MEDIUM, LARGE = ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE


# --------------------------------------------------------------------------- #
# The simulated world
# --------------------------------------------------------------------------- #


class SimClock:
    """Simulated time, in seconds. Advances only when something "takes time"."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds

    def advance_ms(self, milliseconds: float) -> None:
        self.seconds += milliseconds / 1000.0


@dataclass(frozen=True)
class TierBehaviour:
    """How one simulated model behaves during a phase."""

    #: Chance that an answer is right, by how hard the query is.
    quality: Dict[str, float]
    #: Speed against the planner's estimate (2.0 = twice as slow).
    latency_scale: float = 1.0
    #: Output tokens against the usual amount (3.0 = three times the output cost).
    output_scale: float = 1.0
    #: Chance that a call fails, and how.
    failure_rate: float = 0.0
    failure_kind: str = "rate_limit"
    #: Time a failed call wastes (the client's own retries and waits).
    failure_latency_ms: float = 2500.0
    #: Chance that a wrong answer still reports high confidence.
    overconfidence: float = 0.0
    #: Chance that a right answer reports low confidence.
    underconfidence: float = 0.0
    #: Chance that the model, as a verifier, scores an answer the wrong way.
    verifier_noise: float = 0.0

    def with_(self, **changes: Any) -> "TierBehaviour":
        return TierBehaviour(**{**self.__dict__, **changes})


#: The normal world: the small model is good at easy queries only.
NORMAL: Dict[ModelTier, TierBehaviour] = {
    SMALL: TierBehaviour(quality={"easy": 0.97, "medium": 0.70, "hard": 0.40}),
    MEDIUM: TierBehaviour(quality={"easy": 0.99, "medium": 0.95, "hard": 0.80}),
    LARGE: TierBehaviour(quality={"easy": 0.99, "medium": 0.98, "hard": 0.95}),
}


@dataclass(frozen=True)
class Phase:
    """A stretch of queries during which the world stays the same."""

    name: str
    start: int
    behaviours: Dict[ModelTier, TierBehaviour]


@dataclass(frozen=True)
class QueryKind:
    """A kind of query in the stream."""

    name: str
    difficulty: str  # "easy", "medium" or "hard": selects the simulated quality
    output_tokens: int
    texts: Tuple[str, ...]
    right_answer: str


PRO_PLAN = "The Pro plan allows 600 requests per minute and 250,000 requests per day."
UPTIME = (
    "Acme Cloud commits to 99.9% monthly uptime on the Pro plan and 99.99% on the Enterprise plan."
)
STARTER = "The Starter plan costs 19 dollars per month and allows 60 requests per minute."

KINDS: Dict[str, QueryKind] = {
    "simple": QueryKind(
        "simple",
        "easy",
        60,
        ("What is the capital of France?", "Who wrote Pride and Prejudice?"),
        "The answer is Paris, the capital of France, as commonly stated.",
    ),
    "lookup": QueryKind(
        "lookup",
        "easy",
        80,
        (
            "How many requests per minute does the Pro plan allow?",
            "What monthly uptime does the Enterprise plan promise?",
        ),
        f"{PRO_PLAN} {UPTIME}",
    ),
    "calculation": QueryKind(
        "calculation", "easy", 40, ("What is 17 * 23?",), "17 * 23 = 391."
    ),
    "moderate": QueryKind(
        "moderate",
        "medium",
        220,
        (
            "Compare the Starter and Pro plans of Acme Cloud on monthly price and API rate "
            "limits, and explain which one suits a small startup.",
        ),
        f"{STARTER} {PRO_PLAN} A small startup is usually served by the Starter plan until "
        "it needs more than 60 requests per minute.",
    ),
    "complex": QueryKind(
        "complex",
        "hard",
        480,
        (
            "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
            "design a step-by-step migration strategy, and evaluate the main risks.",
        ),
        "A monolith is simpler to build, test and deploy for a 10-person team, while "
        "microservices allow independent scaling at the price of operational work. A sound "
        "strategy is to keep the monolith, draw module boundaries, extract one service at a "
        "time behind an interface, and measure after each step. The main risks are data "
        "consistency across services, added latency and the load on a small team.",
    ),
    "high_risk": QueryKind(
        "high_risk",
        "hard",
        300,
        (
            "What is the maximum safe daily dose of ibuprofen for an adult, and when should "
            "someone see a doctor?",
        ),
        "For adults, over-the-counter ibuprofen is generally limited to 1,200 mg per day "
        "unless a doctor advises otherwise. See a doctor if pain lasts more than a few days, "
        "or at once after signs of stomach bleeding or an allergic reaction.",
    ),
}


@dataclass(frozen=True)
class Scenario:
    """One controlled experiment."""

    name: str
    title: str
    description: str
    expectation: str
    mix: Dict[str, float]
    phases: Tuple[Phase, ...]
    queries: int = 300
    #: Simulated time between queries.
    gap_s: float = 4.0
    #: Latency budget sent with every request. ``None`` = the default (8 s).
    latency_budget_ms: Optional[float] = None
    #: Feedback settings that differ from the defaults (stated in the report).
    feedback: Dict[str, Any] = field(default_factory=dict)

    def phase(self, index: int) -> Phase:
        current = self.phases[0]
        for phase in self.phases:
            if index >= phase.start:
                current = phase
        return current


EVERYDAY_MIX = {
    "simple": 0.35,
    "lookup": 0.25,
    "calculation": 0.05,
    "moderate": 0.20,
    "complex": 0.10,
    "high_risk": 0.05,
}
HEAVY_MIX = {
    "simple": 0.30,
    "lookup": 0.20,
    "calculation": 0.05,
    "moderate": 0.15,
    "complex": 0.22,
    "high_risk": 0.08,
}


def _with(tier: ModelTier, **changes: Any) -> Dict[ModelTier, TierBehaviour]:
    """The normal world with one model changed."""
    return {**NORMAL, tier: NORMAL[tier].with_(**changes)}


#: A world where the small model is nearly as good as the medium one on
#: medium-hard queries, and wrong answers sometimes look confident.
_CAPABLE_SMALL: Dict[ModelTier, TierBehaviour] = {
    tier: behaviour.with_(overconfidence=0.30)
    for tier, behaviour in _with(
        SMALL, quality={"easy": 0.97, "medium": 0.92, "hard": 0.40}
    ).items()
}

SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        name="stable",
        title="Stable world (control)",
        description="Nothing changes. The rule-based routes are already sensible.",
        expectation="Feedback should change little or nothing, and must not make things worse.",
        mix=EVERYDAY_MIX,
        phases=(Phase("stable", 0, NORMAL),),
    ),
    Scenario(
        name="outage",
        title="Large model rate limited, then restored",
        description=(
            "From query 100 to 199 every call to the large model fails with a rate limit "
            "after 2.5 s of retries. It works again from query 200."
        ),
        expectation=(
            "Static routing pays for a failed call on every complex query during the outage. "
            "Feedback should set the large model aside after repeated failures, go straight "
            "to the medium model, and return to the large model after it recovers. High-risk "
            "queries must still try the large model."
        ),
        mix=HEAVY_MIX,
        phases=(
            Phase("before", 0, NORMAL),
            Phase("outage", 100, _with(LARGE, failure_rate=1.0)),
            Phase("after", 200, NORMAL),
        ),
    ),
    Scenario(
        name="slowdown",
        title="Medium model slows down under a 4 s latency budget",
        description=(
            "Every request carries a 4 s latency budget. From query 100 to 199 the medium "
            "model is 8 times slower than the planner assumes. It is normal again from 200."
        ),
        expectation=(
            "Static routing keeps planning with the published speed and overruns the budget. "
            "Feedback should correct the latency estimate from measured calls, so the "
            "planner's own latency rules pick routes that fit. Fewer answers may be verified "
            "or come from the medium model while it is slow."
        ),
        mix=EVERYDAY_MIX,
        phases=(
            Phase("before", 0, NORMAL),
            Phase("slow", 100, _with(MEDIUM, latency_scale=8.0)),
            Phase("after", 200, NORMAL),
        ),
        latency_budget_ms=4000.0,
    ),
    Scenario(
        name="small_drift",
        title="Small model gets worse at easy queries, then recovers",
        description=(
            "From query 100 to 199 the small model answers easy queries correctly only 25% "
            "of the time (and reports low confidence when wrong), so most first attempts are "
            "escalated. It recovers from query 200."
        ),
        expectation=(
            "Static routing pays for a wasted first attempt on most easy queries. Feedback "
            "should start those queries on the medium model once enough escalations are "
            "seen, and return to the small model after re-checks show it has recovered."
        ),
        mix=EVERYDAY_MIX,
        phases=(
            Phase("before", 0, NORMAL),
            Phase("drift", 100, _with(SMALL, quality={"easy": 0.25, "medium": 0.20, "hard": 0.10})),
            Phase("after", 200, NORMAL),
        ),
    ),
    Scenario(
        name="noisy",
        title="Noisy confidence signals in a stable world",
        description=(
            "Nothing changes, but 15% of right answers report low confidence, 10% of wrong "
            "answers report high confidence and verifiers misjudge 10% of answers."
        ),
        expectation=(
            "Feedback should not chase the noise: few or no adjustments, and no loss of "
            "simulated correctness."
        ),
        mix=EVERYDAY_MIX,
        phases=(
            Phase(
                "noisy",
                0,
                {
                    tier: behaviour.with_(underconfidence=0.15, overconfidence=0.10, verifier_noise=0.10)
                    for tier, behaviour in NORMAL.items()
                },
            ),
        ),
    ),
    Scenario(
        name="explore_cost",
        title="Medium model becomes expensive; opt-in exploration",
        description=(
            "The small model is nearly as good as the medium model on medium-hard queries "
            "(92% against 95%). From query 60 the medium model writes four times as many "
            "output tokens, so it costs and takes more. In every model, 30% of wrong answers "
            "report high confidence. Exploration is switched on (every 5th query of a kind); "
            "it is off by default."
        ),
        expectation=(
            "Without exploration nothing can be learned about the cheaper model. With it, "
            "feedback should find that the small model is enough for medium-hard queries and "
            "prefer it. Simulated correctness may drop slightly: the acceptance signal is a "
            "heuristic."
        ),
        mix=EVERYDAY_MIX,
        phases=(
            Phase("before", 0, _CAPABLE_SMALL),
            Phase(
                "expensive",
                60,
                {**_CAPABLE_SMALL, MEDIUM: _CAPABLE_SMALL[MEDIUM].with_(output_scale=4.0)},
            ),
        ),
        feedback={"explore_every": 5},
    ),
)


# --------------------------------------------------------------------------- #
# Stand-ins for the model provider and the document index
# --------------------------------------------------------------------------- #


@dataclass
class SimQuery:
    index: int
    kind: QueryKind
    text: str


class SimRetriever:
    """Returns a fixed passage when a keyword matches. No embedding model."""

    def __init__(self, clock: SimClock) -> None:
        self.clock = clock
        self.documents = {
            "pro plan": RetrievedDocument(doc_id="limits::0", content=PRO_PLAN, source="limits.md", score=0.74),
            "enterprise": RetrievedDocument(doc_id="sla::0", content=UPTIME, source="sla.md", score=0.70),
            "starter": RetrievedDocument(doc_id="plans::0", content=STARTER, source="plans.md", score=0.68),
        }

    def _matches(self, query: str) -> List[RetrievedDocument]:
        text = query.lower()
        found = [document for keyword, document in self.documents.items() if keyword in text]
        return sorted(found, key=lambda document: document.score, reverse=True)

    def best_relevance(self, query: str, scope: Any = None) -> float:
        matches = self._matches(query)
        return matches[0].score if matches else 0.08

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_relevance: Optional[float] = None,
        scope: Any = None,
    ) -> List[RetrievedDocument]:
        self.clock.advance_ms(30.0)  # local search
        minimum = 0.35 if min_relevance is None else min_relevance
        matches = [document for document in self._matches(query) if document.score >= minimum]
        return matches[: top_k or len(matches)]


class SimLLM:
    """Stands in for ``LLMClient``: replies, speed, cost and failures follow the scenario."""

    supports_reasoning_override = True

    def __init__(self, settings: Settings, scenario: Scenario, seed: int, clock: SimClock) -> None:
        self.settings = settings
        self.scenario = scenario
        self.seed = seed
        self.clock = clock
        self.current: Optional[SimQuery] = None
        self.calls = 0
        self._numbering: Counter = Counter()

    def reasoning_effort_supported(self, tier: ModelTier, effort: str) -> bool:
        return self.settings.get_model(tier).supports_reasoning_effort(effort)

    def output_allowance(self, tier: ModelTier, requested: Optional[int] = None) -> int:
        return min(
            requested or self.settings.generation.max_output_tokens, self.settings.output_cap(tier)
        )

    def generate(
        self,
        tier: ModelTier,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        node_id: str = "model",
        node_type: NodeType = NodeType.MODEL,
        json_mode: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> NodeResult:
        assert self.current is not None, "set SimLLM.current before routing a query"
        query = self.current
        model = self.settings.get_model(tier)
        behaviour = self.scenario.phase(query.index).behaviours[tier]
        allowance = self.output_allowance(tier, max_output_tokens)
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        # The same query, model and call number draw the same numbers in both arms.
        slot = (query.index, tier.value, node_type.value)
        self._numbering[slot] += 1
        rng = random.Random(f"{self.seed}|{slot}|{self._numbering[slot]}")
        self.calls += 1

        if rng.random() < behaviour.failure_rate:
            self.clock.advance_ms(behaviour.failure_latency_ms)
            return NodeResult(
                node_id=node_id,
                node_type=node_type,
                status=NodeStatus.FAILED,
                model_id=model.model_id,
                latency_ms=behaviour.failure_latency_ms,
                error=f"Simulated provider failure ({behaviour.failure_kind}).",
                error_kind=behaviour.failure_kind,
                http_attempts=3,
                output_allowance=allowance,
            )

        if node_type is NodeType.VERIFIER:
            wrong = WRONG_MARK in full_prompt
            if rng.random() < behaviour.verifier_noise:
                wrong = not wrong
            text = f"SCORE: {28 if wrong else 92}\nREASON: Simulated review."
            completion = int(60 * behaviour.output_scale)
        else:
            correct = rng.random() < behaviour.quality[query.kind.difficulty]
            if correct:
                reported = 45 if rng.random() < behaviour.underconfidence else 93
                answer = query.kind.right_answer
            else:
                reported = 90 if rng.random() < behaviour.overconfidence else 40
                answer = f"{WRONG_MARK} a different figure applies in this case, roughly 42."
            text = f"{answer}\nCONFIDENCE: {reported}"
            completion = int(query.kind.output_tokens * behaviour.output_scale)
        completion = max(1, min(completion, allowance))
        prompt_tokens = estimate_tokens(full_prompt)
        latency = (
            model.estimate_latency_ms(completion) * behaviour.latency_scale * rng.uniform(0.85, 1.15)
        )
        self.clock.advance_ms(latency)
        return NodeResult(
            node_id=node_id,
            node_type=node_type,
            status=NodeStatus.SUCCESS,
            output=text,
            model_id=model.model_id,
            usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion),
            cost_usd=model.estimate_cost(prompt_tokens, completion),
            latency_ms=latency,
            output_allowance=allowance,
        )


# --------------------------------------------------------------------------- #
# Running an arm
# --------------------------------------------------------------------------- #


@dataclass
class QueryRecord:
    """What happened to one simulated query in one arm."""

    index: int
    phase: str
    kind: str
    complexity: str
    category: str
    risk: str
    route: str
    start_tier: str
    final_tier: str
    influenced: bool
    kinds: List[str]
    cost_usd: float
    latency_ms: float
    tokens: int
    model_calls: int
    failed_calls: int
    escalations: int
    fallbacks: int
    accepted: bool
    answered: bool
    #: Ground truth known only to the simulator.
    correct: bool
    over_latency_budget: bool
    #: Real time the feedback layer took (not simulated), in milliseconds.
    overhead_ms: float = 0.0


def simulation_settings(feedback_on: bool, overrides: Optional[Dict[str, Any]] = None) -> Settings:
    """Default settings with the estimator kept to its rules (no model or embedding call)."""
    base = Settings()
    return base.model_copy(
        update={
            "estimator": base.estimator.model_copy(
                update={"use_llm_tiebreak": False, "semantic_risk": False, "risk_llm_check": False}
            ),
            "feedback": FeedbackSettings(enabled=feedback_on, **(overrides or {})),
        }
    )


def query_stream(scenario: Scenario, seed: int) -> List[SimQuery]:
    rng = random.Random(f"{seed}|stream|{scenario.name}")
    names, weights = list(scenario.mix), list(scenario.mix.values())
    stream = []
    for index in range(scenario.queries):
        kind = KINDS[rng.choices(names, weights)[0]]
        stream.append(SimQuery(index, kind, rng.choice(kind.texts)))
    return stream


def run_arm(scenario: Scenario, seed: int, feedback_on: bool) -> Tuple[List[QueryRecord], float]:
    """Route the scenario's query stream once. Returns the records and the real seconds used."""
    settings = simulation_settings(feedback_on, scenario.feedback)
    clock = SimClock()
    llm = SimLLM(settings, scenario, seed, clock)
    budget = settings.budget.max_latency_ms
    request_budget = None
    if scenario.latency_budget_ms is not None:
        budget = scenario.latency_budget_ms
        request_budget = BudgetConstraints(max_latency_ms=budget)
    records: List[QueryRecord] = []
    started = time.perf_counter()
    with use_clock(clock):
        router = NeuroRouter(
            settings,
            llm=llm,
            retriever=SimRetriever(clock),
            feedback=FeedbackOptimizer(settings, now=clock),
        )
        for query in query_stream(scenario, seed):
            llm.current = query
            response = router.route(QueryRequest(query=query.text, budget=request_budget))
            records.append(_record(scenario, query, response, budget))
            clock.advance_ms(scenario.gap_s * 1000.0)
    return records, time.perf_counter() - started


def _record(
    scenario: Scenario, query: SimQuery, response: FinalResponse, latency_budget_ms: float
) -> QueryRecord:
    first = response.attempts[0].graph
    start_tier = first.get_node(first.output_node_id).tier
    feedback = response.feedback
    answered = bool(response.answer)
    return QueryRecord(
        index=query.index,
        phase=scenario.phase(query.index).name,
        kind=query.kind.name,
        complexity=response.complexity.level.value,
        category=query_category(response.complexity),
        risk=response.complexity.risk.value,
        route=first.route_name,
        start_tier=start_tier.value if start_tier else "",
        final_tier=response.final_tier.value if response.final_tier else "",
        influenced=bool(feedback and feedback.influenced),
        kinds=list(feedback.kinds) if feedback else [],
        cost_usd=response.total_cost_usd,
        latency_ms=response.total_latency_ms,
        tokens=response.usage.total_tokens,
        model_calls=sum(
            1
            for record in response.attempts
            for result in record.execution.node_results
            if result.model_id and result.status is not NodeStatus.SKIPPED
        ),
        failed_calls=failed_model_calls(response),
        escalations=response.escalation_count,
        fallbacks=response.fallback_count,
        accepted=response.confidence.passed and answered,
        answered=answered,
        correct=answered and WRONG_MARK not in response.answer,
        over_latency_budget=response.total_latency_ms > latency_budget_ms,
        overhead_ms=feedback.overhead_ms if feedback else 0.0,
    )


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def percentile(values: Sequence[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = share * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarise_records(records: Sequence[QueryRecord]) -> Dict[str, Any]:
    count = len(records)
    if not count:
        return {"queries": 0}
    latencies = [record.latency_ms for record in records]
    kinds: Counter = Counter()
    for record in records:
        kinds.update(record.kinds)
    return {
        "queries": count,
        "total_cost_usd": sum(record.cost_usd for record in records),
        "mean_latency_ms": sum(latencies) / count,
        "median_latency_ms": percentile(latencies, 0.5),
        "p95_latency_ms": percentile(latencies, 0.95),
        "total_tokens": sum(record.tokens for record in records),
        "model_calls": sum(record.model_calls for record in records),
        "failed_model_calls": sum(record.failed_calls for record in records),
        "escalations": sum(record.escalations for record in records),
        "fallbacks": sum(record.fallbacks for record in records),
        "unanswered": sum(1 for record in records if not record.answered),
        "accepted_pct": 100.0 * sum(1 for record in records if record.accepted) / count,
        "simulated_correct_pct": 100.0 * sum(1 for record in records if record.correct) / count,
        "over_latency_budget": sum(1 for record in records if record.over_latency_budget),
        "adjusted_queries": sum(1 for record in records if record.influenced),
        "adjustments_by_kind": dict(kinds),
    }


def _change_pct(feedback: float, static: float) -> Optional[float]:
    return None if static == 0 else (feedback / static - 1.0) * 100.0


def compare(static: Dict[str, Any], feedback: Dict[str, Any]) -> Dict[str, Any]:
    """Feedback against static. Negative cost or latency change = feedback used less."""
    return {
        "cost_change_pct": _change_pct(feedback["total_cost_usd"], static["total_cost_usd"]),
        "mean_latency_change_pct": _change_pct(feedback["mean_latency_ms"], static["mean_latency_ms"]),
        "p95_latency_change_pct": _change_pct(feedback["p95_latency_ms"], static["p95_latency_ms"]),
        "token_change_pct": _change_pct(feedback["total_tokens"], static["total_tokens"]),
        "failed_model_calls_change": feedback["failed_model_calls"] - static["failed_model_calls"],
        "escalations_change": feedback["escalations"] - static["escalations"],
        "over_latency_budget_change": feedback["over_latency_budget"] - static["over_latency_budget"],
        "accepted_change_points": feedback["accepted_pct"] - static["accepted_pct"],
        "simulated_correct_change_points": feedback["simulated_correct_pct"]
        - static["simulated_correct_pct"],
    }


def _mean(dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Average numeric fields over seeds (dicts of counts are summed per key and averaged)."""
    result: Dict[str, Any] = {}
    for key in dicts[0]:
        values = [item[key] for item in dicts]
        if isinstance(values[0], dict):
            totals: Dict[str, float] = defaultdict(float)
            for value in values:
                for name, number in value.items():
                    totals[name] += number
            result[key] = {name: total / len(dicts) for name, total in totals.items()}
        else:
            known = [value for value in values if value is not None]
            result[key] = sum(known) / len(known) if known else None
    return result


def run_scenario(scenario: Scenario, seeds: Sequence[int] = DEFAULT_SEEDS) -> Dict[str, Any]:
    """Run both arms of a scenario for every seed and summarise."""
    per_seed: List[Dict[str, Any]] = []
    overheads: List[float] = []
    real_seconds = {"static": 0.0, "feedback": 0.0}
    timeline: List[Dict[str, Any]] = []
    for seed in seeds:
        static_records, static_s = run_arm(scenario, seed, feedback_on=False)
        feedback_records, feedback_s = run_arm(scenario, seed, feedback_on=True)
        real_seconds["static"] += static_s
        real_seconds["feedback"] += feedback_s
        overheads.extend(record.overhead_ms for record in feedback_records)
        static, feedback = summarise_records(static_records), summarise_records(feedback_records)
        phases = {}
        for phase in scenario.phases:
            in_static = [record for record in static_records if record.phase == phase.name]
            in_feedback = [record for record in feedback_records if record.phase == phase.name]
            if in_static:
                phases[phase.name] = {
                    "static": summarise_records(in_static),
                    "feedback": summarise_records(in_feedback),
                }
                phases[phase.name]["change"] = compare(
                    phases[phase.name]["static"], phases[phase.name]["feedback"]
                )
                adjusted_at = [record.index - phase.start for record in in_feedback if record.influenced]
                phases[phase.name]["lag"] = {
                    "first_adjusted_after": min(adjusted_at) if adjusted_at else None,
                    "last_adjusted_after": max(adjusted_at) if adjusted_at else None,
                }
        per_seed.append(
            {
                "seed": seed,
                "static": static,
                "feedback": feedback,
                "change": compare(static, feedback),
                "phases": phases,
            }
        )
        if seed == seeds[0]:
            timeline = [
                {
                    "index": record.index,
                    "phase": record.phase,
                    "kind": record.kind,
                    "static_route": other.route,
                    "feedback_route": record.route,
                    "adjustment": ", ".join(record.kinds),
                }
                for record, other in zip(feedback_records, static_records)
                if record.influenced
            ]
    changes = [item["change"] for item in per_seed]
    queries = scenario.queries * len(seeds)
    return {
        "name": scenario.name,
        "title": scenario.title,
        "description": scenario.description,
        "expectation": scenario.expectation,
        "queries_per_seed": scenario.queries,
        "seeds": list(seeds),
        "latency_budget_ms": scenario.latency_budget_ms,
        "feedback_settings_changed": dict(scenario.feedback),
        "mean": {
            "static": _mean([item["static"] for item in per_seed]),
            "feedback": _mean([item["feedback"] for item in per_seed]),
            "change": _mean(changes),
            "phases": {
                phase: {
                    arm: _mean([item["phases"][phase][arm] for item in per_seed if phase in item["phases"]])
                    for arm in ("static", "feedback", "change", "lag")
                }
                for phase in per_seed[0]["phases"]
            },
        },
        "range_over_seeds": {
            key: [min(c[key] for c in changes), max(c[key] for c in changes)]
            for key in ("cost_change_pct", "mean_latency_change_pct", "simulated_correct_change_points")
            if all(c[key] is not None for c in changes)
        },
        "per_seed": per_seed,
        "adjusted_queries_first_seed": timeline,
        "overhead": {
            "note": "Real (not simulated) time spent in the feedback layer per query.",
            "mean_ms": sum(overheads) / len(overheads) if overheads else 0.0,
            "p95_ms": percentile(overheads, 0.95),
            "max_ms": max(overheads) if overheads else 0.0,
            "real_ms_per_query_static_arm": 1000.0 * real_seconds["static"] / queries,
            "real_ms_per_query_feedback_arm": 1000.0 * real_seconds["feedback"] / queries,
        },
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _signed(value: Optional[float], unit: str = "%", digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}{unit}"


def _row(label: str, static: Any, feedback: Any, change: str) -> str:
    return f"| {label} | {static} | {feedback} | {change} |"


def scenario_markdown(result: Dict[str, Any]) -> str:
    mean = result["mean"]
    static, feedback, change = mean["static"], mean["feedback"], mean["change"]
    lines = [
        f"## {result['title']}",
        "",
        result["description"],
        "",
        f"*Expected:* {result['expectation']}",
        "",
    ]
    if result["feedback_settings_changed"]:
        changed = ", ".join(f"`{key}={value}`" for key, value in result["feedback_settings_changed"].items())
        lines += [f"Feedback settings changed from the defaults for this scenario: {changed}.", ""]
    lines += [
        f"Mean of {len(result['seeds'])} seeds, {result['queries_per_seed']} queries each. Simulated.",
        "",
        "| Measure | Static | Feedback | Change |",
        "|---|---:|---:|---:|",
        _row("Total cost", f"${static['total_cost_usd']:.4f}", f"${feedback['total_cost_usd']:.4f}", _signed(change["cost_change_pct"])),
        _row("Mean latency", f"{static['mean_latency_ms']:.0f} ms", f"{feedback['mean_latency_ms']:.0f} ms", _signed(change["mean_latency_change_pct"])),
        _row("P95 latency", f"{static['p95_latency_ms']:.0f} ms", f"{feedback['p95_latency_ms']:.0f} ms", _signed(change["p95_latency_change_pct"])),
        _row("Tokens", f"{static['total_tokens']:,.0f}", f"{feedback['total_tokens']:,.0f}", _signed(change["token_change_pct"])),
        _row("Failed model calls", f"{static['failed_model_calls']:.1f}", f"{feedback['failed_model_calls']:.1f}", _signed(change["failed_model_calls_change"], "")),
        _row("Escalations", f"{static['escalations']:.1f}", f"{feedback['escalations']:.1f}", _signed(change["escalations_change"], "")),
        _row("Fallbacks", f"{static['fallbacks']:.1f}", f"{feedback['fallbacks']:.1f}", _signed(feedback["fallbacks"] - static["fallbacks"], "")),
        _row("Over the latency budget", f"{static['over_latency_budget']:.1f}", f"{feedback['over_latency_budget']:.1f}", _signed(change["over_latency_budget_change"], "")),
        _row("Accepted by the confidence check (heuristic)", f"{static['accepted_pct']:.1f}%", f"{feedback['accepted_pct']:.1f}%", _signed(change["accepted_change_points"], " pts")),
        _row("Simulated correctness (ground truth)", f"{static['simulated_correct_pct']:.1f}%", f"{feedback['simulated_correct_pct']:.1f}%", _signed(change["simulated_correct_change_points"], " pts")),
        _row("Queries whose route feedback changed", "0", f"{feedback['adjusted_queries']:.1f}", ""),
        "",
    ]
    ranges = result["range_over_seeds"]
    if ranges:
        lines.append(
            "Range over seeds: cost "
            f"{_signed(ranges['cost_change_pct'][0])} to {_signed(ranges['cost_change_pct'][1])}, "
            f"mean latency {_signed(ranges['mean_latency_change_pct'][0])} to "
            f"{_signed(ranges['mean_latency_change_pct'][1])}, simulated correctness "
            f"{_signed(ranges['simulated_correct_change_points'][0], ' pts')} to "
            f"{_signed(ranges['simulated_correct_change_points'][1], ' pts')}."
        )
        lines.append("")
    if len(mean["phases"]) > 1:
        lines += [
            "By phase (feedback against static). The last two columns say how many queries "
            "into the phase the first and the last route change happened (mean over the seeds "
            "in which the phase had any).",
            "",
            "| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, phase in mean["phases"].items():
            delta, lag = phase["change"], phase["lag"]
            first, last = lag["first_adjusted_after"], lag["last_adjusted_after"]
            lines.append(
                f"| {name} | {_signed(delta['cost_change_pct'])} | "
                f"{_signed(delta['mean_latency_change_pct'])} | "
                f"{_signed(delta['failed_model_calls_change'], '')} | "
                f"{_signed(delta['over_latency_budget_change'], '')} | "
                f"{_signed(delta['simulated_correct_change_points'], ' pts')} | "
                f"{phase['feedback']['adjusted_queries']:.1f} | "
                f"{'none' if first is None else f'query {first:.0f}'} | "
                f"{'none' if last is None else f'query {last:.0f}'} |"
            )
        lines.append("")
    kinds = feedback.get("adjustments_by_kind") or {}
    if kinds:
        listed = ", ".join(f"{name.replace('_', ' ')} {count:.1f}" for name, count in sorted(kinds.items()))
        lines += [f"Adjustments per run, by kind: {listed}.", ""]
    return "\n".join(lines)


def report_markdown(results: Sequence[Dict[str, Any]]) -> str:
    overhead = [result["overhead"] for result in results]
    mean_overhead = sum(item["mean_ms"] for item in overhead) / len(overhead)
    worst = max(item["max_ms"] for item in overhead)
    lines = [
        "# Feedback-driven routing: offline simulation",
        "",
        "**Everything in this file is simulated.** No model provider was called. Model "
        "replies, speeds, failures, documents and time are scripted by each scenario; only "
        "the router itself is real. These numbers show how the feedback layer behaves under "
        "controlled conditions. They are not measurements of the live system and must not be "
        "quoted as live improvements.",
        "",
        "Each scenario routes the same stream of queries twice: once with feedback off "
        "(static) and once with feedback on. \"Simulated correctness\" is the simulator's own "
        "ground truth; \"accepted\" is the router's heuristic confidence check. Negative cost "
        "and latency changes mean feedback used less.",
        "",
        "## Overview",
        "",
        "| Scenario | Cost | Mean latency | P95 latency | Failed calls | Simulated correctness | Routes changed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        change, feedback = result["mean"]["change"], result["mean"]["feedback"]
        lines.append(
            f"| {result['title']} | {_signed(change['cost_change_pct'])} | "
            f"{_signed(change['mean_latency_change_pct'])} | "
            f"{_signed(change['p95_latency_change_pct'])} | "
            f"{_signed(change['failed_model_calls_change'], '')} | "
            f"{_signed(change['simulated_correct_change_points'], ' pts')} | "
            f"{feedback['adjusted_queries']:.1f} of {result['queries_per_seed']} |"
        )
    lines += [
        "",
        "## Overhead of the feedback layer (real time, not simulated)",
        "",
        f"Mean {mean_overhead:.3f} ms per query across scenarios; largest single value "
        f"{worst:.3f} ms. This covers the history look-up, the second planning pass when an "
        "adjustment is suggested, the safety check and the recording. It makes no model call "
        "and loads no model.",
        "",
    ]
    lines += [scenario_markdown(result) for result in results]
    return "\n".join(lines).rstrip() + "\n"


def run_all(
    out_dir: Optional[Path] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    scenarios: Sequence[Scenario] = SCENARIOS,
) -> List[Dict[str, Any]]:
    """Run every scenario and, if ``out_dir`` is given, save the results there."""
    results = [run_scenario(scenario, seeds) for scenario in scenarios]
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "simulated": True,
            "note": "Simulated evidence only. No model provider was called.",
            "tier_order": [tier.value for tier in TIER_ORDER],
            "scenarios": results,
        }
        (out_dir / "simulation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out_dir / "report.md").write_text(report_markdown(results), encoding="utf-8")
    return results
