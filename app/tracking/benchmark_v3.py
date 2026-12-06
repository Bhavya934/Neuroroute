"""V3 live benchmark: what feedback-driven self-optimization adds, and what it does not.

V2 compared NeuroRoute with fixed configurations. V3 compares NeuroRoute with
itself, so that the contribution of the feedback layer can be seen on its own:

* ``A`` - adaptive NeuroRoute with feedback off (the production default). This is
  NOT V2's fixed "large model + retrieval" baseline: estimation, routing,
  confidence checks, escalation and fallbacks all still run.
* ``B`` - feedback on, but only model health and latency correction: the
  starting-model preference rules are switched off for this arm.
* ``C`` - feedback on with starting-model preferences (production settings).
* ``D`` - ``C`` plus controlled exploration (optional).

Every arm has its own optimizer, in memory, never saved and never the server's;
the arms answer the same questions in the same order, with the same injected
faults at the same query positions, and the order of the arms rotates from one
question to the next.

Faults are injected around the real client (``FaultInjectingLLM``):

* outage: calls to one model fail with a recoverable server error. **No request
  is sent**; the call is recorded as injected, never as a provider failure.
* slowdown: the real call is made, then the benchmark really waits the added
  time before returning, so end-to-end latency includes it.

Everything else is a real Groq call. Correctness is marked only by frozen
rubrics (``app/tracking/rubrics.py`` marking function); the router's own
confidence is reported as acceptance, never as correctness.

    python -m app.tracking.benchmark_v3 --plan       # protocol, workload and estimates; no API call
    python -m app.tracking.benchmark_v3 --dry-run    # whole schedule with a mocked model; no API call
    python -m app.tracking.benchmark_v3 --run        # live (needs explicit approval first)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from app.config import PROJECT_ROOT, TIER_ORDER, ModelTier, Settings, get_settings
from app.models.schemas import (
    BudgetConstraints,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RiskLevel,
    TokenUsage,
)
from app.tracking.competitive_v2 import Pacer
from app.tracking.feedback import EVENT_SAFETY_REJECTED, FeedbackOptimizer
from app.tracking.metrics import RequestMetrics
from app.tracking.rubrics import CompetitiveQuery, evaluate, rubric_fingerprint
from app.utils.helpers import estimate_tokens, use_clock

V3_DIR: Path = PROJECT_ROOT / "results" / "v3"
DRY_RUN_DIR: Path = V3_DIR / "dry_run"

#: Hard limit on what the whole V3 experiment may spend (list prices).
SPEND_CAP_USD = 0.50
#: No query may cost more than its budget (budget enforcement), so a run is
#: started only when this much is still left under the cap.
PER_RUN_RESERVE_USD = 0.01
SEED = 20261206
#: Questions the rubric author flagged as borderline before any run. They stay in;
#: correctness is also reported without them, as a sensitivity check.
FLAGGED_QUESTIONS = frozenset(
    {"M11", "M15", "M19", "M21", "M28", "S35", "S60", "M10", "M22", "M25", "M27", "M31", "M47",
     "A10", "A21", "A28", "A37", "A42", "A52", "A56", "A58"}
)

#: Injected outage: the reply a failing provider would give, after the time
#: the SDK's bounded retries would take. Fixed in advance.
INJECTED_ERROR_KIND = "server_error"
INJECTED_ERROR_DELAY_MS = 1000.0
INJECTED_ERROR_TEXT = "[INJECTED FAULT] Simulated HTTP 503 from the benchmark; no request was sent"

# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #

ARM_A, ARM_B, ARM_C, ARM_D = "A", "B", "C", "D"


@dataclass(frozen=True)
class ArmSpec:
    key: str
    label: str
    description: str
    feedback: bool
    preferences: bool = True
    explore_every: int = 0


ARMS: Dict[str, ArmSpec] = {
    ARM_A: ArmSpec(
        ARM_A,
        "Adaptive, feedback off",
        "Production default: estimation, routing, confidence check, escalation and fallback; "
        "no feedback layer. Not V2's fixed large-model RAG baseline.",
        feedback=False,
    ),
    ARM_B: ArmSpec(
        ARM_B,
        "Health and latency only",
        "Feedback on; failing models are set aside and latency estimates corrected, but no "
        "starting-model preference is ever formed (switched off for this arm).",
        feedback=True,
        preferences=False,
    ),
    ARM_C: ArmSpec(
        ARM_C,
        "Full feedback",
        "Feedback on with the production feedback settings, including starting-model preferences.",
        feedback=True,
    ),
    ARM_D: ArmSpec(
        ARM_D,
        "Full feedback + exploration",
        "As C, plus exploration: every 3rd low-risk query of a kind tries the next cheaper model.",
        feedback=True,
        explore_every=3,
    ),
}


class HealthLatencyOnlyOptimizer(FeedbackOptimizer):
    """Arm B: model health and latency correction, no starting-model preferences."""

    def _prefer_starting_model(self, advice: Any, rule_tier: ModelTier, now: float) -> None:
        advice.kept_reason = (
            "Benchmark arm B: starting-model preferences are switched off; only model health "
            "and latency correction apply."
        )


def arm_settings(base: Settings, arm: ArmSpec) -> Settings:
    """The base settings with this arm's feedback configuration. Nothing else differs."""
    feedback = base.feedback.model_copy(
        update={
            "enabled": False,  # the request opts in (arms B-D); the default stays off
            "state_file": None,  # never read or write a history file
            "explore_every": arm.explore_every,
        }
    )
    return base.model_copy(update={"feedback": feedback})


def make_optimizer(settings: Settings, arm: ArmSpec, now: Optional[Callable[[], float]] = None) -> FeedbackOptimizer:
    cls = FeedbackOptimizer if arm.preferences else HealthLatencyOnlyOptimizer
    return cls(settings, now=now) if now is not None else cls(settings)


# --------------------------------------------------------------------------- #
# Faults
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Fault:
    """A fault on one model for query positions ``start`` (inclusive) to ``end`` (exclusive)."""

    kind: str  # "outage" or "slowdown"
    tier: ModelTier
    start: int
    end: int
    added_ms: float = 0.0

    def covers(self, position: int, tier: ModelTier) -> bool:
        return self.tier is tier and self.start <= position < self.end


class FaultInjectingLLM:
    """Wraps the real (or mocked) client: injects scheduled faults, records every call.

    Calls outside a fault go to the wrapped client unchanged. Each call is
    recorded with ``injected`` set to the fault kind or ``None``, so injected
    faults are never mistaken for provider failures.
    """

    def __init__(
        self,
        inner: Any,
        settings: Settings,
        faults: Sequence[Fault] = (),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._settings = settings
        self.faults = list(faults)
        self.position = 0
        self.events: List[Dict[str, Any]] = []
        self._sleep = sleep
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:  # everything else is the real client's
        return getattr(self._inner, name)

    def start_run(self, position: int) -> None:
        self.position = position
        self.events = []

    def _fault(self, tier: ModelTier) -> Optional[Fault]:
        return next((fault for fault in self.faults if fault.covers(self.position, tier)), None)

    def generate(self, tier: ModelTier, prompt: str, *args: Any, **kwargs: Any) -> NodeResult:
        fault = self._fault(tier)
        node_id = kwargs.get("node_id", "model")
        node_type = kwargs.get("node_type", NodeType.MODEL)
        started = time.perf_counter()
        if fault is not None and fault.kind == "outage":
            self._sleep(INJECTED_ERROR_DELAY_MS / 1000.0)
            result = NodeResult(
                node_id=node_id,
                node_type=node_type,
                status=NodeStatus.FAILED,
                model_id=self._settings.get_model(tier).model_id,
                latency_ms=INJECTED_ERROR_DELAY_MS,
                error=INJECTED_ERROR_TEXT,
                error_kind=INJECTED_ERROR_KIND,
            )
        else:
            result = self._inner.generate(tier, prompt, *args, **kwargs)
            if fault is not None and fault.kind == "slowdown":
                self._sleep(fault.added_ms / 1000.0)
                result = result.model_copy(update={"latency_ms": result.latency_ms + fault.added_ms})
        headers: Dict[str, str] = {}
        if fault is None or fault.kind != "outage":
            read = getattr(self._inner, "_headers", None)
            if callable(read):
                try:
                    headers = {k: v for k, v in dict(read()).items() if k.startswith("x-ratelimit")}
                except Exception:  # noqa: BLE001 - headers are informational
                    headers = {}
        with self._lock:
            self.events.append(
                {
                    "kind": "model_call",
                    "tier": tier.value,
                    "model_id": result.model_id,
                    "node_id": node_id,
                    "node_type": getattr(node_type, "value", str(node_type)),
                    "status": result.status.value,
                    "error_kind": result.error_kind,
                    "injected": fault.kind if fault is not None else None,
                    "added_ms": fault.added_ms if fault is not None and fault.kind == "slowdown" else 0.0,
                    "natural_rate_limit": fault is None and result.error_kind == "rate_limit",
                    "prompt_tokens": result.usage.prompt_tokens,
                    "completion_tokens": result.usage.completion_tokens,
                    "cost_usd": result.cost_usd,
                    "engine_latency_ms": round(result.latency_ms, 1),
                    "wall_ms": round((time.perf_counter() - started) * 1000.0, 1),
                    "headers": headers,
                }
            )
        return result


# --------------------------------------------------------------------------- #
# Mocked model for the dry run (no network, clearly labelled)
# --------------------------------------------------------------------------- #

#: Share of mocked answers that repeat the rubric's reference, per tier.
MOCK_CORRECT_SHARE = {ModelTier.SMALL: 0.80, ModelTier.MEDIUM: 0.90, ModelTier.LARGE: 0.95}
#: Hidden reasoning tokens a mocked call is billed for, per tier (from V2's live calls).
MOCK_REASONING_TOKENS = {ModelTier.SMALL: 40, ModelTier.MEDIUM: 180, ModelTier.LARGE: 350}


class MockLLM:
    """Stands in for ``LLMClient`` in the dry run. Every reply is invented and marked MOCK.

    It answers with the rubric's reference for a fixed share of questions per
    tier (chosen by a hash, so it is repeatable), otherwise with a non-answer.
    Usage and latency follow the planner's own estimates. Nothing here is a
    measurement; the dry run only checks that the benchmark works.
    """

    supports_reasoning_override = True

    def __init__(
        self,
        settings: Settings,
        references: Dict[str, str],
        clock: Any = None,
        correct_share: Optional[Dict[ModelTier, float]] = None,
    ) -> None:
        self.settings = settings
        #: Share of questions each tier answers (default MOCK_CORRECT_SHARE). A mechanism
        #: check may lower one tier's share; that is a stress setting, not a prediction.
        self.correct_share = dict(correct_share or MOCK_CORRECT_SHARE)
        self.references = references  # question text -> reference answer
        self.calls = 0
        #: Simulated clock (dry run): a mocked call "takes" its planned latency.
        self.clock = clock

    def reasoning_effort_supported(self, tier: ModelTier, effort: str) -> bool:
        return self.settings.get_model(tier).supports_reasoning_effort(effort)

    def output_allowance(self, tier: ModelTier, requested: Optional[int] = None) -> int:
        return min(requested or self.settings.generation.max_output_tokens, self.settings.output_cap(tier))

    def _question(self, prompt: str) -> Optional[str]:
        for question, reference in self.references.items():
            if question in prompt:
                return question
        return None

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
        self.calls += 1
        model = self.settings.get_model(tier)
        full = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        if json_mode:
            text = '{"complexity": "moderate", "risk": "low"}'
        elif node_type is NodeType.VERIFIER:
            text = "SCORE: 90\nREASON: MOCK verdict."
        else:
            question = self._question(full)
            digest = hashlib.sha256(f"{tier.value}|{question}".encode("utf-8")).digest()
            share = digest[0] / 255.0
            if question is not None and share < self.correct_share[tier]:
                text = f"MOCK ANSWER. {self.references[question]}\nCONFIDENCE: 90"
            else:
                text = "MOCK ANSWER. I am not sure about this.\nCONFIDENCE: 30"
        completion = estimate_tokens(text) + MOCK_REASONING_TOKENS[tier]
        usage = TokenUsage(prompt_tokens=estimate_tokens(full), completion_tokens=completion)
        latency_ms = model.estimate_latency_ms(completion)
        if self.clock is not None:
            self.clock.advance_ms(latency_ms)
        return NodeResult(
            node_id=node_id,
            node_type=node_type,
            status=NodeStatus.SUCCESS,
            output=text,
            model_id=model.model_id,
            usage=usage,
            cost_usd=model.estimate_cost(usage.prompt_tokens, usage.completion_tokens),
            latency_ms=latency_ms,
        )


# --------------------------------------------------------------------------- #
# Workloads and scenarios (frozen)
# --------------------------------------------------------------------------- #


def question_bank() -> Dict[str, CompetitiveQuery]:
    """Every question V3 may ask, by id: the fresh V2 set and the V3 sets."""
    from app.tracking.rubrics_fresh import FRESH_QUERIES
    from app.tracking.rubrics_v3 import ANALYTICAL_QUERIES, MODERATE_QUERIES, SIMPLE_QUERIES
    from app.tracking.rubrics_v3_pref import PREFERENCE_QUERIES

    bank: Dict[str, CompetitiveQuery] = {}
    for item in [*FRESH_QUERIES, *SIMPLE_QUERIES, *MODERATE_QUERIES, *ANALYTICAL_QUERIES, *PREFERENCE_QUERIES]:
        if item.id in bank:
            raise ValueError(f"duplicate question id {item.id}")
        bank[item.id] = item
    return bank


def _ids(prefix: str, first: int, last: int) -> List[str]:
    return [f"{prefix}{number:02d}" for number in range(first, last + 1)]


def _shuffled(ids: Sequence[str], salt: str) -> List[str]:
    items = list(ids)
    random.Random(f"{SEED}:{salt}").shuffle(items)
    return items


#: Questions whose first route starts on the medium model (low or medium risk), found by
#: running the estimator and planner offline (LLM tie-break off, no API call) over the whole
#: bank before any live call: results/v3/offline_routes.json and offline_routes_pref.json.
MEDIUM_START: Tuple[str, ...] = (
    "F08", "F09", "F10", "F13", "F14", "A16", "A18", "A19", "A21", "A45", "A49", "A56", "A58",
    "P20", "P28", "P29",
)

#: Document questions with a key fact that is not in the source text (as the marker
#: normalises it): a computed figure, a derived conclusion, or a judgement ("recommends Pro").
#: Found by results/v3/rubric_integrity.py before any live call. These questions are left out
#: of every V3 workload, like the flagged ones.
UNVERIFIED_QUESTIONS = frozenset(
    {"F13", "P19", "A01", "A07", "A11", "A25", "A31", "A57", "A60"}
    | {
        f"M{n:02d}"
        for n in (1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 29, 30, 33, 34, 35, 36, 37, 40)
    }
)
EXCLUDED_QUESTIONS = FLAGGED_QUESTIONS | UNVERIFIED_QUESTIONS


def _clean(ids: Iterable[str]) -> List[str]:
    return [qid for qid in ids if qid not in EXCLUDED_QUESTIONS]


@dataclass(frozen=True)
class Phase:
    name: str
    start: int
    end: int
    #: "warm_up" and "learning" are reported apart from "evaluation".
    role: str


@dataclass(frozen=True)
class ScenarioV3:
    key: str
    title: str
    question: str
    workload: Tuple[str, ...]
    phases: Tuple[Phase, ...]
    arms: Tuple[str, ...]
    faults: Tuple[Fault, ...] = ()
    latency_budget_ms: Optional[float] = None
    #: Arms that only answer the evaluation positions (they keep no state).
    evaluation_only: Tuple[str, ...] = ()
    optional: bool = False

    def phase_of(self, position: int) -> Phase:
        return next(phase for phase in self.phases if phase.start <= position < phase.end)

    def runs_for(self, arm: str, position: int) -> bool:
        if arm not in self.arms:
            return False
        return arm not in self.evaluation_only or self.phase_of(position).role == "evaluation"


def scenarios() -> List[ScenarioV3]:
    """The core experiments in the order they run (revision 2: about 340 runs). Frozen before
    any live call. Every workload leaves out flagged and unverified questions."""
    simple = _shuffled(_clean(_ids("S", 1, 60)), "simple")  # 58 questions
    medium_start = _clean(MEDIUM_START)  # 12 questions
    preference = _shuffled(_clean(_ids("P", 1, 60)), "preference")  # 59 questions
    stable = tuple(_clean(_ids("F", 1, 20)))  # 19 questions
    return [
        ScenarioV3(
            key="S1_stable",
            title="Stable workload, no injected fault",
            question="Does any arm change routes, cost or correctness when nothing is wrong?",
            workload=stable,
            phases=(Phase("stable", 0, len(stable), "evaluation"),),
            arms=(ARM_A, ARM_B, ARM_C),
        ),
        ScenarioV3(
            key="S2_S4_outage_recovery",
            title="Injected outage of the small model, then recovery",
            question=(
                "Does setting a failing model aside reduce failed calls and latency, and how fast "
                "does each arm return once the model works again? Does the outage leave any "
                "starting-model preference behind (it must not)?"
            ),
            workload=tuple(simple[:40]),
            phases=(
                Phase("warm_up", 0, 8, "warm_up"),
                Phase("outage", 8, 20, "evaluation"),
                Phase("recovery", 20, 40, "evaluation"),
            ),
            arms=(ARM_A, ARM_B, ARM_C),
            faults=(Fault("outage", ModelTier.SMALL, 8, 20),),
        ),
        ScenarioV3(
            key="S5_preference",
            title="Starting-model preferences from genuine observations only",
            question=(
                "Multi-part document questions that the estimator rates simple start on the small "
                "model. Without any injected fault or seeded history, does C learn to start them "
                "higher because the small model's first attempts keep being escalated, and what "
                "does that do to cost, latency and rubric correctness on 16 held-out questions, "
                "against A? If first attempts are rarely escalated, no preference should form."
            ),
            workload=tuple(preference[:56]),
            phases=(
                Phase("learning", 0, 40, "learning"),
                Phase("held_out", 40, 56, "evaluation"),
            ),
            arms=(ARM_A, ARM_C),
            evaluation_only=(ARM_A,),
        ),
        ScenarioV3(
            key="S3b_medium_slowdown",
            title="Injected slowdown of the medium model (real added latency) on questions that start there",
            question=(
                "Where a faster model exists below the slowed one, does latency correction step "
                "down to it within the 4 s budget, what does that cost in rubric correctness, and "
                "does routing return afterwards?"
            ),
            workload=tuple(
                _shuffled(medium_start, "s3b-1") + _shuffled(medium_start, "s3b-2") + _shuffled(medium_start, "s3b-3")
            ),
            phases=(
                Phase("warm_up", 0, 6, "warm_up"),
                Phase("slow", 6, 21, "evaluation"),
                Phase("after", 21, 36, "evaluation"),
            ),
            arms=(ARM_A, ARM_B),
            faults=(Fault("slowdown", ModelTier.MEDIUM, 6, 21, added_ms=3000.0),),
            latency_budget_ms=4000.0,
        ),
        ScenarioV3(
            key="S3_small_slowdown_check",
            title="Limitation check: injected slowdown of the small model, where nothing is cheaper",
            question=(
                "When the cheapest model is the slow one, can latency correction help at all? "
                "(Expected: no. The planner only moves down to cheaper models.)"
            ),
            workload=tuple(simple[40:52]),
            phases=(
                Phase("warm_up", 0, 2, "warm_up"),
                Phase("slow", 2, 10, "evaluation"),
                Phase("after", 10, 12, "evaluation"),
            ),
            arms=(ARM_A, ARM_B),
            faults=(Fault("slowdown", ModelTier.SMALL, 2, 10, added_ms=4000.0),),
            latency_budget_ms=4000.0,
        ),
        ScenarioV3(
            key="S1D_stable_exploration",
            title="Optional: stable workload under arm D (only if the core finishes within budget and time)",
            question="Does exploration alone change cost or correctness on the stable workload?",
            workload=stable,
            phases=(Phase("stable", 0, len(stable), "evaluation"),),
            arms=(ARM_D,),
            optional=True,
        ),
    ]


def arm_order(arms: Sequence[str], position: int) -> List[str]:
    """Rotate the arms by position, so each arm runs first, second, ... equally often."""
    shift = position % len(arms)
    return list(arms[shift:]) + list(arms[:shift])


def schedule(scenario: ScenarioV3) -> List[Tuple[int, str]]:
    """(position, arm) in the order the runs happen."""
    runs: List[Tuple[int, str]] = []
    for position in range(len(scenario.workload)):
        active = [arm for arm in scenario.arms if scenario.runs_for(arm, position)]
        runs.extend((position, arm) for arm in arm_order(active, position))
    return runs


def protocol_fingerprint(bank: Dict[str, CompetitiveQuery]) -> Dict[str, str]:
    """SHA-256 of what is frozen: workloads, faults, arms, rubrics and the rules here."""
    frozen = {
        "scenarios": [
            {
                **{k: v for k, v in asdict(scenario).items() if k != "faults"},
                "faults": [{**asdict(f), "tier": f.tier.value} for f in scenario.faults],
            }
            for scenario in scenarios()
        ],
        "arms": {key: asdict(arm) for key, arm in ARMS.items()},
        "cap_usd": SPEND_CAP_USD,
        "reserve_usd": PER_RUN_RESERVE_USD,
        "injected": [INJECTED_ERROR_KIND, INJECTED_ERROR_DELAY_MS],
        "seed": SEED,
        "flagged": sorted(FLAGGED_QUESTIONS),
        "unverified": sorted(UNVERIFIED_QUESTIONS),
        "canaries": [asdict(c) for c in CANARIES],
        "canary_every": CANARY_EVERY,
    }
    used = sorted({qid for scenario in scenarios() for qid in scenario.workload})
    return {
        "protocol": hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest(),
        "rubrics": rubric_fingerprint([bank[qid] for qid in used]),
        "harness_source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


# --------------------------------------------------------------------------- #
# Retrieval health
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Canary:
    """A known-answer retrieval: the passage holding ``expected`` must come back from ``source``."""

    query: str
    source: str
    expected: str


#: Three facts from three different built-in documents. Checked with the app's own retrieval
#: settings (top_k, minimum relevance), on the real retriever, without any model call.
CANARIES: Tuple[Canary, ...] = (
    Canary("How many requests per minute does the Pro plan allow?", "02_api_rate_limits.md", "600 requests per minute"),
    Canary("What monthly uptime does Acme Cloud commit to on the Pro plan?", "03_sla_and_support.md", "99.9%"),
    Canary("Within how many days can an annual plan be refunded in full?", "05_billing_and_refunds.md", "within 30 days"),
)
#: Canaries also run every this many query positions inside a scenario.
CANARY_EVERY = 10

#: The retriever methods the app reads through; every call to them is recorded.
_WATCHED_RETRIEVER_METHODS = frozenset({"retrieve", "best_relevance", "count", "count_in", "subject_terms"})


class RetrievalHealthStop(RuntimeError):
    """Retrieval is broken (an exception from the retriever, or a failed canary): stop and flag."""


class RetrievalMonitor:
    """Wraps the retriever. Records every read and re-raises every exception unchanged.

    The app catches retrieval errors (the executor's retrieval step and the estimator's
    probe) and carries on without documents. That is right for users, but in a benchmark it
    would turn a broken index into "the model got it wrong". This wrapper sees the error
    before the app swallows it, so the harness can stop.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: List[Dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name not in _WATCHED_RETRIEVER_METHODS or not callable(attr):
            return attr

        def watched(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            entry: Dict[str, Any] = {"method": name, "status": "ok", "exception": None}
            try:
                result = attr(*args, **kwargs)
            except Exception as exc:  # recorded, then raised exactly as before
                entry["status"] = "exception"
                entry["exception"] = f"{type(exc).__module__}.{type(exc).__name__}: {exc}"[:300]
                entry["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                self.calls.append(entry)
                raise
            entry["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            if name == "retrieve":
                entry["passages"] = len(result)
                entry["top_relevance"] = round(float(result[0].score), 3) if result else None
            elif name == "best_relevance":
                entry["top_relevance"] = round(float(result), 3)
            self.calls.append(entry)
            return result

        return watched

    def start_run(self) -> None:
        self.calls = []


def check_canaries(retriever: Any, settings: Settings, canaries: Sequence[Canary] = CANARIES) -> Dict[str, Any]:
    """Run every canary on the (unwrapped) retriever. ``ok`` only if each finds its passage."""
    results: List[Dict[str, Any]] = []
    for canary in canaries:
        entry: Dict[str, Any] = {"query": canary.query, "source": canary.source, "ok": False, "exception": None}
        try:
            documents = retriever.retrieve(
                canary.query, top_k=settings.rag.top_k, min_relevance=settings.rag.min_relevance
            )
        except Exception as exc:  # noqa: BLE001 - reported as a failed canary
            entry["exception"] = f"{type(exc).__module__}.{type(exc).__name__}: {exc}"[:300]
            results.append(entry)
            continue
        entry["passages"] = len(documents)
        entry["ok"] = any(
            canary.source in document.source and canary.expected.lower() in document.content.lower()
            for document in documents
        )
        results.append(entry)
    return {"ok": all(r["ok"] for r in results), "canaries": results}


def expects_documents(item: CompetitiveQuery) -> bool:
    """True when the rubric's answer comes from the built-in documents (its source is a file)."""
    return ".md" in item.source


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass
class RunV3:
    scenario: str
    position: int
    phase: str
    role: str
    arm: str
    order_slot: int
    question_id: str
    category: str
    mock: bool
    started_at: float
    wait_before_s: float
    answer: str = ""
    correct: bool = False
    answered: bool = False
    first_attempt_accepted: Optional[bool] = None
    accepted: bool = False
    escalations: int = 0
    fallbacks: int = 0
    routes: List[str] = field(default_factory=list)
    start_tier: Optional[str] = None
    final_tier: Optional[str] = None
    estimated: Dict[str, str] = field(default_factory=dict)
    risk: str = ""
    verifier_ran: bool = False
    feedback_on: bool = False
    feedback_influenced: bool = False
    feedback_kinds: List[str] = field(default_factory=list)
    feedback_reason: str = ""
    latency_ms: float = 0.0
    latency_budget_ms: Optional[float] = None
    over_latency_budget: bool = False
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_calls: int = 0
    failed_calls_injected: int = 0
    failed_calls_natural: int = 0
    natural_rate_limited: bool = False
    slowed_calls: int = 0
    policy_events: List[Dict[str, Any]] = field(default_factory=list)
    active_preferences: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    # Retrieval health (see RetrievalMonitor).
    #: The rubric's answer is in the built-in documents.
    expects_documents: bool = False
    #: The estimator decided to retrieve (``None`` when there was no response).
    retrieval_required: Optional[bool] = None
    retrieval_reason: str = ""
    #: A retrieval step ran in at least one attempt.
    retrieval_attempted: bool = False
    #: Most passages any retrieval step of this run passed on.
    passages_retrieved: int = 0
    top_relevance: Optional[float] = None
    #: Exceptions raised inside the retriever (the app catches them; this records them).
    retrieval_exceptions: List[str] = field(default_factory=list)
    #: "infrastructure_error" | "not_required" | "ok" | "no_relevant_passages"
    retrieval_status: str = ""
    #: No passage, no error, and the answer is not in the documents: a legitimate empty result.
    no_documents_expected: bool = False
    #: No passage and no error, but the answer IS in the documents: a retrieval miss, which
    #: triggers an immediate canary check to tell a miss from a broken index.
    document_question_without_passages: bool = False
    canary_after_miss: Optional[bool] = None
    #: ChromaDB segment-reader faults the retriever recovered from during this run (one
    #: client reopen and retry each; an unrecovered fault is an exception and stops the run).
    retrieval_recoveries: int = 0
    retrieval_calls: List[Dict[str, Any]] = field(default_factory=list)


def _retrieval_health(record: "RunV3", response: Optional[FinalResponse], calls: List[Dict[str, Any]]) -> None:
    """Fill the retrieval fields of a record from the response and the monitor's calls."""
    record.retrieval_calls = calls
    record.retrieval_exceptions = [c["exception"] for c in calls if c["status"] == "exception"]
    if response is not None:
        record.retrieval_required = bool(response.complexity.needs_retrieval)
        record.retrieval_reason = (response.complexity.retrieval_reason or "")[:200]
        retrieval_steps = [
            result
            for attempt in response.attempts
            for result in attempt.execution.node_results
            if result.node_type is NodeType.RETRIEVAL
        ]
        record.retrieval_attempted = bool(retrieval_steps)
        if retrieval_steps:
            record.passages_retrieved = max(len(result.documents) for result in retrieval_steps)
            scores = [d.score for result in retrieval_steps for d in result.documents]
            record.top_relevance = round(max(scores), 3) if scores else None
            failed = [r.error for r in retrieval_steps if r.status is NodeStatus.FAILED and r.error]
            for error in failed:  # a failure the monitor did not see (e.g. a custom store)
                if not any(error.endswith(e[-60:]) for e in record.retrieval_exceptions):
                    record.retrieval_exceptions.append(error[:300])
    if record.retrieval_exceptions:
        record.retrieval_status = "infrastructure_error"
    elif response is not None and not record.retrieval_required:
        record.retrieval_status = "not_required"
    elif record.passages_retrieved > 0:
        record.retrieval_status = "ok"
    else:
        record.retrieval_status = "no_relevant_passages"
    empty = not record.retrieval_exceptions and record.passages_retrieved == 0 and response is not None
    record.no_documents_expected = empty and not record.expects_documents
    record.document_question_without_passages = empty and record.expects_documents


def _verifier_ran(response: FinalResponse) -> bool:
    return any(
        result.node_type is NodeType.VERIFIER and result.status is NodeStatus.SUCCESS
        for attempt in response.attempts
        for result in attempt.execution.node_results
    )


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


class SpendCapReached(RuntimeError):
    pass


class RateLimitStop(RuntimeError):
    pass


class RunnerV3:
    """Runs the scenarios. One router and one optimizer per arm and scenario."""

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        settings: Optional[Settings] = None,
        mock: bool = False,
        cap_usd: float = SPEND_CAP_USD,
        spent_usd: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        pace: bool = True,
        on_record: Optional[Callable[[RunV3], None]] = None,
        on_progress: Optional[Callable[[str], None]] = None,
        clock: Any = None,
        gap_s: float = 5.0,
        canaries: Sequence[Canary] = CANARIES,
    ) -> None:
        """``clock`` (dry run only): a simulated clock with ``advance_ms``. Model calls,
        injected waits and a ``gap_s`` pause between runs (about the live pacing) then
        take simulated time, so time-based pauses behave as they would live."""
        from app.core.pipeline import NeuroRouter  # late: heavy import

        self._router_cls = NeuroRouter
        self.base = settings or get_settings()
        self.llm = llm
        #: The real retriever (canaries read it directly) and the recorded view the routers use.
        self.inner_retriever = retriever
        self.retriever = RetrievalMonitor(retriever)
        self.canaries = tuple(canaries)
        #: Every canary check: scenario, when, position, result.
        self.canary_log: List[Dict[str, Any]] = []
        self.mock = mock
        self.cap_usd = cap_usd
        self.spent_usd = spent_usd
        self.sleep = sleep
        self.pace = pace
        self.on_record = on_record
        self.on_progress = on_progress or (lambda text: None)
        self.bank = question_bank()
        self.clock = clock
        self.gap_s = gap_s
        if clock is not None:
            self.sleep = lambda seconds: clock.advance_ms(seconds * 1000.0)
        self.pacer = Pacer(
            self.base.get_model(ModelTier.LARGE).model_id,
            sleep=sleep if pace else (lambda seconds: None),
        )

    def _build(self, scenario: ScenarioV3, arm_key: str) -> Tuple[Any, FaultInjectingLLM, FeedbackOptimizer]:
        arm = ARMS[arm_key]
        settings = arm_settings(self.base, arm)
        wrapped = FaultInjectingLLM(self.llm, settings, scenario.faults, sleep=self.sleep)
        optimizer = make_optimizer(settings, arm, now=self.clock)
        router = self._router_cls(settings, llm=wrapped, retriever=self.retriever, feedback=optimizer)
        return router, wrapped, optimizer

    def _canary(self, scenario: ScenarioV3, when: str, position: Optional[int]) -> bool:
        result = check_canaries(self.inner_retriever, self.base, self.canaries)
        self.canary_log.append({"scenario": scenario.key, "when": when, "position": position, **result})
        return bool(result["ok"])

    def _stop_retrieval(self, scenario: ScenarioV3, why: str) -> None:
        raise RetrievalHealthStop(
            f"{scenario.key} stopped and flagged: {why}. Its records must not be read as results; "
            "retrieval in this process cannot be trusted until it restarts."
        )

    def run_scenario(self, scenario: ScenarioV3) -> List[RunV3]:
        built = {arm: self._build(scenario, arm) for arm in scenario.arms}
        seen_events: Dict[str, float] = {arm: 0.0 for arm in scenario.arms}
        records: List[RunV3] = []
        plan = schedule(scenario)
        if not self._canary(scenario, "before", None):
            self._stop_retrieval(scenario, "a known-answer retrieval canary failed before the first run")
        last_checked = 0
        for index, (position, arm_key) in enumerate(plan):
            if position - last_checked >= CANARY_EVERY:
                last_checked = position
                if not self._canary(scenario, "periodic", position):
                    self._stop_retrieval(scenario, f"a retrieval canary failed at position {position}")
            if self.spent_usd + PER_RUN_RESERVE_USD > self.cap_usd:
                raise SpendCapReached(
                    f"Stopped before {scenario.key} run {index + 1}/{len(plan)}: "
                    f"${self.spent_usd:.4f} spent, cap ${self.cap_usd:.2f}."
                )
            router, wrapped, optimizer = built[arm_key]
            waited = self.pacer.wait_for([self.base.get_model(t).model_id for t in TIER_ORDER])
            record = self._run_one(scenario, position, arm_key, router, wrapped, optimizer, waited, seen_events)
            if record.document_question_without_passages:
                # A document question came back empty without an error: a genuine miss, or an
                # index that silently returns nothing? The canary decides, before going on.
                record.canary_after_miss = self._canary(scenario, "after_miss", position)
            self.pacer.note_run(record.events)
            if self.clock is not None:
                self.clock.advance_ms(self.gap_s * 1000.0)
            self.spent_usd += record.cost_usd
            records.append(record)
            if self.on_record:
                self.on_record(record)
            self.on_progress(
                f"[{scenario.key} {index + 1}/{len(plan)}] pos {position} {record.phase} arm {arm_key} "
                f"{record.question_id}: {'correct' if record.correct else 'incorrect'}, "
                f"{record.latency_ms:,.0f} ms, ${record.cost_usd:.6f}, start {record.start_tier}, "
                f"kinds {record.feedback_kinds or '-'}, waited {waited:.0f} s, total ${self.spent_usd:.4f}"
            )
            if record.natural_rate_limited and not record.answered:
                raise RateLimitStop(
                    f"{scenario.key} position {position} arm {arm_key} produced no answer because the "
                    "provider's rate limit was reached. Stopped; nothing is retried."
                )
            if record.canary_after_miss is False:
                self._stop_retrieval(
                    scenario,
                    f"a document question returned no passage at position {position} and the canary then failed",
                )
            if record.retrieval_exceptions:
                self._stop_retrieval(
                    scenario,
                    f"the retriever raised an exception at position {position}, arm {arm_key}: "
                    f"{record.retrieval_exceptions[0][:160]}",
                )
        if not self._canary(scenario, "after", None):
            self._stop_retrieval(scenario, "a retrieval canary failed after the last run")
        return records

    def _run_one(
        self,
        scenario: ScenarioV3,
        position: int,
        arm_key: str,
        router: Any,
        wrapped: FaultInjectingLLM,
        optimizer: FeedbackOptimizer,
        waited: float,
        seen_events: Dict[str, float],
    ) -> RunV3:
        arm = ARMS[arm_key]
        item = self.bank[scenario.workload[position]]
        phase = scenario.phase_of(position)
        active = [a for a in scenario.arms if scenario.runs_for(a, position)]
        record = RunV3(
            scenario=scenario.key,
            position=position,
            phase=phase.name,
            role=phase.role,
            arm=arm_key,
            order_slot=arm_order(active, position).index(arm_key) + 1,
            question_id=item.id,
            category=item.category,
            mock=self.mock,
            started_at=self.clock() if self.clock is not None else time.time(),
            wait_before_s=round(waited, 2),
            feedback_on=arm.feedback,
            latency_budget_ms=scenario.latency_budget_ms,
        )
        request = QueryRequest(
            query=item.query,
            feedback_optimization=True if arm.feedback else None,
            budget=(
                BudgetConstraints(max_latency_ms=scenario.latency_budget_ms)
                if scenario.latency_budget_ms
                else None
            ),
        )
        record.expects_documents = expects_documents(item)
        recoveries_before = int(getattr(self.inner_retriever, "recoveries", 0) or 0)
        wrapped.start_run(position)
        self.retriever.start_run()
        tick = self.clock if self.clock is not None else time.perf_counter
        started = tick()
        try:
            if self.clock is not None:
                with use_clock(self.clock):
                    response = router.route(request)
            else:
                response = router.route(request)
        except Exception as exc:  # noqa: BLE001 - recorded as a failed run, never retried
            record.error = f"{type(exc).__name__}: {exc}"[:300]
            response = None
        record.latency_ms = (tick() - started) * 1000.0
        events = list(wrapped.events)
        record.events = events
        record.model_calls = len(events)
        record.cost_usd = sum(event["cost_usd"] or 0.0 for event in events)
        record.prompt_tokens = sum(event["prompt_tokens"] or 0 for event in events)
        record.completion_tokens = sum(event["completion_tokens"] or 0 for event in events)
        record.failed_calls_injected = sum(
            1 for e in events if e["injected"] == "outage" and e["status"] == "failed"
        )
        record.failed_calls_natural = sum(
            1 for e in events if e["injected"] != "outage" and e["status"] == "failed"
        )
        record.natural_rate_limited = any(e["natural_rate_limit"] for e in events)
        record.slowed_calls = sum(1 for e in events if e["injected"] == "slowdown")
        budget = scenario.latency_budget_ms or self.base.budget.max_latency_ms
        record.over_latency_budget = record.latency_ms > budget
        if response is not None:
            metrics = RequestMetrics.from_response(response)
            mark = evaluate(response.answer if metrics.answered else None, item.rubric)
            record.answer = response.answer
            record.answered = mark.answered
            record.correct = mark.correct
            record.first_attempt_accepted = metrics.first_attempt_accepted
            record.accepted = metrics.accepted
            record.escalations = metrics.escalations
            record.fallbacks = metrics.fallbacks
            record.routes = list(metrics.routes)
            record.start_tier = metrics.start_tier.value if metrics.start_tier else None
            record.final_tier = metrics.final_tier.value if metrics.final_tier else None
            record.estimated = {
                "complexity": metrics.complexity_level.value,
                "category": metrics.category,
                "risk": metrics.risk.value,
            }
            record.risk = metrics.risk.value
            record.verifier_ran = _verifier_ran(response)
            if response.feedback is not None:
                record.feedback_influenced = response.feedback.influenced
                record.feedback_kinds = list(response.feedback.kinds)
                record.feedback_reason = response.feedback.reason[:400]
        state = optimizer.snapshot()
        new_events = [event for event in reversed(state.events) if event.at > seen_events[arm_key]]
        if new_events:
            seen_events[arm_key] = max(event.at for event in new_events)
        record.policy_events = [event.model_dump(mode="json") for event in new_events]
        record.active_preferences = [p.model_dump(mode="json") for p in state.preferences]
        _retrieval_health(record, response, list(self.retriever.calls))
        record.retrieval_recoveries = int(getattr(self.inner_retriever, "recoveries", 0) or 0) - recoveries_before
        return record


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


def _p95(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))]


def summarise(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"runs": 0}
    latencies = [r["latency_ms"] for r in records]
    first = [r["first_attempt_accepted"] for r in records if r["first_attempt_accepted"] is not None]
    kinds: Dict[str, int] = {}
    for r in records:
        for kind in r["feedback_kinds"]:
            kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "runs": n,
        "correct": sum(r["correct"] for r in records),
        "correct_pct": round(100.0 * sum(r["correct"] for r in records) / n, 1),
        "answered": sum(r["answered"] for r in records),
        "first_attempt_accepted_pct": round(100.0 * sum(first) / len(first), 1) if first else None,
        "final_accepted_pct": round(100.0 * sum(r["accepted"] for r in records) / n, 1),
        "escalation_rate_pct": round(100.0 * sum(1 for r in records if r["escalations"]) / n, 1),
        "fallbacks": sum(r["fallbacks"] for r in records),
        "tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in records),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "median_latency_ms": round(statistics.median(latencies), 1),
        "p95_latency_ms": round(_p95(latencies) or 0.0, 1),
        "model_calls": sum(r["model_calls"] for r in records),
        "failed_calls_injected": sum(r["failed_calls_injected"] for r in records),
        "failed_calls_natural": sum(r["failed_calls_natural"] for r in records),
        "natural_rate_limited_runs": sum(1 for r in records if r["natural_rate_limited"]),
        "over_latency_budget": sum(1 for r in records if r["over_latency_budget"]),
        "feedback_influenced": sum(1 for r in records if r["feedback_influenced"]),
        "adjustments_by_kind": kinds,
        "high_risk_runs": sum(1 for r in records if r["risk"] == "high"),
        "high_risk_without_verifier": sum(
            1 for r in records if r["risk"] == "high" and not r["verifier_ran"]
        ),
        "errors": sum(1 for r in records if r["error"]),
        "retrieval": {
            "required": sum(1 for r in records if r.get("retrieval_required")),
            "attempted": sum(1 for r in records if r.get("retrieval_attempted")),
            "with_passages": sum(1 for r in records if r.get("passages_retrieved", 0) > 0),
            "infrastructure_errors": sum(1 for r in records if r.get("retrieval_exceptions")),
            "recovered_faults": sum(r.get("retrieval_recoveries", 0) for r in records),
            "general_questions_without_documents": sum(1 for r in records if r.get("no_documents_expected")),
            "document_questions_without_passages": sum(
                1 for r in records if r.get("document_question_without_passages")
            ),
        },
    }


def paired(records: Sequence[Dict[str, Any]], arm: str, reference: str, metric: str) -> Dict[str, Any]:
    """Arm minus reference on the same question and position, with a bootstrap 95% interval."""
    by_key = {(r["position"], r["arm"]): r for r in records}
    diffs = []
    for (position, a), record in by_key.items():
        if a != arm or (position, reference) not in by_key:
            continue
        other = by_key[(position, reference)]
        diffs.append(float(record[metric]) - float(other[metric]))
    if not diffs:
        return {"pairs": 0}
    rng = random.Random(f"{SEED}:{arm}:{reference}:{metric}")
    means = sorted(
        statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(2000)
    )
    return {
        "pairs": len(diffs),
        "mean_diff": round(statistics.fmean(diffs), 6),
        "ci95": [round(means[49], 6), round(means[1949], 6)],
        "note": "descriptive; small samples, no claim of significance",
    }


def recovery(records: Sequence[Dict[str, Any]], scenario: ScenarioV3, arm: str) -> Dict[str, Any]:
    """Queries and seconds from the end of the fault until the arm's routing is back to normal.

    "Back" means the first route is no longer changed by feedback for three
    of the arm's queries in a row (for arm A, which never changes routes:
    no fallback for three in a row).
    """
    if not scenario.faults:
        return {}
    end = max(fault.end for fault in scenario.faults)
    rows = sorted((r for r in records if r["arm"] == arm and r["position"] >= end), key=lambda r: r["position"])
    if not rows:
        return {"recovered": None}
    fault_end_at = rows[0]["started_at"]
    streak = 0
    for index, row in enumerate(rows):
        normal = (not row["feedback_influenced"]) and row["fallbacks"] == 0
        streak = streak + 1 if normal else 0
        if streak == 3:
            first = rows[index - 2]
            return {
                "recovered": True,
                "queries_after_fault": first["position"] - end,
                "seconds_after_fault": round(first["started_at"] - fault_end_at, 1),
            }
    return {"recovered": False, "queries_observed": len(rows)}


def analyse(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for scenario in scenarios():
        rows = [r for r in records if r["scenario"] == scenario.key]
        if not rows:
            continue
        entry: Dict[str, Any] = {"title": scenario.title, "arms": {}, "phases": {}, "paired": {}}
        for arm in scenario.arms:
            mine = [r for r in rows if r["arm"] == arm]
            entry["arms"][arm] = {
                "all": summarise(mine),
                "evaluation": summarise([r for r in mine if r["role"] == "evaluation"]),
                "evaluation_without_flagged": summarise(
                    [r for r in mine if r["role"] == "evaluation" and r["question_id"] not in FLAGGED_QUESTIONS]
                ),
                "policy_events": [
                    {k: e.get(k) for k in ("kind", "subject", "from_tier", "to_tier", "samples", "reason")}
                    | {"position": r["position"]}
                    for r in mine
                    for e in r["policy_events"]
                ],
                "recovery": recovery(mine, scenario, arm),
                "safety_rejections": sum(
                    1 for r in mine for e in r["policy_events"] if e.get("kind") == EVENT_SAFETY_REJECTED
                ),
                "start_preferences_formed": sum(
                    1 for r in mine for e in r["policy_events"] if e.get("kind") == "preference_started"
                ),
            }
        for phase in scenario.phases:
            entry["phases"][phase.name] = {
                arm: summarise([r for r in rows if r["arm"] == arm and r["phase"] == phase.name])
                for arm in scenario.arms
            }
        reference = ARM_A if ARM_A in scenario.arms else None
        if reference:
            evaluation = [r for r in rows if r["role"] == "evaluation"]
            for arm in scenario.arms:
                if arm == reference:
                    continue
                entry["paired"][f"{arm}-{reference}"] = {
                    metric: paired(evaluation, arm, reference, metric)
                    for metric in ("cost_usd", "latency_ms", "correct")
                }
        result[scenario.key] = entry
    return result


# --------------------------------------------------------------------------- #
# Plan and estimates
# --------------------------------------------------------------------------- #

#: Per-run averages from V2's live NeuroRoute runs (results/v2/raw_runs.jsonl),
#: by the kind of question. Used only for the estimate, never as results.
V2_PER_RUN = {
    "simple_factual": {"tokens": 167, "cost": 0.00003, "seconds": 0.8, "calls": 1.0},
    "document": {"tokens": 591, "cost": 0.00011, "seconds": 0.8, "calls": 1.0},
    "moderate_reasoning": {"tokens": 812, "cost": 0.00036, "seconds": 1.5, "calls": 1.2},
    "complex_reasoning": {"tokens": 2622, "cost": 0.00328, "seconds": 4.0, "calls": 2.0},
    "high_risk": {"tokens": 1573, "cost": 0.00251, "seconds": 2.6, "calls": 2.0},
    "calculator": {"tokens": 225, "cost": 0.00005, "seconds": 0.8, "calls": 1.0},
    "unsupported": {"tokens": 606, "cost": 0.00011, "seconds": 0.8, "calls": 1.0},
}
#: Worst case a run may spend: the per-query cost budget, which the engine enforces.
WORST_RUN_COST = PER_RUN_RESERVE_USD


def estimate(bank: Dict[str, CompetitiveQuery]) -> Dict[str, Any]:
    """Expected and worst-case calls, tokens, cost and time for every scenario."""
    out: Dict[str, Any] = {}
    for scenario in scenarios():
        runs = schedule(scenario)
        expected = {"runs": len(runs), "model_calls": 0.0, "tokens": 0.0, "cost_usd": 0.0, "seconds": 0.0}
        large_runs = 0
        for position, _arm in runs:
            item = bank[scenario.workload[position]]
            base = V2_PER_RUN.get(item.category, V2_PER_RUN["moderate_reasoning"])
            factor = 1.0
            # An outage adds a failed call and a fallback on a bigger model (about 3x cost).
            if any(f.kind == "outage" and f.start <= position < f.end for f in scenario.faults):
                expected["model_calls"] += 1
                expected["seconds"] += INJECTED_ERROR_DELAY_MS / 1000.0
                factor = 3.0
            for fault in scenario.faults:
                if fault.kind == "slowdown" and fault.start <= position < fault.end:
                    expected["seconds"] += fault.added_ms / 1000.0
            expected["model_calls"] += base["calls"]
            expected["tokens"] += base["tokens"]
            expected["cost_usd"] += base["cost"] * factor
            expected["seconds"] += base["seconds"] + 2.0  # + the 2 s gap between runs
            if item.category in ("complex_reasoning", "high_risk"):
                large_runs += 1
        expected["seconds"] += large_runs * 60.0  # the large model's 62 s pacing gap
        out[scenario.key] = {
            **{k: round(v, 5 if k == "cost_usd" else 0) for k, v in expected.items()},
            "worst_case_cost_usd": round(len(runs) * WORST_RUN_COST, 2),
            "optional": scenario.optional,
        }
    required = [v for v in out.values() if not v["optional"]]
    out["total_required"] = {
        key: round(sum(v[key] for v in required), 5 if key == "cost_usd" else 0)
        for key in ("runs", "model_calls", "tokens", "cost_usd", "seconds")
    }
    return out


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #


def _append(path: Path, record: RunV3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), default=str) + "\n")


def load_records(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


#: Mechanism check only: the mocked small model answers 35% of questions (first attempts
#: escalated about 65% of the time), to see that the harness detects, logs and evaluates a
#: preference when one does form. Not a prediction of the real small model.
S5_MECHANISM_SHARE = {ModelTier.SMALL: 0.35, ModelTier.MEDIUM: 0.90, ModelTier.LARGE: 0.95}


def dry_run(
    directory: Path = DRY_RUN_DIR,
    include_optional: bool = True,
    only: Optional[Sequence[str]] = None,
    correct_share: Optional[Dict[ModelTier, float]] = None,
) -> Dict[str, Any]:
    """Every scheduled run with the mocked model. No API call, no pacing waits."""
    import os

    from app.components.retriever import Retriever

    if os.environ.get("NEUROROUTE_V3_ALLOW_LIVE"):
        raise RuntimeError("The dry run refuses to start with NEUROROUTE_V3_ALLOW_LIVE set.")
    settings = get_settings()
    bank = question_bank()
    references = {item.query: item.rubric.reference for item in bank.values()}
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "runs.jsonl"
    if raw.exists():
        raw.unlink()
    from app.tracking.feedback_sim import SimClock

    clock = SimClock()
    clock.advance_ms(1_000_000.0)  # start well after zero, like a wall clock
    runner = RunnerV3(
        MockLLM(settings, references, clock=clock, correct_share=correct_share),
        Retriever(settings=settings),
        settings=settings,
        mock=True,
        pace=False,
        on_record=lambda record: _append(raw, record),
        clock=clock,
    )
    stopped = None
    flagged: List[Dict[str, Any]] = []
    for scenario in scenarios():
        if scenario.optional and not include_optional:
            continue
        if only is not None and scenario.key not in only:
            continue
        try:
            runner.run_scenario(scenario)
        except (SpendCapReached, RateLimitStop) as exc:
            stopped = str(exc)
            break
        except RetrievalHealthStop as exc:
            stopped = str(exc)
            flagged.append({"scenario": scenario.key, "flag": "retrieval_degraded", "message": str(exc)})
            break
    records = load_records(raw)
    report = {
        "MOCK": "Dry run with a mocked model: no answer, mark, token count, cost or latency here is a measurement.",
        "mock_correct_share": {tier.value: share for tier, share in (correct_share or MOCK_CORRECT_SHARE).items()},
        "fingerprints": protocol_fingerprint(bank),
        "stopped": stopped,
        "flagged_scenarios": flagged,
        "canary_checks": len(runner.canary_log),
        "canary_failures": [c for c in runner.canary_log if not c["ok"]],
        "mock_spend_usd": round(runner.spent_usd, 6),
        "analysis": analyse(records),
    }
    (directory / "canaries.json").write_text(json.dumps(runner.canary_log, indent=1), encoding="utf-8")
    (directory / "dry_run_summary.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def live_run(directory: Path = V3_DIR, include_optional: bool = False) -> Dict[str, Any]:  # pragma: no cover
    """The live experiment. Refuses to start unless explicitly allowed (after approval)."""
    import os

    from app.components.models import LLMClient
    from app.components.retriever import Retriever

    if os.environ.get("NEUROROUTE_V3_ALLOW_LIVE") != "yes":
        raise RuntimeError(
            "Live V3 is locked. It runs only after the owner's approval, with "
            "NEUROROUTE_V3_ALLOW_LIVE=yes set for that one command."
        )
    settings = get_settings()
    bank = question_bank()
    raw = directory / "runs.jsonl"
    done = load_records(raw)
    finished = {r["scenario"] for r in done}
    spent = sum(r["cost_usd"] for r in done)
    runner = RunnerV3(
        LLMClient(settings),
        Retriever(settings=settings),
        settings=settings,
        spent_usd=spent,
        on_record=lambda record: _append(raw, record),
        on_progress=lambda text: print(text, flush=True),
    )
    stopped = None
    flagged: List[Dict[str, Any]] = []
    for scenario in scenarios():
        if scenario.key in finished or (scenario.optional and not include_optional):
            continue  # a started scenario is never re-run here (see PROTOCOL.md)
        try:
            runner.run_scenario(scenario)
        except (SpendCapReached, RateLimitStop) as exc:
            stopped = str(exc)
            break
        except RetrievalHealthStop as exc:
            stopped = str(exc)
            flagged.append({"scenario": scenario.key, "flag": "retrieval_degraded", "message": str(exc)})
            break
    records = load_records(raw)
    with (directory / "canaries.jsonl").open("a", encoding="utf-8") as handle:
        for check in runner.canary_log:
            handle.write(json.dumps(check) + "\n")
    if flagged:
        with (directory / "flagged_scenarios.jsonl").open("a", encoding="utf-8") as handle:
            for flag in flagged:
                handle.write(json.dumps(flag) + "\n")
    report = {"fingerprints": protocol_fingerprint(bank), "stopped": stopped, "flagged_scenarios": flagged,
              "spent_usd": round(runner.spent_usd, 6), "analysis": analyse(records)}
    (directory / "summary.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument(
        "--dry-run-s5-mechanism", action="store_true",
        help="S5 only, mocked small model answering 35%% (a mechanism check, not a prediction)",
    )
    group.add_argument("--run", action="store_true")
    parser.add_argument("--optional", action="store_true", help="include the optional arm-D stable run")
    args = parser.parse_args(argv)
    bank = question_bank()
    if args.plan:
        print(json.dumps({"fingerprints": protocol_fingerprint(bank), "estimate": estimate(bank)}, indent=1))
        return 0
    if args.dry_run_s5_mechanism:
        report = dry_run(V3_DIR / "dry_run_s5_mechanism", only=("S5_preference",), correct_share=S5_MECHANISM_SHARE)
        print(json.dumps({k: v for k, v in report.items() if k != "analysis"}, indent=1))
        return 0
    if args.dry_run:
        report = dry_run()
        print(json.dumps({k: v for k, v in report.items() if k != "analysis"}, indent=1))
        return 0
    report = live_run(include_optional=args.optional)  # pragma: no cover
    print(json.dumps({k: v for k, v in report.items() if k != "analysis"}, indent=1))  # pragma: no cover
    return 0  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
