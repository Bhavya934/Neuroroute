"""Competitive benchmark, second version (V2).

Four approaches answer two sets of questions, and every run keeps a full trace:

* ``always_small``    - the small model alone.
* ``always_large``    - the large model alone, no retrieval.
* ``fixed_large_rag`` - retrieval + the large model for every question.
* ``neuroroute``      - the adaptive router.

The two sets are the original 20 questions (``app/tracking/rubrics.py``, for a
direct comparison with the V1 run) and 20 new ones
(``app/tracking/rubrics_fresh.py``) that no version of the router was
developed against.

This module builds on ``app/tracking/competitive.py`` and changes nothing in
it, so the V1 results can still be rebuilt. A run is measured by exactly the
same code as in V1 (``CompetitiveRunner.run_one``); what is new is around it:

* a fourth approach and an order rotation over all 24 orders;
* waiting that follows the provider's rate limits, recorded per run and never
  part of a latency;
* a probe that times what the engine does (model calls, embeddings, retrieval,
  the risk check, route planning) from outside, without changing behaviour;
* the complete response of every run, saved as it goes.

    python -m app.tracking.competitive_v2 --plan       # no API call
    python -m app.tracking.competitive_v2 --run        # live run, saves to results/v2
    python -m app.tracking.competitive_v2 --run --resume
    python -m app.tracking.competitive_v2 --report     # rebuild tables and report

Rules fixed before the run (also written into the report):

* one run per approach per question, in the scheduled order; no run is repeated;
* a failed run stays in the results and counts as not answered and incorrect;
* a call that ends in a rate-limit error after the SDK's own bounded retries is
  recorded as it happened. If such a run produced no answer, the benchmark
  stops there and reports it instead of trying again.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import Field

from app.config import PROJECT_ROOT, TIER_ORDER, ModelTier, Settings
from app.models.schemas import NeuroRouteModel
from app.tracking.competitive import (
    ALWAYS_SMALL,
    FIXED_LARGE_RAG,
    NEUROROUTE,
    CompetitiveRunner,
    RunRecord,
)
from app.tracking.rubrics import COMPETITIVE_QUERIES, CompetitiveQuery, rubric_fingerprint
from app.utils.helpers import utc_now

V2_DIR: Path = PROJECT_ROOT / "results" / "v2"
RAW_RUNS = "raw_runs.jsonl"
RAW_JSON = "benchmark_v2.json"

ALWAYS_LARGE = "always_large"
APPROACHES_V2: Tuple[str, ...] = (ALWAYS_SMALL, ALWAYS_LARGE, FIXED_LARGE_RAG, NEUROROUTE)
BASELINES_V2: Tuple[str, ...] = (ALWAYS_SMALL, ALWAYS_LARGE, FIXED_LARGE_RAG)
LABELS_V2: Dict[str, str] = {
    ALWAYS_SMALL: "Always-small",
    ALWAYS_LARGE: "Always-large, no RAG",
    FIXED_LARGE_RAG: "Fixed large + RAG",
    NEUROROUTE: "NeuroRoute V2",
}
DESCRIPTIONS_V2: Dict[str, str] = {
    ALWAYS_SMALL: "Small model alone for every question: no retrieval, no tool, no verifier.",
    ALWAYS_LARGE: "Large model alone for every question: no retrieval, no tool, no verifier.",
    FIXED_LARGE_RAG: "Retrieval + the large model for every question: no tool, no verifier.",
    NEUROROUTE: "Adaptive: estimates each question, then picks model, retrieval, tool and verifier.",
}

ORIGINAL = "original"
FRESH = "fresh"
SET_TITLES: Dict[str, str] = {
    ORIGINAL: "Original 20 questions (the V1 set)",
    FRESH: "Fresh 20 questions (unseen)",
}


def rotation_orders() -> List[Tuple[str, ...]]:
    """All 24 orders of the four approaches, arranged as six Latin squares.

    Every block of four consecutive questions puts each approach in each
    position exactly once, so any 20 questions give each approach each
    position five times.
    """
    first, rest = APPROACHES_V2[0], APPROACHES_V2[1:]
    orders: List[Tuple[str, ...]] = []
    for tail in itertools.permutations(rest):
        base = (first, *tail)
        orders.extend(base[shift:] + base[:shift] for shift in range(len(base)))
    return orders


ORDERS_V2: List[Tuple[str, ...]] = rotation_orders()


def default_question_sets() -> Dict[str, List[CompetitiveQuery]]:
    """The original set, then the fresh one."""
    from app.tracking.rubrics_fresh import FRESH_QUERIES  # late: the file is optional in tests

    return {ORIGINAL: list(COMPETITIVE_QUERIES), FRESH: list(FRESH_QUERIES)}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


class RunRecordV2(RunRecord):
    """One approach answering one question, with everything observed on the way."""

    question_set: str = ""
    #: Seconds the benchmark waited before this run for the provider's rate
    #: limits. Deliberate, the same rule for every approach, in no latency.
    wait_before_s: float = 0.0
    #: Timed events seen during the run: model calls (with the provider's own
    #: token and timing report), embeddings, retrieval, the risk check and
    #: the router's planning steps. ``at_ms`` is the offset from the run's start.
    events: List[Dict[str, Any]] = Field(default_factory=list)
    #: NeuroRoute: the complete response (estimate, every attempt, decisions).
    #: Fixed approaches: the graph and its execution.
    trace: Dict[str, Any] = Field(default_factory=dict)
    #: A model call in this run ended in a rate-limit error after the SDK's retries.
    rate_limited: bool = False


class BenchmarkV2(NeuroRouteModel):
    """Everything a V2 run produced. Saved as results/v2/benchmark_v2.json."""

    generated_at: datetime = Field(default_factory=utc_now)
    live: bool = False
    models: Dict[str, str] = Field(default_factory=dict)
    prices_per_million: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    approaches: Dict[str, str] = Field(default_factory=lambda: dict(DESCRIPTIONS_V2))
    settings: Dict[str, Any] = Field(default_factory=dict)
    environment: Dict[str, str] = Field(default_factory=dict)
    question_sets: Dict[str, List[CompetitiveQuery]] = Field(default_factory=dict)
    #: set -> SHA-256 of its questions and rubrics.
    rubric_fingerprints: Dict[str, str] = Field(default_factory=dict)
    order_policy: str = (
        "Question i (counted across both sets) runs the four approaches in order i mod 24 of "
        "24 orders arranged as six Latin squares."
    )
    pacing: Dict[str, Any] = Field(default_factory=dict)
    #: Wall-clock seconds of the run(s), waiting included.
    duration_s: float = 0.0
    #: Of which: deliberate waiting between runs.
    waited_s: float = 0.0
    #: Sum of the measured latencies of all runs.
    inference_s: float = 0.0
    #: Why the run ended before the schedule did, if it did.
    stopped_early: Optional[str] = None
    provider_limits: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    records: List[RunRecordV2] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Probe: observes the engine, changes nothing
# --------------------------------------------------------------------------- #


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _provider_usage(response: Any) -> Optional[Dict[str, Any]]:
    """The provider's own usage report: tokens, reasoning tokens and timings, as sent."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    dump = getattr(usage, "model_dump", None)
    try:
        data = dump() if callable(dump) else dict(vars(usage))
        return _json_safe(data)
    except Exception:  # an unusual reply must not disturb the run
        return None


class Probe:
    """Times what the engine does during a run, from outside.

    Each wrapped method calls the original with the same arguments and
    returns its result unchanged; only a timed event is noted on the side.
    """

    def __init__(self, router: Any) -> None:
        self.events: List[Dict[str, Any]] = []
        self.last_response: Any = None
        self.last_execution: Optional[Tuple[Any, Any]] = None
        self._started = time.perf_counter()
        self._local = threading.local()
        self._wrap_llm(router.llm)
        self._wrap_retriever(router.retriever)
        self._wrap_router(router)

    def start_run(self) -> None:
        self.events = []
        self.last_response = None
        self.last_execution = None
        self._started = time.perf_counter()

    def _add(self, kind: str, started: float, **fields: Any) -> None:
        self.events.append(
            {
                "kind": kind,
                "at_ms": round((started - self._started) * 1000.0, 1),
                "ms": round((time.perf_counter() - started) * 1000.0, 3),
                **fields,
            }
        )

    def _timed(self, target: Any, name: str, kind: str, describe: Callable[..., Dict[str, Any]]) -> None:
        original = getattr(target, name, None)
        if not callable(original):
            return

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            result = original(*args, **kwargs)
            try:
                fields = describe(result, *args, **kwargs)
            except Exception:
                fields = {}
            self._add(kind, started, **fields)
            return result

        setattr(target, name, wrapper)

    # ------------------------------------------------------------------ #

    def _wrap_llm(self, llm: Any) -> None:
        local = self._local
        original_generate = llm.generate
        original_create = getattr(llm, "_create", None)

        if callable(original_create):

            def create(client: Any, params: Dict[str, Any], model: Any, reasoning_effort: Any = None) -> Any:
                response = original_create(client, params, model, reasoning_effort)
                local.provider_usage = _provider_usage(response)
                return response

            llm._create = create

        def generate(tier: ModelTier, prompt: str, *args: Any, **kwargs: Any) -> Any:
            local.provider_usage = None
            started = time.perf_counter()
            result = original_generate(tier, prompt, *args, **kwargs)
            headers: Dict[str, str] = {}
            read = getattr(llm, "_headers", None)
            if callable(read):
                try:
                    headers = dict(read())
                except Exception:
                    headers = {}
            self._add(
                "model_call",
                started,
                node_id=result.node_id,
                node_type=result.node_type.value,
                tier=tier.value,
                model_id=result.model_id,
                status=result.status.value,
                error_kind=result.error_kind,
                error=result.error,
                engine_latency_ms=round(result.latency_ms, 1),
                http_attempts=result.http_attempts,
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                cost_usd=result.cost_usd,
                finish_reason=result.finish_reason,
                incomplete=result.incomplete,
                output_allowance=result.output_allowance,
                reasoning_effort_override=kwargs.get("reasoning_effort"),
                provider_usage=getattr(local, "provider_usage", None),
                headers=headers,
            )
            return result

        llm.generate = generate

    def _wrap_retriever(self, retriever: Any) -> None:
        original_embed = getattr(retriever, "_embed_query", None)
        if callable(original_embed):

            def embed_query(query: str) -> Any:
                cached = query in getattr(retriever, "_query_cache", {})
                started = time.perf_counter()
                result = original_embed(query)
                self._add("embedding", started, cached=cached)
                return result

            retriever._embed_query = embed_query

        self._timed(
            retriever,
            "retrieve",
            "retrieval",
            lambda documents, *args, **kwargs: {
                "passages": len(documents),
                "best_score": max((d.score for d in documents), default=None),
                "top_k": kwargs.get("top_k", args[1] if len(args) > 1 else None),
                "min_relevance": kwargs.get("min_relevance"),
            },
        )
        self._timed(retriever, "best_relevance", "kb_probe", lambda score, *a, **k: {"score": score})

    def _wrap_router(self, router: Any) -> None:
        risk = getattr(getattr(router, "estimator", None), "risk", None)
        if risk is not None:
            self._timed(
                risk,
                "assess",
                "risk_check",
                lambda found, *a, **k: {
                    "level": getattr(found.level, "value", str(found.level)),
                    "method": getattr(found, "method", None),
                    "domain": getattr(found, "domain", None),
                    "unclear": getattr(found, "unclear", None),
                    "probability": getattr(found, "probability", None),
                    "margin": getattr(found, "margin", None),
                },
            )
        self._timed(
            getattr(router, "estimator", None), "estimate", "estimate",
            lambda found, *a, **k: {"estimator": found.estimator},
        )  # fmt: skip
        self._timed(
            getattr(router, "generator", None), "generate", "graph_generation",
            lambda graph, *a, **k: {"route": graph.route_name, "attempt": graph.attempt},
        )  # fmt: skip
        self._timed(
            getattr(router, "checker", None), "check", "confidence_check",
            lambda score, *a, **k: {"overall": score.overall, "passed": score.passed},
        )  # fmt: skip
        self._timed(
            getattr(router, "escalator", None), "decide", "escalation_decision",
            lambda decision, *a, **k: {"action": decision.action.value},
        )  # fmt: skip

        original_route = router.route

        def route(request: Any) -> Any:
            response = original_route(request)
            self.last_response = response
            return response

        router.route = route

        original_execute = router.executor.execute

        def execute(graph: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_execute(graph, request, *args, **kwargs)
            self.last_execution = (graph, result)
            return result

        router.executor.execute = execute


# --------------------------------------------------------------------------- #
# Pacing: wait for the provider's rate limits between runs
# --------------------------------------------------------------------------- #

_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_duration(text: Optional[str]) -> Optional[float]:
    """Seconds in a header such as "7.66s", "2m59.56s", "120ms" or "1h2m3s"."""
    if not text:
        return None
    parts = _DURATION_PART.findall(text.strip().lower())
    if not parts:
        try:
            return float(text)
        except ValueError:
            return None
    scale = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(number) * scale[unit] for number, unit in parts)


class Pacer:
    """Decides how long to wait before a run. The same rule for every approach.

    Before a run, wait until every model the run may call has its per-minute
    token allowance back (the provider says how long that takes in the
    ``x-ratelimit-reset-tokens`` header of the model's last response). The
    large model also gets a fixed gap since its last use, because this
    account may ask it for only 1,000 output tokens per minute and no header
    reports that allowance.
    """

    def __init__(
        self,
        large_model_id: str,
        large_gap_s: float = 62.0,
        min_gap_s: float = 2.0,
        margin_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.large_model_id = large_model_id
        self.large_gap_s = large_gap_s
        self.min_gap_s = min_gap_s
        self.margin_s = margin_s
        self._clock = clock
        self._sleep = sleep
        #: model ID -> earliest time a new run may call it.
        self.ready_at: Dict[str, float] = {}
        self._last_run_end: Optional[float] = None

    def note_run(self, events: Iterable[Dict[str, Any]]) -> None:
        """Take in the model calls of the run that just ended."""
        now = self._clock()
        self._last_run_end = now
        for event in events:
            if event.get("kind") != "model_call" or not event.get("model_id"):
                continue
            model_id = event["model_id"]
            reset = parse_duration((event.get("headers") or {}).get("x-ratelimit-reset-tokens"))
            ready = now + (reset + self.margin_s if reset is not None else 0.0)
            if model_id == self.large_model_id:
                ready = max(ready, now + self.large_gap_s)
            self.ready_at[model_id] = max(self.ready_at.get(model_id, 0.0), ready)

    def wait_for(self, model_ids: Sequence[str]) -> float:
        """Sleep until the models are ready. Returns the seconds waited."""
        now = self._clock()
        target = max([self.ready_at.get(model_id, 0.0) for model_id in model_ids] + [0.0])
        if self._last_run_end is not None:
            target = max(target, self._last_run_end + self.min_gap_s)
        wait = max(0.0, target - now)
        if wait > 0:
            self._sleep(wait)
        return wait

    def describe(self) -> Dict[str, Any]:
        return {
            "rule": (
                "Before each run: wait until every model the run may call has its per-minute "
                "token allowance back (x-ratelimit-reset-tokens of its last response, plus "
                f"{self.margin_s:g} s), at least {self.large_gap_s:g} s since the large model "
                f"was last used, and at least {self.min_gap_s:g} s since the previous run."
            ),
            "large_gap_s": self.large_gap_s,
            "min_gap_s": self.min_gap_s,
            "margin_s": self.margin_s,
        }


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


class RateLimitStop(RuntimeError):
    """A run produced no answer because the provider's rate limit was reached."""


ScheduledRun = Tuple[str, CompetitiveQuery, str, int]


class RunnerV2(CompetitiveRunner):
    """Runs both question sets through the four approaches."""

    def __init__(
        self,
        router: Any,
        question_sets: Optional[Dict[str, List[CompetitiveQuery]]] = None,
        settings: Optional[Settings] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        large_gap_s: float = 62.0,
        min_gap_s: float = 2.0,
    ) -> None:
        self.question_sets = question_sets or default_question_sets()
        everything = [item for items in self.question_sets.values() for item in items]
        super().__init__(router, queries=everything, settings=settings, sleep=sleep)
        self.probe = Probe(router)
        self.pacer = Pacer(
            self.settings.get_model(ModelTier.LARGE).model_id,
            large_gap_s=large_gap_s,
            min_gap_s=min_gap_s,
            clock=clock,
            sleep=sleep,
        )

    # ------------------------------------------------------------------ #

    def schedule(self) -> List[ScheduledRun]:
        """Every run in the order it will happen: (set, question, approach, position)."""
        runs: List[ScheduledRun] = []
        index = 0
        for set_name, items in self.question_sets.items():
            for item in items:
                order = ORDERS_V2[index % len(ORDERS_V2)]
                runs.extend(
                    (set_name, item, approach, position)
                    for position, approach in enumerate(order, start=1)
                )
                index += 1
        return runs

    def models_for(self, approach: str) -> List[str]:
        """Models a run of this approach may call."""
        model_id = {tier: self.settings.get_model(tier).model_id for tier in TIER_ORDER}
        if approach == ALWAYS_SMALL:
            return [model_id[ModelTier.SMALL]]
        if approach in (ALWAYS_LARGE, FIXED_LARGE_RAG):
            return [model_id[ModelTier.LARGE]]
        return list(model_id.values())

    def run_v2(
        self,
        live: bool = False,
        done: Sequence[RunRecordV2] = (),
        on_record: Optional[Callable[[RunRecordV2], None]] = None,
        on_progress: Optional[Callable[[int, int, RunRecordV2], None]] = None,
    ) -> BenchmarkV2:
        """Run every scheduled run that is not in ``done`` and return the report.

        Args:
            live: Recorded in the report: the answers come from the real API.
            done: Records of an earlier, interrupted run. Their runs are not
                repeated; they are part of the returned report.
            on_record: Called with each new record, for saving as it goes.
            on_progress: Called after each new run with (runs so far, total, record).
        """
        started = time.perf_counter()
        finished: Dict[Tuple[str, str, str], RunRecordV2] = {
            (record.question_set, record.query_id, record.approach): record for record in done
        }
        plan = self.schedule()
        stopped: Optional[str] = None
        self._warm_up()

        for set_name, item, approach, position in plan:
            key = (set_name, item.id, approach)
            if key in finished:
                continue
            waited = self.pacer.wait_for(self.models_for(approach))
            record = self.run_one_v2(set_name, item, approach, position, waited)
            self.pacer.note_run(record.events)
            finished[key] = record
            if on_record:
                on_record(record)
            if on_progress:
                on_progress(len(finished), len(plan), record)
            if record.rate_limited and not record.success:
                stopped = (
                    f"{set_name}/{item.id}/{approach} produced no answer because the provider's "
                    "rate limit was reached. The benchmark stopped there and did not retry."
                )
                break

        ordered = [
            finished[(set_name, item.id, approach)]
            for set_name, item, approach, _ in plan
            if (set_name, item.id, approach) in finished
        ]
        return self.build_report(ordered, live, time.perf_counter() - started, stopped)

    def run_one_v2(
        self, set_name: str, item: CompetitiveQuery, approach: str, position: int, waited_s: float
    ) -> RunRecordV2:
        """One run, measured by the V1 code, plus the events and the trace."""
        self.probe.start_run()
        base = self.run_one(item, approach, position)
        events = list(self.probe.events)
        trace: Dict[str, Any] = {}
        if approach == NEUROROUTE and self.probe.last_response is not None:
            trace = {"response": self.probe.last_response.model_dump(mode="json")}
        elif approach != NEUROROUTE and self.probe.last_execution is not None:
            graph, execution = self.probe.last_execution
            trace = {
                "graph": graph.model_dump(mode="json"),
                "execution": execution.model_dump(mode="json"),
            }
        return RunRecordV2(
            **base.model_dump(),
            question_set=set_name,
            wait_before_s=round(waited_s, 2),
            events=_json_safe(events),
            trace=trace,
            rate_limited=any(
                event.get("kind") == "model_call" and event.get("error_kind") == "rate_limit"
                for event in events
            ),
        )

    def build_report(
        self,
        records: Sequence[RunRecordV2],
        live: bool,
        duration_s: float,
        stopped: Optional[str] = None,
    ) -> BenchmarkV2:
        settings = self.settings
        return BenchmarkV2(
            live=live,
            models={tier.value: settings.get_model(tier).model_id for tier in TIER_ORDER},
            prices_per_million={
                settings.get_model(tier).model_id: {
                    "input": settings.get_model(tier).input_price_per_m,
                    "output": settings.get_model(tier).output_price_per_m,
                }
                for tier in TIER_ORDER
            },
            settings={
                "budget_max_cost_usd": settings.budget.max_cost_usd,
                "budget_max_latency_ms": settings.budget.max_latency_ms,
                "budget_max_total_tokens": settings.budget.max_total_tokens,
                "budget_max_escalations": settings.budget.max_escalations,
                "rag_top_k": settings.rag.top_k,
                "rag_min_relevance": settings.rag.min_relevance,
                "output_caps": {tier.value: settings.output_cap(tier) for tier in TIER_ORDER},
                "reasoning_effort": {
                    tier.value: settings.get_model(tier).reasoning_effort for tier in TIER_ORDER
                },
                "sdk_max_retries": settings.generation.max_retries,
                "request_timeout_s": settings.generation.request_timeout_s,
            },
            environment={"python": platform.python_version(), "platform": platform.platform()},
            question_sets={name: list(items) for name, items in self.question_sets.items()},
            rubric_fingerprints={
                name: rubric_fingerprint(items) for name, items in self.question_sets.items()
            },
            pacing=self.pacer.describe(),
            duration_s=round(duration_s, 2),
            waited_s=round(sum(record.wait_before_s for record in records), 2),
            inference_s=round(sum(record.latency_ms for record in records) / 1000.0, 2),
            stopped_early=stopped,
            provider_limits=dict(getattr(self.router.llm, "rate_limits", {}) or {}),
            records=list(records),
        )


# --------------------------------------------------------------------------- #
# Saving and loading
# --------------------------------------------------------------------------- #


def load_partial(path: Path) -> List[RunRecordV2]:
    """Records saved run by run. A line that cannot be read is an error, not skipped."""
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(RunRecordV2.model_validate_json(line))
    return records


def save_raw(report: BenchmarkV2, directory: Optional[Path] = None) -> Dict[str, Path]:
    """Write the complete raw results and one trace file per question."""
    target = Path(directory) if directory else V2_DIR
    target.mkdir(parents=True, exist_ok=True)
    raw = target / RAW_JSON
    raw.write_text(report.model_dump_json(indent=1), encoding="utf-8")
    traces = target / "traces"
    for set_name, items in report.question_sets.items():
        folder = traces / set_name
        folder.mkdir(parents=True, exist_ok=True)
        for item in items:
            runs = [
                record.model_dump(mode="json")
                for record in report.records
                if record.question_set == set_name and record.query_id == item.id
            ]
            payload = {"question": item.model_dump(mode="json"), "runs": runs}
            (folder / f"{item.id}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return {"raw_json": raw, "traces": traces}


def load_report(directory: Optional[Path] = None) -> Optional[BenchmarkV2]:
    target = (Path(directory) if directory else V2_DIR) / RAW_JSON
    if not target.is_file():
        return None
    return BenchmarkV2.model_validate_json(target.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


def _print(text: str) -> None:
    print(text, flush=True)


def _plan(runner: RunnerV2) -> None:
    """Planned model calls, from the routes alone. Makes no API call."""
    from app.tracking.competitive import plan_usage

    for set_name, items in runner.question_sets.items():
        plan = plan_usage(runner.router, items)
        routes: Dict[str, int] = {}
        for route in plan.neuroroute_routes.values():
            routes[route] = routes.get(route, 0) + 1
        _print(f"{SET_TITLES.get(set_name, set_name)}: {len(items)} questions")
        for approach, calls in plan.calls.items():
            _print(
                f"  {approach}: planned calls {calls}, expected ${plan.expected_cost_usd[approach]:.4f}, "
                f"worst case ${plan.max_cost_usd[approach]:.4f}"
            )
        _print(f"  always_large: {len(items)} calls to the large model (as fixed_large_rag, no retrieval)")
        _print("  NeuroRoute first routes: " + ", ".join(f"{k} x{v}" for k, v in sorted(routes.items())))
    runs = len(runner.schedule())
    _print(f"{runs} runs in all. " + runner.pacer.describe()["rule"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NeuroRoute competitive benchmark V2.")
    parser.add_argument("--plan", action="store_true", help="show the planned runs (no API call)")
    parser.add_argument("--run", action="store_true", help="run the benchmark (real API calls)")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    parser.add_argument("--report", action="store_true", help="rebuild tables and report (no API call)")
    parser.add_argument("--out", default=None, help="results folder (default: results/v2)")
    parser.add_argument("--large-gap", type=float, default=62.0, help="seconds between large-model runs")
    args = parser.parse_args(argv)
    target = Path(args.out) if args.out else V2_DIR

    if args.report:
        from app.tracking.analysis_v2 import save_analysis

        report = load_report(target)
        if report is None:
            _print("No saved V2 results to build the report from.")
            return 1
        for path in save_analysis(report, target).values():
            _print(f"Wrote {path}")
        return 0

    from app.config import get_settings
    from app.core.pipeline import NeuroRouter

    settings = get_settings()
    router = NeuroRouter(settings)
    runner = RunnerV2(router, settings=settings, large_gap_s=args.large_gap)
    if args.plan or not args.run:
        _plan(runner)
        return 0
    if not settings.has_groq_key:
        _print("GROQ_API_KEY is not set, so nothing was sent.")
        return 1

    target.mkdir(parents=True, exist_ok=True)
    partial = target / RAW_RUNS
    done = load_partial(partial)
    if done and not args.resume:
        _print(f"{partial} already holds {len(done)} runs. Use --resume to continue that run.")
        return 1
    total = len(runner.schedule())
    _print(f"Live run: {total} runs, {len(done)} already done. This makes real API calls.")

    with partial.open("a", encoding="utf-8") as handle:

        def keep(record: RunRecordV2) -> None:
            handle.write(record.model_dump_json() + "\n")
            handle.flush()

        def progress(count: int, of: int, record: RunRecordV2) -> None:
            mark = "FAILED" if not record.success else ("correct" if record.evaluation.correct else "wrong")
            _print(
                f"[{count}/{of}] {time.strftime('%H:%M:%S')} {record.question_set}/{record.query_id} "
                f"{record.approach}: {mark}, {record.latency_ms:,.0f} ms, ${record.cost_usd:.6f}, "
                f"waited {record.wait_before_s:.0f} s"
                + (", RATE LIMITED" if record.rate_limited else "")
            )

        report = runner.run_v2(live=True, done=done, on_record=keep, on_progress=progress)

    for path in save_raw(report, target).values():
        _print(f"Saved {path}")
    if report.stopped_early:
        _print("STOPPED EARLY: " + report.stopped_early)
        return 2
    try:
        from app.tracking.analysis_v2 import save_analysis

        for path in save_analysis(report, target).values():
            _print(f"Wrote {path}")
    except Exception as exc:  # the raw results are already saved
        _print(f"The tables could not be built ({type(exc).__name__}: {exc}); run --report later.")
    _print(
        f"Done: {len(report.records)} runs, {report.duration_s:,.0f} s in this session, "
        f"{report.waited_s:,.0f} s waiting, {report.inference_s:,.0f} s measured inference."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
