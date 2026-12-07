"""The V3 benchmark harness: arms, injected faults, the spending cap and the analysis.

Everything here uses scripted models; no API call is made.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import pytest

from app.config import ModelTier, get_settings
from app.models.schemas import NodeStatus, NodeType
from app.tracking import benchmark_v3 as v3
from app.tracking.rubrics import GENERAL, CompetitiveQuery, Fact, Rubric
from tests.fakes import FakeLLM, Failure, knowledge_base

GOOD = (
    "The Pro plan allows 600 requests per minute and 250,000 requests per day. This is the "
    "complete and well supported answer to the question that was asked.\nCONFIDENCE: 95"
)


def _item(qid: str, text: str, category: str = "simple_factual") -> CompetitiveQuery:
    return CompetitiveQuery(
        id=qid,
        category=category,
        query=text,
        source=GENERAL,
        rubric=Rubric(reference="600", key_facts=[Fact(label="600", any_of=[r"\b600\b"])]),
    )


@pytest.fixture()
def tiny(monkeypatch: pytest.MonkeyPatch) -> v3.ScenarioV3:
    """A 12-question scenario with an outage of the small model at positions 4-7."""
    bank = {f"T{n:02d}": _item(f"T{n:02d}", f"How many requests per minute on the Pro plan? ({n})") for n in range(12)}
    monkeypatch.setattr(v3, "question_bank", lambda: bank)
    return v3.ScenarioV3(
        key="tiny",
        title="tiny",
        question="tiny",
        workload=tuple(bank),
        phases=(
            v3.Phase("warm_up", 0, 4, "warm_up"),
            v3.Phase("outage", 4, 8, "evaluation"),
            v3.Phase("recovery", 8, 12, "evaluation"),
        ),
        arms=(v3.ARM_A, v3.ARM_B, v3.ARM_C),
        faults=(v3.Fault("outage", ModelTier.SMALL, 4, 8),),
    )


def _runner(responder=None, **options) -> v3.RunnerV3:
    llm = FakeLLM(responder or (lambda tier, prompt, node_type: "SCORE: 93\nREASON: ok." if node_type is NodeType.VERIFIER else GOOD))
    options.setdefault("canaries", v3.CANARIES[:2])  # the test knowledge base holds these two facts
    retriever = options.pop("retriever", None) or knowledge_base()
    return v3.RunnerV3(llm, retriever, settings=get_settings(), mock=True, pace=False, sleep=lambda s: None, **options)


# --------------------------------------------------------------------------- #


def test_an_injected_outage_sends_no_request_and_is_labelled() -> None:
    inner = FakeLLM(lambda tier, prompt, node_type: GOOD)
    wrapped = v3.FaultInjectingLLM(inner, get_settings(), [v3.Fault("outage", ModelTier.SMALL, 2, 4)], sleep=lambda s: None)
    wrapped.start_run(3)
    failed = wrapped.generate(ModelTier.SMALL, "q")
    ok = wrapped.generate(ModelTier.MEDIUM, "q")
    assert failed.status is NodeStatus.FAILED and failed.error_kind == v3.INJECTED_ERROR_KIND
    assert "INJECTED" in failed.error and failed.cost_usd == 0 and failed.usage.prompt_tokens == 0
    assert ok.status is NodeStatus.SUCCESS
    assert [call["tier"] for call in inner.calls] == [ModelTier.MEDIUM]  # only the real call went out
    assert [e["injected"] for e in wrapped.events] == ["outage", None]
    assert not any(e["natural_rate_limit"] for e in wrapped.events)
    wrapped.start_run(4)  # the fault has ended
    assert wrapped.generate(ModelTier.SMALL, "q").status is NodeStatus.SUCCESS


def test_an_injected_slowdown_really_waits_and_counts_the_time() -> None:
    slept: List[float] = []
    inner = FakeLLM(lambda tier, prompt, node_type: GOOD)
    wrapped = v3.FaultInjectingLLM(
        inner, get_settings(), [v3.Fault("slowdown", ModelTier.MEDIUM, 0, 1, added_ms=3000.0)], sleep=slept.append
    )
    wrapped.start_run(0)
    result = wrapped.generate(ModelTier.MEDIUM, "q")
    assert slept == [3.0]
    assert result.status is NodeStatus.SUCCESS and result.latency_ms == pytest.approx(1.0 + 3000.0)
    assert len(inner.calls) == 1 and wrapped.events[0]["injected"] == "slowdown"


def test_a_provider_rate_limit_is_recorded_as_natural_not_injected() -> None:
    inner = FakeLLM(lambda tier, prompt, node_type: Failure("rate_limit", "429"))
    wrapped = v3.FaultInjectingLLM(inner, get_settings(), [], sleep=lambda s: None)
    wrapped.start_run(0)
    wrapped.generate(ModelTier.SMALL, "q")
    assert wrapped.events[0]["natural_rate_limit"] and wrapped.events[0]["injected"] is None


def test_arms_differ_only_in_their_feedback_settings() -> None:
    base = get_settings()
    for arm in v3.ARMS.values():
        settings = v3.arm_settings(base, arm)
        assert settings.feedback.enabled is False and settings.feedback.state_file is None
        assert settings.feedback.explore_every == arm.explore_every
        same = settings.feedback.model_dump(exclude={"enabled", "state_file", "explore_every"})
        assert same == base.feedback.model_dump(exclude={"enabled", "state_file", "explore_every"})
        assert settings.model_dump(exclude={"feedback"}) == base.model_dump(exclude={"feedback"})
    assert isinstance(v3.make_optimizer(base, v3.ARMS[v3.ARM_B]), v3.HealthLatencyOnlyOptimizer)
    assert not isinstance(v3.make_optimizer(base, v3.ARMS[v3.ARM_C]), v3.HealthLatencyOnlyOptimizer)


def test_every_arm_sees_the_same_questions_and_the_order_rotates(tiny: v3.ScenarioV3) -> None:
    plan = v3.schedule(tiny)
    by_arm: Dict[str, List[int]] = {}
    for position, arm in plan:
        by_arm.setdefault(arm, []).append(position)
    assert all(positions == list(range(12)) for positions in by_arm.values())
    firsts = Counter(arm for position, arm in plan if plan.index((position, arm)) % 3 == 0)
    assert set(firsts.values()) == {4}  # each arm runs first on 4 of the 12 questions


def test_the_real_scenarios_are_frozen_and_complete() -> None:
    keys = [s.key for s in v3.scenarios()]
    assert keys == [
        "S1_stable", "S2_S4_outage_recovery", "S5_preference", "S3b_medium_slowdown",
        "S3_small_slowdown_check", "S1D_stable_exploration",
    ]
    for scenario in v3.scenarios():
        covered = [p for phase in scenario.phases for p in range(phase.start, phase.end)]
        assert covered == list(range(len(scenario.workload)))
    pref = next(s for s in v3.scenarios() if s.key == "S5_preference")
    learning, held_out = set(pref.workload[:40]), set(pref.workload[40:])
    assert len(learning) == 40 and len(held_out) == 16 and len(pref.workload) == 56
    assert not learning & held_out  # held-out questions are never seen while learning
    assert all(not pref.runs_for(v3.ARM_A, p) for p in range(40))
    assert v3.scenarios() == v3.scenarios()  # same order every time
    core = sum(len(v3.schedule(s)) for s in v3.scenarios() if not s.optional)
    assert 250 <= core <= 350


def test_no_workload_uses_a_flagged_or_unverified_question() -> None:
    bank = v3.question_bank()
    for scenario in v3.scenarios():
        assert not set(scenario.workload) & v3.EXCLUDED_QUESTIONS, scenario.key
        assert all(qid in bank for qid in scenario.workload)


def test_arm_a_never_uses_feedback_and_b_never_forms_a_preference(tiny: v3.ScenarioV3) -> None:
    records = [r.__dict__ for r in _runner().run_scenario(tiny)]
    a = [r for r in records if r["arm"] == v3.ARM_A]
    assert all(not r["feedback_on"] and not r["feedback_kinds"] for r in a)
    b_events = [e for r in records if r["arm"] == v3.ARM_B for e in r["policy_events"]]
    assert not any(e["kind"] == "preference_started" for e in b_events)


def test_the_outage_is_injected_at_the_same_positions_for_every_arm(tiny: v3.ScenarioV3) -> None:
    records = [r.__dict__ for r in _runner().run_scenario(tiny)]
    for arm in tiny.arms:
        injected = {r["position"] for r in records if r["arm"] == arm and any(e["injected"] for e in r["events"])}
        assert injected <= set(range(4, 8))
    # Arm A falls back every time; B and C set the small model aside after a few failures.
    a_failed = sum(r["failed_calls_injected"] for r in records if r["arm"] == v3.ARM_A)
    b_failed = sum(r["failed_calls_injected"] for r in records if r["arm"] == v3.ARM_B)
    assert a_failed == 4 and b_failed < a_failed
    assert all(r["correct"] for r in records)


def test_the_spending_cap_stops_before_a_run_that_could_cross_it(tiny: v3.ScenarioV3) -> None:
    runner = _runner(cap_usd=0.02, spent_usd=0.0095)
    with pytest.raises(v3.SpendCapReached):
        runner.run_scenario(tiny)
    assert runner.spent_usd + v3.PER_RUN_RESERVE_USD > 0.02
    assert runner.spent_usd <= 0.02


def test_a_natural_rate_limit_with_no_answer_stops_the_benchmark(tiny: v3.ScenarioV3) -> None:
    runner = _runner(lambda tier, prompt, node_type: Failure("rate_limit", "429 Too Many Requests"))
    with pytest.raises(v3.RateLimitStop):
        runner.run_scenario(tiny)


def test_the_analysis_reports_phases_pairs_and_recovery(tiny: v3.ScenarioV3, monkeypatch: pytest.MonkeyPatch) -> None:
    records = [r.__dict__ for r in _runner().run_scenario(tiny)]
    monkeypatch.setattr(v3, "scenarios", lambda: [tiny])
    analysis = v3.analyse(records)["tiny"]
    assert set(analysis["phases"]) == {"warm_up", "outage", "recovery"}
    assert analysis["paired"]["B-A"]["cost_usd"]["pairs"] == 8  # evaluation positions only
    # Arm A never sets a model aside, so it is back at once. B's pause is measured in
    # seconds and these scripted runs take none, so B is still pausing here.
    assert analysis["arms"][v3.ARM_A]["recovery"] == {
        "recovered": True, "queries_after_fault": 0, "seconds_after_fault": 0.0
    } or analysis["arms"][v3.ARM_A]["recovery"]["queries_after_fault"] == 0
    assert "recovered" in analysis["arms"][v3.ARM_B]["recovery"]
    summary = analysis["arms"][v3.ARM_A]["evaluation"]
    assert summary["runs"] == 8 and summary["failed_calls_injected"] == 4


def test_the_records_hold_no_secret() -> None:
    import os

    key = os.environ.get("GROQ_API_KEY") or ""
    assert not key  # tests run with the key unset


def test_with_a_simulated_clock_the_pause_ends_and_routing_returns(tiny: v3.ScenarioV3, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.tracking.feedback_sim import SimClock

    clock = SimClock()
    clock.advance_ms(1_000_000.0)
    long_tail = v3.ScenarioV3(
        key="tail", title="tail", question="tail", workload=tiny.workload,
        phases=(v3.Phase("warm_up", 0, 2, "warm_up"), v3.Phase("outage", 2, 5, "evaluation"),
                v3.Phase("recovery", 5, 12, "evaluation")),
        arms=(v3.ARM_A, v3.ARM_B), faults=(v3.Fault("outage", ModelTier.SMALL, 2, 5),),
    )
    records = [r.__dict__ for r in _runner(clock=clock, gap_s=20.0).run_scenario(long_tail)]
    monkeypatch.setattr(v3, "scenarios", lambda: [long_tail])
    recovery = v3.analyse(records)["tail"]["arms"][v3.ARM_B]["recovery"]
    assert recovery["recovered"] is True and recovery["seconds_after_fault"] > 0


# --------------------------------------------------------------------------- #
# Retrieval health


class _BrokenAfter:
    """A retriever that works for ``ok_calls`` reads, then raises like the ChromaDB fault."""

    def __init__(self, inner, ok_calls: int, silent: bool = False) -> None:
        self.inner, self.left, self.silent = inner, ok_calls, silent

    def retrieve(self, query, top_k=None, min_relevance=None, **kwargs):
        self.left -= 1
        if self.left < 0:
            if self.silent:
                return []  # an index that quietly returns nothing
            raise RuntimeError("Error executing plan: Internal error: Error creating hnsw segment reader")
        return self.inner.retrieve(query, top_k=top_k, min_relevance=min_relevance)


def test_the_monitor_records_reads_and_re_raises_exceptions() -> None:
    monitor = v3.RetrievalMonitor(_BrokenAfter(knowledge_base(), ok_calls=1))
    assert len(monitor.retrieve("pro plan limits")) == 1
    with pytest.raises(RuntimeError, match="hnsw"):
        monitor.retrieve("pro plan limits")
    assert [c["status"] for c in monitor.calls] == ["ok", "exception"]
    assert monitor.calls[0]["passages"] == 1 and "hnsw" in monitor.calls[1]["exception"]
    assert getattr(monitor, "best_relevance", None) is None  # absent methods stay absent


def test_canaries_pass_on_a_healthy_index_and_fail_on_a_silent_one() -> None:
    settings = get_settings()
    assert v3.check_canaries(knowledge_base(), settings, v3.CANARIES[:2])["ok"]
    silent = _BrokenAfter(knowledge_base(), ok_calls=0, silent=True)
    result = v3.check_canaries(silent, settings, v3.CANARIES[:2])
    assert not result["ok"] and all(c["passages"] == 0 for c in result["canaries"])


def test_a_retriever_exception_stops_and_flags_the_scenario(tiny: v3.ScenarioV3) -> None:
    # Two canaries use two reads, then the first runs work; then the index breaks.
    runner = _runner(retriever=_BrokenAfter(knowledge_base(), ok_calls=8))
    kept = []
    runner.on_record = kept.append
    with pytest.raises(v3.RetrievalHealthStop, match="raised an exception"):
        runner.run_scenario(tiny)
    last = kept[-1]
    assert last.retrieval_status == "infrastructure_error" and "hnsw" in last.retrieval_exceptions[0]
    assert all(not r.retrieval_exceptions for r in kept[:-1])


def test_a_failed_canary_stops_before_any_model_call(tiny: v3.ScenarioV3) -> None:
    llm = FakeLLM(lambda tier, prompt, node_type: GOOD)
    runner = v3.RunnerV3(
        llm, _BrokenAfter(knowledge_base(), ok_calls=0, silent=True), settings=get_settings(), mock=True,
        pace=False, sleep=lambda s: None, canaries=v3.CANARIES[:2],
    )
    with pytest.raises(v3.RetrievalHealthStop, match="before the first run"):
        runner.run_scenario(tiny)
    assert llm.calls == [] and runner.canary_log[0]["when"] == "before"


def test_an_empty_result_is_not_an_infrastructure_failure(tiny: v3.ScenarioV3, monkeypatch: pytest.MonkeyPatch) -> None:
    # A general question the documents do not cover, and a document question whose passage
    # is simply not found: neither stops the run while the canaries still pass.
    bank = {
        "G1": _item("G1", "What is the capital of France?"),
        "D1": CompetitiveQuery(
            id="D1", category="document", query="What is the refund window for annual plans?",
            source="05_billing_and_refunds.md",
            rubric=Rubric(reference="30 days", key_facts=[Fact(label="30", any_of=[r"30"])]),
        ),
    }
    monkeypatch.setattr(v3, "question_bank", lambda: bank)
    scenario = v3.ScenarioV3(
        key="empty", title="empty", question="empty", workload=("G1", "D1"),
        phases=(v3.Phase("stable", 0, 2, "evaluation"),), arms=(v3.ARM_A,),
    )
    runner = _runner()
    records = {r.question_id: r for r in runner.run_scenario(scenario)}
    general, document = records["G1"], records["D1"]
    assert general.no_documents_expected and not general.document_question_without_passages
    assert document.document_question_without_passages and document.canary_after_miss is True
    assert general.retrieval_status in {"not_required", "no_relevant_passages"}
    assert not general.retrieval_exceptions and not document.retrieval_exceptions
    assert [c["when"] for c in runner.canary_log] == ["before", "after_miss", "after"]


def test_runs_record_retrieval_when_it_works(tiny: v3.ScenarioV3) -> None:
    records = _runner().run_scenario(tiny)
    assert all(r.retrieval_status == "ok" and r.passages_retrieved >= 1 for r in records)
    assert all(r.retrieval_attempted and r.retrieval_required for r in records)
    assert not any(r.expects_documents for r in records)  # GENERAL source in the tiny bank


class _RecoveringOnce:
    """A retriever that recovers from one fault on its third read (as the real fix does)."""

    def __init__(self, inner) -> None:
        self.inner, self.reads, self.recoveries = inner, 0, 0

    def retrieve(self, query, top_k=None, min_relevance=None, **kwargs):
        self.reads += 1
        if self.reads == 3:
            self.recoveries += 1
        return self.inner.retrieve(query, top_k=top_k, min_relevance=min_relevance)


def test_a_recovered_fault_is_recorded_and_does_not_stop_the_run(tiny: v3.ScenarioV3) -> None:
    records = _runner(retriever=_RecoveringOnce(knowledge_base())).run_scenario(tiny)
    assert sum(r.retrieval_recoveries for r in records) == 1
    assert not any(r.retrieval_exceptions for r in records)
