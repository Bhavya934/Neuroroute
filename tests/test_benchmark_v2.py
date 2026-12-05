"""The V2 benchmark runner and its analysis, with scripted model replies (no API call)."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import pytest

from app.config import ModelTier, get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import NodeType
from app.tracking.analysis_v2 import COMBINED, analyse, expectation, save_analysis
from app.tracking.competitive import ALWAYS_SMALL, FIXED_LARGE_RAG, NEUROROUTE
from app.tracking.competitive_v2 import (
    ALWAYS_LARGE,
    APPROACHES_V2,
    FRESH,
    ORDERS_V2,
    ORIGINAL,
    Pacer,
    RunnerV2,
    load_partial,
    load_report,
    parse_duration,
    save_raw,
)
from app.tracking.rubrics import COMPETITIVE_QUERIES, CompetitiveQuery
from tests.fakes import Failure, FakeLLM, knowledge_base

VERDICT = "SCORE: 92\nREASON: The answer is correct and complete."


def reply(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
    if node_type is NodeType.VERIFIER:
        return VERDICT
    if "capital of France" in prompt:
        return "The capital of France is Paris.\nCONFIDENCE: 97"
    if "requests per minute" in prompt:
        return "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 95"
    return "The provided documents do not mention that.\nCONFIDENCE: 90"


def pick(*ids: str) -> List[CompetitiveQuery]:
    return [item for item in COMPETITIVE_QUERIES if item.id in ids]


class Clock:
    """A clock that only moves when the runner sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: List[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def make_runner(responder=reply, sets: Dict[str, List[CompetitiveQuery]] = None, **options) -> RunnerV2:
    clock = Clock()
    router = NeuroRouter(llm=FakeLLM(responder), retriever=knowledge_base())
    runner = RunnerV2(
        router,
        question_sets=sets or {ORIGINAL: pick("B01", "B05"), FRESH: pick("B18")},
        sleep=clock.sleep,
        clock=clock,
        **options,
    )
    runner.test_clock = clock  # type: ignore[attr-defined]
    return runner


def test_orders_are_all_24_and_balanced_in_every_block_of_four() -> None:
    assert len(ORDERS_V2) == 24 and len(set(ORDERS_V2)) == 24
    for start in range(0, 24, 4):
        block = ORDERS_V2[start : start + 4]
        for position in range(4):
            assert {order[position] for order in block} == set(APPROACHES_V2)
    # Any 20 consecutive questions: every approach five times in every position.
    for offset in (0, 20):
        for position in range(4):
            seen = Counter(ORDERS_V2[(offset + i) % 24][position] for i in range(20))
            assert set(seen.values()) == {5}


@pytest.mark.parametrize(
    "text, seconds",
    [("7.66s", 7.66), ("2m59.56s", 179.56), ("120ms", 0.12), ("1h2m3s", 3723.0), ("5", 5.0), (None, None), ("", None)],
)
def test_parse_duration(text, seconds) -> None:
    assert parse_duration(text) == pytest.approx(seconds) if seconds is not None else parse_duration(text) is None


def test_pacer_waits_for_the_reset_header_and_the_large_model_gap() -> None:
    clock = Clock()
    pacer = Pacer("large-model", large_gap_s=62, min_gap_s=2, margin_s=1, clock=clock, sleep=clock.sleep)
    assert pacer.wait_for(["small-model"]) == 0  # nothing has run yet
    pacer.note_run(
        [
            {"kind": "model_call", "model_id": "small-model", "headers": {"x-ratelimit-reset-tokens": "9s"}},
            {"kind": "model_call", "model_id": "large-model", "headers": {"x-ratelimit-reset-tokens": "4s"}},
            {"kind": "retrieval"},
        ]
    )
    assert pacer.wait_for(["medium-model"]) == pytest.approx(2)  # only the minimum gap
    assert pacer.wait_for(["small-model"]) == pytest.approx(8)  # 9 s + 1 s margin, 2 s already gone
    assert pacer.wait_for(["small-model", "large-model"]) == pytest.approx(52)  # 62 s since the large model


def test_every_question_runs_once_per_approach_with_trace_and_events() -> None:
    runner = make_runner(large_gap_s=62, min_gap_s=2)
    seen = []
    report = runner.run_v2(on_record=seen.append)
    assert len(report.records) == 12 == len(seen)
    assert report.stopped_early is None
    for set_name, query_id in ((ORIGINAL, "B01"), (ORIGINAL, "B05"), (FRESH, "B18")):
        runs = [r for r in report.records if (r.question_set, r.query_id) == (set_name, query_id)]
        assert sorted(r.approach for r in runs) == sorted(APPROACHES_V2)
        assert sorted(r.order for r in runs) == [1, 2, 3, 4]
    for record in report.records:
        assert record.trace, record.approach
        calls = [e for e in record.events if e["kind"] == "model_call"]
        assert calls and all("ms" in e and "at_ms" in e for e in calls)
        if record.approach == NEUROROUTE:
            assert record.trace["response"]["complexity"]["level"]
            assert any(e["kind"] == "estimate" for e in record.events)
            assert any(e["kind"] == "risk_check" for e in record.events)
        else:
            assert record.trace["execution"]["node_results"]
    large = [r for r in report.records if r.approach == ALWAYS_LARGE]
    assert all(not r.retrieval_ran and r.answer_model == get_settings().get_model(ModelTier.LARGE).model_id for r in large)
    assert any(r.retrieval_ran for r in report.records if r.approach == FIXED_LARGE_RAG)
    # Waiting is recorded and kept out of the latency.
    assert report.waited_s == pytest.approx(sum(runner.test_clock.slept), abs=0.2)
    assert max(r.wait_before_s for r in report.records) >= 60
    assert all(r.latency_ms < 5_000 for r in report.records)


def test_a_run_that_is_done_is_not_repeated_on_resume(tmp_path) -> None:
    first = make_runner(large_gap_s=0, min_gap_s=0)
    partial = tmp_path / "raw_runs.jsonl"
    with partial.open("a", encoding="utf-8") as handle:
        first.run_v2(on_record=lambda r: handle.write(r.model_dump_json() + "\n"))
    done = load_partial(partial)[:5]
    second = make_runner(large_gap_s=0, min_gap_s=0)
    new: list = []
    report = second.run_v2(done=done, on_record=new.append)
    assert len(new) == 7 and len(report.records) == 12
    keys = [(r.question_set, r.query_id, r.approach) for r in report.records]
    assert len(set(keys)) == 12
    assert keys == [(s, q.id, a) for s, q, a, _ in second.schedule()]


def test_the_benchmark_stops_when_a_rate_limit_leaves_a_run_without_an_answer() -> None:
    def limited(tier: ModelTier, prompt: str, node_type: NodeType):
        if tier is ModelTier.LARGE:
            return Failure("rate_limit", "Rate limit reached (HTTP 429 after 3 attempts).")
        return reply(tier, prompt, node_type)

    runner = make_runner(limited, large_gap_s=0, min_gap_s=0)
    report = runner.run_v2()
    assert report.stopped_early and "rate limit" in report.stopped_early
    last = report.records[-1]
    assert last.rate_limited and not last.success and not last.evaluation.correct
    assert len(report.records) < 12


def test_tables_and_report_are_built_from_the_saved_results(tmp_path) -> None:
    runner = make_runner(large_gap_s=0, min_gap_s=0)
    report = runner.run_v2()
    save_raw(report, tmp_path)
    loaded = load_report(tmp_path)
    assert loaded is not None and len(loaded.records) == 12
    assert (tmp_path / "traces" / ORIGINAL / "B01.json").is_file()
    paths = save_analysis(loaded, tmp_path)
    for path in paths.values():
        assert path.is_file() and path.stat().st_size > 0
    text = paths["report_md"].read_text(encoding="utf-8")
    assert "scripted (not live)" in text
    for label in ("Always-large, no RAG", "NeuroRoute V2", "V1 against V2", "Routing correctness"):
        assert label in text

    summary = analyse(loaded)
    scope = summary["scopes"][COMBINED]
    assert all(scope[a]["attempted"] == 3 for a in APPROACHES_V2)
    assert scope[ALWAYS_SMALL]["model_calls"] == 3 and scope[ALWAYS_LARGE]["calls_large"] == 3
    ours = summary["overheads"][COMBINED]
    assert abs(ours["unexplained_cost_usd"]) < 1e-9
    routing = summary["routing"][COMBINED]
    assert routing["questions"] == 3
    assert summary["v1_vs_v2"]["approaches"][NEUROROUTE]["v1"]["attempted"] == 20


def test_expectations_come_from_category_and_source_only() -> None:
    by_id = {item.id: expectation(item) for item in COMPETITIVE_QUERIES}
    assert by_id["B01"] == {"retrieval": False, "tool": None, "high_risk": False, "level": "simple"}
    assert by_id["B03"]["tool"] is True and by_id["B03"]["retrieval"] is False
    assert by_id["B05"]["retrieval"] is True and by_id["B05"]["level"] == "simple"
    assert by_id["B15"]["high_risk"] is True and by_id["B15"]["level"] is None
    assert by_id["B18"]["retrieval"] is None and by_id["B18"]["level"] is None
    assert by_id["B11"]["level"] == "complex"
