"""The offline simulations that compare static routing with feedback-driven routing.

These run the real router against scripted models, documents and time. They
check how the feedback layer behaves under controlled conditions. Nothing here
is a measurement of the live system.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from app.tracking.feedback import KIND_DEPRIORITIZED, KIND_EXPLORATION, KIND_LATENCY, KIND_START
from app.tracking.feedback_sim import (
    SCENARIOS,
    QueryRecord,
    Scenario,
    query_stream,
    report_markdown,
    run_all,
    run_arm,
    run_scenario,
    summarise_records,
)

BY_NAME: Dict[str, Scenario] = {scenario.name: scenario for scenario in SCENARIOS}
SEEDS = (1, 2)
Arms = Tuple[List[QueryRecord], List[QueryRecord]]


@pytest.fixture(scope="module")
def runs() -> Dict[Tuple[str, int], Arms]:
    """Both arms of every scenario, for two seeds (run once for the module)."""
    return {
        (scenario.name, seed): (run_arm(scenario, seed, False)[0], run_arm(scenario, seed, True)[0])
        for scenario in SCENARIOS
        for seed in SEEDS
    }


def total(runs: Dict[Tuple[str, int], Arms], name: str, field: str) -> Tuple[float, float]:
    """A summary field added up over the seeds: (static, feedback)."""
    static = sum(summarise_records(runs[name, seed][0])[field] for seed in SEEDS)
    feedback = sum(summarise_records(runs[name, seed][1])[field] for seed in SEEDS)
    return static, feedback


def test_the_scenarios_cover_latency_cost_and_availability_changes() -> None:
    assert set(BY_NAME) == {"stable", "outage", "slowdown", "small_drift", "noisy", "explore_cost"}
    assert all(scenario.queries == 300 for scenario in SCENARIOS)
    # Only the exploration scenario changes a feedback setting, and says so.
    assert {name: scenario.feedback for name, scenario in BY_NAME.items() if scenario.feedback} == {
        "explore_cost": {"explore_every": 5}
    }


def test_a_run_is_repeatable_and_both_arms_see_the_same_queries(runs: Dict[Tuple[str, int], Arms]) -> None:
    scenario = BY_NAME["outage"]
    static, feedback = runs["outage", 1]
    again, _ = run_arm(scenario, 1, True)

    comparable = lambda records: [replace(record, overhead_ms=0.0) for record in records]  # noqa: E731
    assert comparable(again) == comparable(feedback)
    assert [(r.index, r.kind) for r in static] == [(r.index, r.kind) for r in feedback]
    assert [q.text for q in query_stream(scenario, 1)] == [q.text for q in query_stream(scenario, 1)]
    assert [q.text for q in query_stream(scenario, 1)] != [q.text for q in query_stream(scenario, 2)]


def test_the_static_arm_never_uses_feedback(runs: Dict[Tuple[str, int], Arms]) -> None:
    for (static, _feedback) in runs.values():
        assert not any(record.influenced or record.kinds or record.overhead_ms for record in static)


def test_nothing_changes_when_nothing_is_wrong(runs: Dict[Tuple[str, int], Arms]) -> None:
    for seed in SEEDS:
        static, feedback = runs["stable", seed]
        assert not any(record.influenced for record in feedback)
        assert [r.route for r in feedback] == [r.route for r in static]
        assert sum(r.cost_usd for r in feedback) == pytest.approx(sum(r.cost_usd for r in static))


def test_an_outage_is_avoided_after_it_starts_and_not_before(runs: Dict[Tuple[str, int], Arms]) -> None:
    static_failed, feedback_failed = total(runs, "outage", "failed_model_calls")
    assert feedback_failed < static_failed * 0.5
    for seed in SEEDS:
        _, feedback = runs["outage", seed]
        set_aside = [r for r in feedback if KIND_DEPRIORITIZED in r.kinds]
        assert set_aside and min(r.index for r in set_aside) >= 100  # only once it is failing
        assert all(r.start_tier != "large" for r in set_aside)
        # The failing model keeps being tried again, so its recovery is noticed.
        assert any(r.start_tier == "large" and r.index >= 220 for r in feedback)
    static_latency, feedback_latency = total(runs, "outage", "mean_latency_ms")
    assert feedback_latency < static_latency


def test_a_slow_model_puts_fewer_queries_over_the_latency_budget(runs: Dict[Tuple[str, int], Arms]) -> None:
    static_over, feedback_over = total(runs, "slowdown", "over_latency_budget")
    assert feedback_over < static_over * 0.7
    for seed in SEEDS:
        _, feedback = runs["slowdown", seed]
        corrected = [r for r in feedback if KIND_LATENCY in r.kinds]
        assert corrected and min(r.index for r in corrected) >= 100


def test_a_weaker_small_model_leads_to_fewer_escalations(runs: Dict[Tuple[str, int], Arms]) -> None:
    static_escalations, feedback_escalations = total(runs, "small_drift", "escalations")
    assert feedback_escalations < static_escalations * 0.8
    for seed in SEEDS:
        _, feedback = runs["small_drift", seed]
        moved = [r for r in feedback if r.influenced]
        assert moved and min(r.index for r in moved) >= 100
        assert all(r.kinds == [KIND_START] for r in moved)
        # Every 5th query of an adjusted kind still takes the rule-based route.
        assert any(not r.influenced and r.start_tier == "small" and r.index > moved[0].index for r in feedback)


def test_noisy_signals_change_few_routes(runs: Dict[Tuple[str, int], Arms]) -> None:
    for seed in SEEDS:
        _, feedback = runs["noisy", seed]
        assert sum(r.influenced for r in feedback) <= 15  # at most 5% of 300 queries


def test_exploration_happens_only_when_it_is_switched_on(runs: Dict[Tuple[str, int], Arms]) -> None:
    _, exploring = runs["explore_cost", 1]
    assert any(KIND_EXPLORATION in r.kinds for r in exploring)
    assert all(r.risk == "low" for r in exploring if KIND_EXPLORATION in r.kinds)

    default, _ = run_arm(replace(BY_NAME["explore_cost"], feedback={}), 1, True)
    assert not any(KIND_EXPLORATION in r.kinds for r in default)

    for (name, _seed), (_static, feedback) in runs.items():
        if name != "explore_cost":
            assert not any(KIND_EXPLORATION in r.kinds for r in feedback)


def test_high_risk_queries_take_the_same_route_in_every_scenario(runs: Dict[Tuple[str, int], Arms]) -> None:
    seen = 0
    for static, feedback in runs.values():
        for before, after in zip(static, feedback):
            if after.risk == "high":
                seen += 1
                assert not after.influenced and after.kinds == []
                assert (after.route, after.start_tier) == (before.route, before.start_tier)
    assert seen > 100


def test_adaptation_does_not_cost_simulated_correctness(runs: Dict[Tuple[str, int], Arms]) -> None:
    for name in BY_NAME:
        static, feedback = total(runs, name, "simulated_correct_pct")
        assert feedback >= static - 2.0 * len(SEEDS) * 0.5  # within one point on average


def test_the_summary_reports_phases_lag_and_overhead() -> None:
    result = run_scenario(BY_NAME["outage"], seeds=(1,))

    assert list(result["mean"]["phases"]) == ["before", "outage", "after"]
    before, outage = result["mean"]["phases"]["before"], result["mean"]["phases"]["outage"]
    assert before["feedback"]["adjusted_queries"] == 0
    assert before["lag"] == {"first_adjusted_after": None, "last_adjusted_after": None}
    assert 0 < outage["lag"]["first_adjusted_after"] < 30
    assert outage["change"]["failed_model_calls_change"] < 0
    assert result["per_seed"][0]["seed"] == 1 and result["adjusted_queries_first_seed"]
    overhead = result["overhead"]
    assert 0 < overhead["mean_ms"] < 20 and overhead["max_ms"] >= overhead["p95_ms"]
    assert "not simulated" in overhead["note"]


def test_saved_results_are_labelled_as_simulated(tmp_path: Path) -> None:
    results = run_all(tmp_path, seeds=(1,), scenarios=(BY_NAME["stable"], BY_NAME["outage"]))

    saved = json.loads((tmp_path / "simulation.json").read_text(encoding="utf-8"))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert saved["simulated"] is True and "No model provider was called" in saved["note"]
    assert [scenario["name"] for scenario in saved["scenarios"]] == ["stable", "outage"]
    assert report == report_markdown(results)
    assert "**Everything in this file is simulated.**" in report
    assert "must not be quoted as live improvements" in report
    assert "Simulated correctness" in report and "real time, not simulated" in report
    # No query text is saved, only labels and numbers.
    assert "ibuprofen" not in json.dumps(saved) and "Pro plan" not in json.dumps(saved)
