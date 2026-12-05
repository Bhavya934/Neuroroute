"""The dashboard's benchmark, execution and self-optimization views.

* ``app.tracking.artifacts`` reads the saved V2 benchmark, its recorded traces
  and the feedback simulation; the figures checked here are the ones in
  results/v2/benchmark_report.md.
* ``app.tracking.execution_view`` turns one response into the five-stage view.
* The dashboard script, run through Streamlit's test harness with scripted
  model replies, shows them. Nothing here calls Groq.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.models.schemas import FeedbackDecision, RouteChoice
from app.tracking import artifacts
from app.tracking.execution_view import build_view, stage_latency_rows
from tests.test_dashboard_feedback import ask, models, page, router, said, switch_on  # noqa: F401

pytestmark = pytest.mark.skipif(
    artifacts.load_v2_summary() is None, reason="results/v2 has not been produced"
)


def recorded(query_id: str) -> artifacts.RecordedRun:
    question = next(q for q in artifacts.recorded_questions() if q.query_id == query_id)
    run = artifacts.load_recorded_run(question)
    assert run is not None
    return run


def html_text(page: Any) -> str:
    return " ".join(element.proto.body for element in page.get("html"))


# --------------------------------------------------------------------------- #
# Saved results
# --------------------------------------------------------------------------- #


def test_the_measured_totals_match_the_benchmark_report() -> None:
    summary = artifacts.load_v2_summary()
    rows = {row.approach: row for row in artifacts.approach_rows(summary, "combined")}
    assert [row.approach for row in artifacts.approach_rows(summary)] == [key for key, _ in artifacts.APPROACHES]
    assert (rows["neuroroute"].correct, rows["neuroroute"].attempted) == (39, 40)
    assert rows["fixed_large_rag"].correct == 37
    assert rows["always_large"].correct == 26
    assert rows["always_small"].correct == 22
    assert rows["neuroroute"].total_cost_usd == pytest.approx(0.045132, abs=1e-6)
    assert rows["fixed_large_rag"].total_cost_usd == pytest.approx(0.094442, abs=1e-6)
    assert rows["neuroroute"].model_calls == 54 and rows["fixed_large_rag"].model_calls == 43
    fresh = {row.approach: row for row in artifacts.approach_rows(summary, "fresh")}
    assert (fresh["neuroroute"].correct, fresh["fixed_large_rag"].correct) == (19, 18)


def test_categories_v1_and_failures_come_from_the_summary() -> None:
    summary = artifacts.load_v2_summary()
    categories = artifacts.category_rows(summary, "combined")
    assert len(categories) == 7 * 4
    assert sum(row["questions"] for row in categories if row["approach"] == "neuroroute") == 40
    v1 = {row["key"]: row for row in artifacts.v1_vs_v2(summary, "neuroroute")}
    assert (v1["correct"]["v1"], v1["correct"]["v2"]) == (18, 20)
    assert (v1["model_calls"]["v1"], v1["model_calls"]["v2"]) == (49, 28)
    assert v1["total_cost_usd"]["change_pct"] == pytest.approx(-45.3, abs=0.1)
    failed = artifacts.failures(summary)
    assert {row["Question"] for row in failed} == {"B14"} and len(failed) == 2


def test_every_recorded_neuroroute_run_loads_and_keeps_its_mark() -> None:
    questions = artifacts.recorded_questions()
    assert len(questions) == 40
    runs = [artifacts.load_recorded_run(question) for question in questions]
    assert all(run is not None for run in runs)
    assert sum(run.correct for run in runs) == 39
    assert [run.question.query_id for run in runs if not run.correct] == ["F12"]


def test_a_simulation_not_marked_as_simulated_is_refused(tmp_path: Path) -> None:
    simulation = artifacts.load_simulation()
    assert simulation is not None and simulation["simulated"] is True
    rows = artifacts.simulation_rows(simulation)
    assert [row["name"] for row in rows][:2] == ["stable", "outage"]
    assert rows[0]["cost_change_pct"] == pytest.approx(0.0)
    fake = tmp_path / "simulation.json"
    fake.write_text(json.dumps({**simulation, "simulated": False}), encoding="utf-8")
    assert artifacts.load_simulation(fake) is None


# --------------------------------------------------------------------------- #
# Execution view
# --------------------------------------------------------------------------- #


def components(view) -> dict:
    return {component.name: component for component in view.components}


def test_the_view_shows_what_ran_and_what_was_skipped() -> None:
    view = build_view(recorded("B03").response)  # 17 * 23: calculator + small model
    parts = components(view)
    assert [stage.name for stage in view.stages] == ["Estimate", "Plan", "Execute", "Check", "Decide"]
    assert parts["Calculator"].state == "used" and parts["Small model"].state == "used"
    assert parts["Large model"].state == "skipped" and parts["Retrieval"].state == "skipped"
    assert parts["Verifier"].state == "skipped" and parts["Escalation"].state == "skipped"
    assert parts["Feedback"].state == "off"
    assert view.stages[-1].headline == "✓ Accept"
    assert len(stage_latency_rows(view)) == 5


def test_an_escalation_gives_two_lanes_and_a_used_escalation() -> None:
    response = recorded("F14").response
    view = build_view(response)
    parts = components(view)
    assert [lane.route for lane in view.lanes] == ["rag_medium", "verified_large"]
    assert view.lanes[0].decision == "↑ Escalate" and not view.lanes[0].passed
    assert parts["Escalation"].state == "used" and parts["Verifier"].state == "used"
    assert parts["Medium model"].state == "used" and parts["Large model"].state == "used"
    # Execute + Check hold every node's measured latency, verifier included.
    nodes = sum(r.latency_ms for a in response.attempts for r in a.execution.node_results)
    assert view.stages[2].latency_ms + view.stages[3].latency_ms == pytest.approx(nodes, abs=1.0)


def test_a_stopped_answer_is_shown_as_stopped() -> None:
    view = build_view(recorded("F12").response)
    assert view.stages[-1].status == "serious" and view.stages[-1].headline == "■ Stop"
    assert view.stages[3].detail.startswith("not accepted")


def test_a_route_changed_by_feedback_says_so() -> None:
    response = recorded("B01").response
    before = RouteChoice(route_name="direct_small", tier="small")
    after = RouteChoice(route_name="direct_medium", tier="medium")
    decision = FeedbackDecision(
        influenced=True, source="feedback", kinds=["starting_model"], original=before, adjusted=after,
        reason="The small model kept escalating for this kind of query.",
    )
    view = build_view(response.model_copy(update={"feedback": decision}))
    assert view.feedback_state == "changed"
    assert components(view)["Feedback"].state == "used"
    assert "history changed it from direct_small" in view.stages[1].detail
    assert ("Feedback", decision.reason) in view.reasons


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #


def test_the_four_tabs_and_the_benchmark_disclosures_render(page: Any) -> None:
    assert [tab.label for tab in page.tabs] == [
        "Playground", "Competitive benchmark", "Self-optimization", "Models and routes"
    ]
    headers = [header.value for header in page.subheader]
    for title in ("By category", "Rubric marks and manual audit", "Limits of this evidence", "Replay a recorded run"):
        assert title in headers
    html = html_text(page)
    assert "SIMULATED · NOT LIVE MEASUREMENTS." in html
    assert "arguably correct" in html.lower()  # manual audit kept apart from the marks
    assert "1,000-token output cap" in html
    assert "not that NeuroRoute is more accurate" in said(page)


def test_a_live_answer_gets_the_five_stage_view(page: Any) -> None:
    ask(page)
    html = html_text(page)
    for stage in ("1 · Estimate", "2 · Plan", "3 · Execute", "4 · Check", "5 · Decide"):
        assert stage in html
    assert "Answer status" in html and "Reliability score" in html and "Answer model" in html
    assert "learning from past queries is off" in html


def test_the_optimization_tab_shows_whether_feedback_changed_the_route(page: Any) -> None:
    assert "Learning from past queries is off (the default)." in said(page, "info")
    switch_on(page)
    ask(page)
    html = html_text(page)
    assert "Rules decided; history checked, no change" in html
    assert "Rule-based route" in html and "Route used" in html


def test_secrets_and_document_text_are_not_on_the_page(page: Any) -> None:
    ask(page)
    everything = said(page, "markdown", "caption", "info", "warning", "error", "text") + html_text(page)
    assert "test-key-not-real" not in everything
