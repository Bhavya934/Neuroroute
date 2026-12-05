"""Tests for the metrics tracker, the benchmark and the dashboard.

Models and retrieval are test doubles (see ``tests/fakes.py``), so nothing
here calls Groq.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pytest
from fastapi.testclient import TestClient
from rich.console import Console

import app.tracking.benchmark as benchmark_module
from app.config import ModelTier, get_settings
from app.core.pipeline import NeuroRouter
from app.main import app, get_router, get_tracker
from app.models.schemas import NodeType, QueryRequest
from app.tracking.benchmark import (
    BENCHMARK_QUERIES,
    BenchmarkQuery,
    BenchmarkRunner,
    contains_keyword,
    is_correct,
    load_report,
    print_report,
    save_report,
)
from app.tracking.metrics import ESCALATION_MARKER, MetricsTracker, saved_pct
from tests.fakes import FakeLLM, knowledge_base

SIMPLE_Q = "What is the capital of France?"
LOOKUP_Q = "How many requests per minute does the Pro plan allow?"


def confident(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
    """Every model answers every question correctly and confidently."""
    if node_type is NodeType.VERIFIER:
        return "SCORE: 92\nREASON: The answer is correct and complete."
    facts = (
        "Paris. 17 * 23 = 391. The Pro plan allows 600 requests per minute. The trial lasts "
        "21 days. Starter costs $12 and Pro costs $49 per month. A 429 is returned; retry "
        "with exponential backoff. Enterprise starts at $499. The credit is 25% and must be "
        "claimed within 30 days. This answer is long enough to pass the length check for "
        "complex questions as well."
    )
    return f"{facts}\nCONFIDENCE: 93"


def unsure_small_model(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
    """The small model is unsure, so simple queries escalate to the medium model."""
    if node_type is NodeType.VERIFIER:
        return "SCORE: 90\nREASON: Correct."
    if tier is ModelTier.SMALL:
        return "I think it might be Paris, but I am not sure.\nCONFIDENCE: 30"
    return "The capital of France is Paris.\nCONFIDENCE: 95"


def make_router(responder=confident) -> NeuroRouter:
    return NeuroRouter(llm=FakeLLM(responder), retriever=knowledge_base())


# --------------------------------------------------------------------------- #
# Metrics tracker
# --------------------------------------------------------------------------- #


def test_saved_pct() -> None:
    assert saved_pct(20, 100) == pytest.approx(80)
    assert saved_pct(150, 100) == pytest.approx(-50)
    assert saved_pct(1, 0) is None


def test_tracker_records_cost_path_and_models() -> None:
    tracker = MetricsTracker()
    response = make_router().route(QueryRequest(query=LOOKUP_Q))
    record = tracker.record(response)

    assert record.routes == ["rag_small"]
    assert record.path == ["Document retrieval", "Small model (GPT-OSS 20B)"]
    assert record.models_used == [get_settings().get_model(ModelTier.SMALL).model_id]
    assert record.escalations == 0
    assert record.answered and record.accepted
    assert record.cost_usd == pytest.approx(response.total_cost_usd)
    assert record.tokens == response.usage.total_tokens
    assert record.baseline_cost_usd is None and record.cost_saved_pct is None


def test_tracker_marks_escalations_in_the_path() -> None:
    tracker = MetricsTracker()
    record = tracker.record(make_router(unsure_small_model).route(QueryRequest(query=SIMPLE_Q)))

    assert record.escalations == 1
    assert len(record.routes) == 2
    assert ESCALATION_MARKER in record.path


def test_tracker_summary_and_savings_against_the_baseline() -> None:
    tracker = MetricsTracker()
    router = make_router()
    for query in (SIMPLE_Q, LOOKUP_Q):
        tracker.record(router.route(QueryRequest(query=query, compare_with_baseline=True)))
    tracker.record(router.route(QueryRequest(query=SIMPLE_Q)))  # no comparison

    summary = tracker.summary()
    assert summary.requests == 3 and summary.answered == 3 and summary.failed == 0
    assert summary.route_counts == {"direct_small": 2, "rag_small": 1}
    assert summary.level_counts == {"simple": 3}
    assert summary.accepted == 3

    savings = tracker.savings()
    assert savings.compared_requests == 2
    assert savings.neuroroute_cost_usd < savings.baseline_cost_usd
    assert savings.cost_saved_pct == pytest.approx(
        (1 - savings.neuroroute_cost_usd / savings.baseline_cost_usd) * 100
    )
    assert savings.cost_saved_pct > 50  # the small model is far cheaper than the large one
    assert savings.cost_saved_usd == pytest.approx(
        savings.baseline_cost_usd - savings.neuroroute_cost_usd
    )


def test_tracker_counts_failures_and_keeps_them_out_of_the_averages() -> None:
    tracker = MetricsTracker()
    tracker.record(make_router(lambda *_: None).route(QueryRequest(query=SIMPLE_Q)))

    summary = tracker.summary()
    assert summary.requests == 1 and summary.failed == 1 and summary.answered == 0
    assert summary.avg_cost_usd == 0
    assert tracker.savings().cost_saved_pct is None


def test_tracker_drops_the_oldest_records_and_resets() -> None:
    tracker = MetricsTracker(max_records=2)
    router = make_router()
    for _ in range(3):
        tracker.record(router.route(QueryRequest(query=SIMPLE_Q)))
    assert len(tracker) == 2
    tracker.reset()
    assert len(tracker) == 0


def test_tracker_prints_a_summary() -> None:
    tracker = MetricsTracker()
    console = Console(record=True, width=160)
    tracker.print_summary(console)  # empty tracker must not crash
    tracker.record(make_router().route(QueryRequest(query=LOOKUP_Q, compare_with_baseline=True)))
    tracker.print_summary(console)

    text = console.export_text()
    assert "No queries recorded yet" in text
    assert "NeuroRoute vs fixed pipeline" in text
    assert "rag_small" in text


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #


def test_keyword_check_matches_whole_numbers_and_ignores_case() -> None:
    assert contains_keyword("The limit is 600 requests.", "600")
    assert not contains_keyword("The limit is 600 requests.", "60")
    assert contains_keyword("Up to 250,000 per day", "250000")
    assert contains_keyword("the capital is PARIS", "Paris")
    assert is_correct("anything", []) is None
    assert is_correct(None, ["Paris"]) is False
    assert is_correct("Paris and 391", ["paris", "391"]) is True


def test_benchmark_set_covers_every_category() -> None:
    categories = {item.category for item in BENCHMARK_QUERIES}
    assert categories == {"simple", "moderate", "complex", "high_risk"}
    assert len(BENCHMARK_QUERIES) >= 10
    assert len({item.id for item in BENCHMARK_QUERIES}) == len(BENCHMARK_QUERIES)


def test_benchmark_compares_both_pipelines_on_every_query() -> None:
    seen = []
    report = BenchmarkRunner(make_router()).run(on_progress=lambda done, total, row: seen.append(done))
    summary = report.summary

    assert seen == list(range(1, len(BENCHMARK_QUERIES) + 1))
    assert summary.queries == summary.compared == len(BENCHMARK_QUERIES)
    assert summary.failed == 0
    # Cheap routes for easy queries make NeuroRoute cheaper overall.
    assert summary.neuroroute.avg_cost_usd < summary.baseline.avg_cost_usd
    assert summary.cost_saved_pct is not None and summary.cost_saved_pct > 0
    # Eight queries have expected keywords, and the scripted model gets them right.
    assert summary.neuroroute.checkable == summary.baseline.checkable == 8
    assert summary.neuroroute.accuracy_pct == 100
    assert set(summary.by_category) == {"simple", "moderate", "complex", "high_risk"}
    assert sum(summary.route_counts.values()) == summary.compared

    high_risk = [row for row in report.rows if row.category == "high_risk"]
    assert len(high_risk) == 2
    assert all(row.risk == "high" for row in high_risk)
    assert all(row.route in ("verified_large", "large+verifier") for row in high_risk)


def test_benchmark_reports_a_failed_query_without_stopping() -> None:
    queries = [
        BenchmarkQuery(id="A", category="simple", query=SIMPLE_Q, expected_keywords=["Paris"]),
        BenchmarkQuery(id="B", category="simple", query=LOOKUP_Q, expected_keywords=["600"]),
    ]

    def fails_on_lookup(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        return None if "requests per minute" in prompt else "Paris.\nCONFIDENCE: 95"

    report = BenchmarkRunner(make_router(fails_on_lookup), queries).run()

    assert [row.compared for row in report.rows] == [True, False]
    assert report.rows[1].error
    assert report.summary.compared == 1 and report.summary.failed == 1
    assert report.summary.neuroroute.correct == 1


def test_benchmark_report_round_trips_through_json(tmp_path: Path) -> None:
    queries = [BenchmarkQuery(id="A", category="simple", query=SIMPLE_Q, expected_keywords=["Paris"])]
    report = BenchmarkRunner(make_router(), queries).run()

    path = save_report(report, tmp_path / "results" / "benchmark.json")
    loaded = load_report(path)

    assert loaded is not None
    assert loaded.model_dump() == report.model_dump()
    assert load_report(tmp_path / "missing.json") is None
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert load_report(tmp_path / "broken.json") is None

    console = Console(record=True, width=200)
    print_report(loaded, console)
    assert "Average cost" in console.export_text()


# --------------------------------------------------------------------------- #
# API endpoints
# --------------------------------------------------------------------------- #


@pytest.fixture
def client() -> Iterator[TestClient]:
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_metrics_endpoint_reports_routed_queries(client: TestClient) -> None:
    tracker = MetricsTracker()
    app.dependency_overrides[get_router] = make_router
    app.dependency_overrides[get_tracker] = lambda: tracker

    assert client.get("/metrics").json()["summary"]["requests"] == 0
    reply = client.post("/route", json={"query": LOOKUP_Q, "compare_with_baseline": True})
    assert reply.status_code == 200

    body = client.get("/metrics").json()
    assert body["summary"]["requests"] == 1
    assert body["summary"]["savings"]["compared_requests"] == 1
    assert body["recent"][0]["routes"] == ["rag_small"]


def test_benchmark_endpoint(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark_module, "DEFAULT_RESULTS_PATH", tmp_path / "benchmark.json")
    assert client.get("/benchmark").status_code == 404

    queries = [BenchmarkQuery(id="A", category="simple", query=SIMPLE_Q, expected_keywords=["Paris"])]
    save_report(BenchmarkRunner(make_router(), queries).run())
    body = client.get("/benchmark").json()
    assert body["summary"]["queries"] == 1
    assert body["rows"][0]["correct"] is True


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #

DASHBOARD = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


@pytest.fixture
def dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The dashboard with scripted models, a fake key and an empty results folder."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    import app.core.pipeline as pipeline_module

    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.delenv("ADMIN_CONTROLS", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline_module, "NeuroRouter", lambda *args, **kwargs: make_router())
    monkeypatch.setattr(benchmark_module, "DEFAULT_RESULTS_PATH", tmp_path / "benchmark.json")
    st.cache_resource.clear()
    yield streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    st.cache_resource.clear()
    get_settings.cache_clear()


def test_dashboard_renders_before_any_query(dashboard) -> None:
    dashboard.run()
    assert not dashboard.exception
    assert len(dashboard.tabs) == 4
    assert any("No quick-check results yet" in caption.value for caption in dashboard.caption)


def test_dashboard_routes_a_query_and_shows_the_comparison(dashboard) -> None:
    dashboard.run()
    dashboard.text_area(key="query_text").set_value(LOOKUP_Q)
    next(button for button in dashboard.button if button.label == "Run").click()
    dashboard.run()

    assert not dashboard.exception
    page = " ".join(str(element.value) for element in dashboard.markdown)
    assert "600 requests per minute" in page
    assert "fixed pipeline always uses retrieval and the large model" in page
    assert [header.value for header in dashboard.subheader][:4] == [
        "Answer",
        "Sources",
        "Path taken",
        "NeuroRoute vs fixed pipeline",
    ]


def test_dashboard_runs_the_benchmark_and_shows_results(
    dashboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    dashboard.run()
    # Visitors cannot start the live quick check; an administrator can.
    assert not any(button.label == "Run benchmark" for button in dashboard.button)
    monkeypatch.setenv("ADMIN_CONTROLS", "1")
    get_settings.cache_clear()
    dashboard.run()
    next(button for button in dashboard.button if button.label == "Run benchmark").click()
    dashboard.run()

    assert not dashboard.exception
    assert any("Benchmark finished" in message.value for message in dashboard.success)
    assert benchmark_module.DEFAULT_RESULTS_PATH.is_file()
    assert not any("No benchmark results yet" in info.value for info in dashboard.info)


def test_dashboard_warns_when_a_high_risk_answer_could_not_be_verified(
    dashboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    import app.core.pipeline as pipeline_module

    def broken_verifier(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        return None if node_type is NodeType.VERIFIER else confident(tier, prompt, node_type)

    monkeypatch.setattr(
        pipeline_module, "NeuroRouter", lambda *args, **kwargs: make_router(broken_verifier)
    )
    st.cache_resource.clear()
    dashboard.run()
    dashboard.text_area(key="query_text").set_value(
        "What is the maximum safe daily dose of ibuprofen for an adult?"
    )
    next(button for button in dashboard.button if button.label == "Run").click()
    dashboard.run()

    assert not dashboard.exception
    warnings = " ".join(str(warning.value) for warning in dashboard.warning)
    assert "Unverified answer" in warnings and "must be verified" in warnings
