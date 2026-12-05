"""Tests that the benchmark hides nothing: waiting, failures, retries and fallbacks.

Every provider response is scripted. Nothing calls the real API.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional

import httpx
import pytest
from rich.console import Console

import app.tracking.benchmark as benchmark_module
from app.config import ModelTier, get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import NodeResult, NodeStatus, NodeType
from app.tracking.benchmark import BenchmarkQuery, BenchmarkRunner, print_report
from tests.fakes import Failure, FakeLLM, knowledge_base
from tests.test_integration import COMPLEX_Q, SIMPLE_Q, confident
from tests.test_live_reliability import completion, error_response, sdk_client, unavailable

LOOKUP_Q = "How many requests per minute does the Pro plan allow?"
QUERIES = [
    BenchmarkQuery(id="A", category="simple", query=SIMPLE_Q, expected_keywords=[]),
    BenchmarkQuery(id="B", category="simple", query=LOOKUP_Q, expected_keywords=[]),
    BenchmarkQuery(id="C", category="complex", query=COMPLEX_Q, expected_keywords=[]),
]


def run(responder: Any = confident, queries: Optional[List[BenchmarkQuery]] = None, **options: Any):
    router = NeuroRouter(llm=FakeLLM(responder), retriever=knowledge_base())
    return BenchmarkRunner(router, queries or QUERIES).run(**options)


def printed(report: Any) -> str:
    console = Console(record=True, width=240)
    print_report(report, console)
    return console.export_text()


# --------------------------------------------------------------------------- #
# Waiting is kept apart from measured latency
# --------------------------------------------------------------------------- #


def test_pause_between_queries_is_reported_separately_and_not_counted_as_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: List[float] = []
    real_sleep = time.sleep

    def recording_sleep(seconds: float) -> None:
        waits.append(seconds)
        real_sleep(seconds)

    monkeypatch.setattr(benchmark_module.time, "sleep", recording_sleep)
    report = run(pause_s=0.2)

    assert waits == [0.2, 0.2]  # between queries only, not after the last one
    assert report.paused_s >= 0.4
    assert report.duration_s >= report.paused_s  # wall-clock time includes the waiting
    # No latency figure, on either pipeline, contains any of the waiting.
    measured_ms = sum((row.latency_ms or 0) + (row.baseline_latency_ms or 0) for row in report.rows)
    assert measured_ms < 200
    assert all(row.compared for row in report.rows)

    text = printed(report)
    assert "Wall-clock time:" in text and "deliberate waiting between queries" in text
    assert "never include that waiting" in text


def test_no_pause_means_no_waiting_is_reported() -> None:
    report = run()
    assert report.paused_s == 0
    assert report.summary.failed == report.summary.failed_calls == report.summary.retried_calls == 0
    assert report.summary.failures == {}


# --------------------------------------------------------------------------- #
# Failures and fallbacks are recorded, on both pipelines
# --------------------------------------------------------------------------- #


def test_unavailable_large_model_is_recorded_for_both_pipelines() -> None:
    report = run(unavailable(ModelTier.LARGE))
    simple, lookup, hard = report.rows
    summary = report.summary

    # Queries that never needed the large model on the routed side still lose
    # their baseline (the fixed pipeline always uses it), and say why.
    for row in (simple, lookup):
        assert not row.compared and row.fallbacks == 0
        assert "The fixed pipeline produced no answer: Simulated rate_limit" in (row.error or "")

    # The routed side fell back; that is recorded, not passed off as a normal answer.
    assert hard.fallbacks == 1 and hard.answer_status == "accepted"
    assert "fall back to the medium model" in (hard.fallback_reason or "")
    assert any("attempt 1 answer" in failure for failure in hard.failed_calls)
    assert any(failure.startswith("baseline answer:") for failure in hard.failed_calls)
    assert not hard.compared  # no baseline to compare with

    # Nothing is dropped silently: every excluded query is listed with its reason,
    # and neither pipeline keeps a number the other one lacks.
    assert summary.queries == 3 and summary.compared == 0 and summary.failed == 3
    assert set(summary.failures) == {"A", "B", "C"}
    assert summary.fallback_queries == 1
    assert summary.failed_calls == 4  # one routed large call + three baseline calls
    assert summary.neuroroute.total_cost_usd == summary.baseline.total_cost_usd == 0

    text = printed(report)
    assert "Failed queries: 3 of 3" in text and "fallback answers: 1" in text
    assert "C: fallback answer." in text


def test_recovered_failure_is_recorded_even_when_the_query_is_compared() -> None:
    state = {"failed_once": False}

    def medium_fails_once(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if tier is ModelTier.MEDIUM and not state["failed_once"]:
            state["failed_once"] = True
            return Failure("server_error", "Simulated outage on the medium model")
        return confident(tier, prompt, node_type)

    # The verifier (medium) fails once; the answer and the baseline both succeed.
    report = run(medium_fails_once, [QUERIES[2]])
    row = report.rows[0]

    assert row.compared and row.error is None
    assert row.failed_calls == [
        "attempt 1 verify (openai/gpt-oss-120b): Simulated outage on the medium model"
    ]
    assert report.summary.failed == 0 and report.summary.failed_calls == 1
    assert "C: failed call - attempt 1 verify" in printed(report)


def test_run_without_an_answer_is_a_failure_not_a_free_result() -> None:
    base = get_settings()
    settings = base.model_copy(
        update={"budget": base.budget.model_copy(update={"max_cost_usd": 0.0000001})}
    )
    router = NeuroRouter(settings=settings, llm=FakeLLM(confident), retriever=knowledge_base())
    report = BenchmarkRunner(router, [QUERIES[0]], settings=settings).run()
    row = report.rows[0]

    assert (row.error or "").startswith("NeuroRoute produced no answer (budget_exhausted)")
    assert not row.compared and row.cost_usd is None and row.cost_saved_pct is None
    assert report.summary.failed == 1 and report.summary.cost_saved_pct is None
    assert "A" in report.summary.failures


# --------------------------------------------------------------------------- #
# Retries are counted
# --------------------------------------------------------------------------- #


def test_client_reports_how_many_http_requests_a_call_needed() -> None:
    sent: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == 1:
            return error_response(429, "Rate limit reached.", **{"retry-after-ms": "1"})
        return completion()

    client = sdk_client(handler)
    retried = client.generate(ModelTier.SMALL, "hello")
    direct = client.generate(ModelTier.SMALL, "hello again")

    assert retried.status is NodeStatus.SUCCESS and retried.http_attempts == 2
    assert direct.status is NodeStatus.SUCCESS and direct.http_attempts == 1
    assert len(sent) == 3


def test_retried_calls_are_counted_for_both_pipelines_and_flagged() -> None:
    class RetryingLLM(FakeLLM):
        """Every large-model call needed a second HTTP request."""

        def generate(self, tier: ModelTier, prompt: str, **options: Any) -> NodeResult:  # type: ignore[override]
            result = super().generate(tier, prompt, **options)
            attempts = 2 if tier is ModelTier.LARGE else 1
            return result.model_copy(update={"http_attempts": attempts})

    router = NeuroRouter(llm=RetryingLLM(confident), retriever=knowledge_base())
    report = BenchmarkRunner(router, QUERIES).run()
    simple, lookup, hard = report.rows

    assert simple.retried_calls == 0 and simple.baseline_retried_calls == 1
    assert hard.retried_calls == 1 and hard.baseline_retried_calls == 1
    assert report.summary.retried_calls == 4  # three baseline calls + one routed call
    assert all(row.compared for row in report.rows)  # retried is not the same as failed

    text = printed(report)
    assert "calls retried by the SDK: 4" in text
    assert "calls the SDK retried do include its wait between tries" in text
