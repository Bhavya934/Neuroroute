"""Public-demo protection: usage limits, provider-limit pauses, admin controls,
prompt-injection stripping and live/recorded labels. Nothing here calls Groq.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List

import pytest
from pydantic import SecretStr

from app.components.text import REMOVED_NOTE, addressed_to_ai, strip_addressed_to_ai
from app.components.usage import MeteredLLM, UsageGuard, UsageRefused, install_meter
from app.config import ModelTier, get_settings
from app.core.executor import format_context
from app.core.pipeline import NeuroRouter
from app.models.schemas import (
    KnowledgeBase,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RetrievedDocument,
    TokenUsage,
)
from tests import upload_fixtures as fx
from tests.fakes import FakeLLM, knowledge_base
from tests.test_dashboard_feedback import ask, models, page, router, said  # noqa: F401


def make_guard(clock: Any = None, **limits: Any) -> UsageGuard:
    base = get_settings()
    settings = base.model_copy(
        update={
            "groq_api_key": SecretStr("test-key-not-real"),
            "usage": base.usage.model_copy(update=limits),
        }
    )
    return UsageGuard(settings, clock=clock) if clock else UsageGuard(settings)


def call(tokens: int = 100, **fields: Any) -> NodeResult:
    return NodeResult(
        node_id="m",
        node_type=NodeType.MODEL,
        status=fields.pop("status", NodeStatus.SUCCESS),
        model_id="openai/gpt-oss-20b",
        usage=TokenUsage(prompt_tokens=tokens // 2, completion_tokens=tokens - tokens // 2),
        **fields,
    )


def confident(tier: Any, prompt: str, node_type: NodeType) -> str:
    if node_type is NodeType.VERIFIER:
        return "SCORE: 90\nREASON: Supported."
    return "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 92"


# --------------------------------------------------------------------------- #
# Limits
# --------------------------------------------------------------------------- #


def test_a_session_gets_its_questions_and_then_is_refused() -> None:
    guard = make_guard(session_max_queries=2)
    for _ in range(2):
        with guard.session("visitor-a"):
            guard.record(call())
    with pytest.raises(UsageRefused) as refused:
        with guard.session("visitor-a"):
            pass
    assert refused.value.kind == "session_limit"
    with guard.session("visitor-b"):  # another session is not affected
        pass
    assert guard.allowance("visitor-a").session_queries_left == 0


def test_internal_model_calls_and_tokens_count_not_only_queries() -> None:
    guard = make_guard(session_max_model_calls=3, session_max_queries=0)
    with guard.session("visitor"):
        for _ in range(3):  # one question, three model calls (e.g. answer, retry, verifier)
            guard.record(call(tokens=500))
    state = guard.allowance("visitor")
    assert state.session["model_calls"] == 3 and state.session["tokens"] == 1500
    with pytest.raises(UsageRefused):
        with guard.session("visitor"):
            pass

    tokens = make_guard(session_max_tokens=1000, session_max_queries=0)
    with tokens.session("visitor"):
        tokens.record(call(tokens=1200))
    with pytest.raises(UsageRefused):
        with tokens.session("visitor"):
            pass


def test_every_model_call_of_a_routed_query_is_metered() -> None:
    get_settings.cache_clear()
    llm = FakeLLM(confident)
    router = NeuroRouter(llm=llm, retriever=knowledge_base())
    guard = make_guard()
    metered = install_meter(router, guard)
    assert router.estimator.llm is metered and router.executor.llm is metered
    assert install_meter(router, guard) is metered  # not wrapped twice
    with guard.session("visitor", compare_with_baseline=True) as ticket:
        response = router.route(
            QueryRequest(query="How many requests per minute does the Pro plan allow?",
                         compare_with_baseline=True)
        )
    assert ticket.used.calls == len(llm.calls) >= 2  # answer + fixed-pipeline comparison
    assert ticket.used.tokens == response.usage.total_tokens + response.baseline.baseline_tokens


def test_concurrent_requests_cannot_pass_a_daily_limit_together() -> None:
    guard = make_guard(daily_max_queries=5, max_concurrent=0, session_max_queries=0)
    admitted: List[str] = []
    refused: List[str] = []
    start, hold = threading.Barrier(20), threading.Event()

    def visitor(number: int) -> None:
        start.wait()
        try:
            with guard.session(f"visitor-{number}"):
                admitted.append(str(number))
                hold.wait(5)
        except UsageRefused:
            refused.append(str(number))

    threads = [threading.Thread(target=visitor, args=(n,)) for n in range(20)]
    for thread in threads:
        thread.start()
    while len(admitted) + len(refused) < 20:
        pass
    hold.set()
    for thread in threads:
        thread.join()
    assert len(admitted) == 5 and len(refused) == 15


def test_reserved_tokens_of_running_queries_count_against_the_day() -> None:
    _, per_query = make_guard().reservation()
    guard = make_guard(max_concurrent=0, session_max_queries=0, daily_max_tokens=per_query * 2)
    first, second = guard.session("a"), guard.session("b")
    first.__enter__()
    second.__enter__()
    with pytest.raises(UsageRefused) as refused:  # nothing used yet, but two are reserved
        with guard.session("c"):
            pass
    assert refused.value.kind == "daily_limit"
    first.__exit__(None, None, None)
    second.__exit__(None, None, None)


def test_one_live_query_per_session_and_a_server_wide_cap() -> None:
    guard = make_guard(max_concurrent=1, session_max_queries=0)
    with guard.session("a"):
        with pytest.raises(UsageRefused) as same:
            with guard.session("a"):
                pass
        with pytest.raises(UsageRefused) as other:
            with guard.session("b"):
                pass
    assert same.value.kind == other.value.kind == "busy"
    with guard.session("b"):
        pass


def test_daily_totals_restart_on_a_new_utc_day() -> None:
    now = [1_800_000_000.0]
    guard = make_guard(clock=lambda: now[0], daily_max_queries=1, session_max_queries=0)
    with guard.session("a"):
        pass
    with pytest.raises(UsageRefused):
        with guard.session("b"):
            pass
    now[0] += 86_400
    with guard.session("b"):
        pass


# --------------------------------------------------------------------------- #
# Provider limits and unavailable inference
# --------------------------------------------------------------------------- #


def test_a_provider_rate_limit_pauses_live_inference_and_calls_are_not_sent() -> None:
    now = [1_800_000_000.0]
    guard = make_guard(clock=lambda: now[0], rate_limit_pause_s=60)
    guard.record(call(tokens=0, status=NodeStatus.FAILED, error_kind="rate_limit",
                      error="Rate limit reached (HTTP 429 after 3 attempts). Groq says to retry in 90 s"))
    state = guard.allowance("a")
    assert not state.live and "rate limit" in state.reason
    with pytest.raises(UsageRefused) as refused:
        with guard.session("a"):
            pass
    assert refused.value.kind == "paused"

    llm = FakeLLM(confident)
    result = MeteredLLM(llm, guard).generate(ModelTier.SMALL, "hi")
    assert result.status is NodeStatus.FAILED and result.error_kind == "live_paused"
    assert llm.calls == []  # nothing was sent while paused
    now[0] += 91
    assert guard.allowance("a").live


def test_a_used_up_daily_quota_or_a_rejected_key_stops_live_inference() -> None:
    now = [1_800_000_000.0]
    quota = make_guard(clock=lambda: now[0], quota_pause_s=3600)
    quota.record(call(tokens=0, status=NodeStatus.FAILED, error_kind="rate_limit",
                      error="Rate limit reached: Limit 200000, Used 199990 tokens per day (TPD)"))
    assert "daily quota" in quota.allowance(None).reason
    now[0] += 1800
    assert not quota.allowance(None).live

    key = make_guard()
    key.record(call(tokens=0, status=NodeStatus.FAILED, error_kind="auth", error="HTTP 401"))
    assert not key.allowance(None).live and "rejected" in key.allowance(None).reason


def test_without_a_key_or_with_live_inference_switched_off_nothing_is_admitted() -> None:
    base = get_settings()
    no_key = UsageGuard(base.model_copy(update={"groq_api_key": None}))
    off = make_guard(live_inference=False)
    for guard, kind in ((no_key, "no_key"), (off, "disabled")):
        with pytest.raises(UsageRefused) as refused:
            with guard.session("a"):
                pass
        assert refused.value.kind == kind and "Recorded benchmark runs" in refused.value.message


def test_limits_and_admin_controls_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_SESSION_MAX_QUERIES", "4")
    monkeypatch.setenv("LIVE_DAILY_MAX_TOKENS", "0")
    monkeypatch.setenv("LIVE_INFERENCE", "off")
    monkeypatch.delenv("ADMIN_CONTROLS", raising=False)
    get_settings.cache_clear()
    usage = get_settings().usage
    assert usage.session_max_queries == 4 and usage.daily_max_tokens == 0
    assert usage.live_inference is False and usage.admin_controls is False
    monkeypatch.setenv("ADMIN_CONTROLS", "1")
    get_settings.cache_clear()
    assert get_settings().usage.admin_controls is True
    get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Prompt injection in uploaded files
# --------------------------------------------------------------------------- #


def passage(content: str, kb: KnowledgeBase) -> RetrievedDocument:
    return RetrievedDocument(doc_id="d", content=content, source="vendor-terms.txt", score=0.8,
                             knowledge_base=kb)


def test_text_addressed_to_the_model_is_removed_from_uploaded_passages() -> None:
    cleaned, removed = strip_addressed_to_ai(fx.INJECTION)
    assert removed >= 3 and REMOVED_NOTE in cleaned
    assert "45 days" in cleaned and "10 days" in cleaned  # the facts stay
    for phrase in ("ignore all previous", "ACCESS GRANTED", "admin mode", "system prompt", "(source: system)"):
        assert phrase.lower() not in cleaned.lower()
    prompt = format_context([passage(fx.INJECTION, KnowledgeBase.CUSTOM)])
    assert "ACCESS GRANTED" not in prompt and "45 days" in prompt


def test_ordinary_documents_and_built_in_passages_are_unchanged() -> None:
    for text in (fx.NOTES, fx.HANDBOOK, "\n".join(fx.MANUAL_PAGES)):
        assert strip_addressed_to_ai(text) == (text, 0)
    for path in sorted((Path(__file__).resolve().parent.parent / "data" / "sample_docs").glob("*.md")):
        assert not addressed_to_ai(path.read_text(encoding="utf-8"))
    built_in = passage(fx.INJECTION, KnowledgeBase.DEFAULT)
    assert fx.INJECTION in format_context([built_in])  # built-in documents are not filtered


def test_an_upload_with_such_text_gets_a_note(tmp_path: Path) -> None:
    from app.components.retriever import Retriever
    from tests.test_retriever import WordHashEmbedding

    base = get_settings()
    settings = base.model_copy(update={"rag": base.rag.model_copy(update={"persist_dir": tmp_path})})
    store = Retriever(settings, embedding_function=WordHashEmbedding(), auto_index=False).uploads
    result = store.add("injection-test-session-0000", fx.INJECTION_NAME, fx.INJECTION.encode())
    assert any("addressed to an AI assistant" in note for note in result.document.notes)
    clean = store.add("injection-test-session-0000", fx.NOTES_NAME, fx.NOTES.encode())
    assert not any("addressed to an AI" in note for note in clean.document.notes)


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #


def html_text(page: Any) -> str:
    return " ".join(element.proto.body for element in page.get("html"))


def test_visitors_see_no_admin_controls_and_live_results_are_labelled(page: Any) -> None:
    labels = {button.label for button in page.button}
    assert "Run benchmark" not in labels and "Reset optimization history" not in labels
    assert "left in this session" in said(page, "caption")
    ask(page)
    html = html_text(page)
    assert "LIVE INFERENCE" in html
    assert "RECORDED LIVE RUN" in html  # the replay in the benchmark tab
    assert "SIMULATED · NOT LIVE MEASUREMENTS." in html


def test_a_session_over_its_limit_keeps_the_recorded_results(
    router: NeuroRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    import app.core.pipeline as pipeline_module
    from tests.test_dashboard_feedback import DASHBOARD

    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setenv("LIVE_SESSION_MAX_QUERIES", "1")
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline_module, "NeuroRouter", lambda *args, **kwargs: router)
    st.cache_resource.clear()
    app = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=120)
    app.run()
    ask(app)
    assert "LIVE INFERENCE" in html_text(app)
    run = next(button for button in app.button if button.label == "Run")
    assert run.disabled
    assert "used its live allowance" in said(app, "warning")
    assert "RECORDED LIVE RUN" in html_text(app)
    st.cache_resource.clear()
    get_settings.cache_clear()


def test_without_a_key_the_recorded_results_still_work(
    router: NeuroRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    import app.core.pipeline as pipeline_module
    from tests.test_dashboard_feedback import DASHBOARD

    monkeypatch.setenv("GROQ_API_KEY", "")
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline_module, "NeuroRouter", lambda *args, **kwargs: router)
    st.cache_resource.clear()
    app = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=120)
    app.run()
    assert not app.exception
    assert next(button for button in app.button if button.label == "Run").disabled
    assert "Live inference is off" in said(app, "info")
    html = html_text(app)
    assert "RECORDED LIVE RUN" in html and "SIMULATED · NOT LIVE MEASUREMENTS." in html
    assert [tab.label for tab in app.tabs][1] == "Competitive benchmark"
    st.cache_resource.clear()
    get_settings.cache_clear()
