"""The dashboard's "Learn from past queries" switch and "Historical feedback" section.

The real dashboard script runs through Streamlit's test harness with scripted
model replies and canned documents. Nothing here calls Groq.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest

import app.tracking.benchmark as benchmark_module
from app.config import ModelTier, get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import NodeType
from tests.fakes import FakeLLM, knowledge_base

DASHBOARD = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
LOOKUP_Q = "How many requests per minute does the Pro plan allow?"


class Models:
    """Scripted models. The small model can be made unsure."""

    def __init__(self) -> None:
        self.small_is_unsure = False

    def __call__(self, tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 92\nREASON: Supported."
        if tier is ModelTier.SMALL and self.small_is_unsure:
            return "It might be a few hundred, but I am not sure.\nCONFIDENCE: 30"
        return (
            "The Pro plan allows 600 requests per minute and 250,000 requests per day, as the "
            "plan documentation states.\nCONFIDENCE: 94"
        )


@pytest.fixture
def models() -> Models:
    return Models()


@pytest.fixture
def router(models: Models) -> NeuroRouter:
    get_settings.cache_clear()
    return NeuroRouter(llm=FakeLLM(models), retriever=knowledge_base())


@pytest.fixture
def page(router: NeuroRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    import app.core.pipeline as pipeline_module

    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.delenv("FEEDBACK_OPTIMIZATION", raising=False)
    monkeypatch.delenv("ADMIN_CONTROLS", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline_module, "NeuroRouter", lambda *args, **kwargs: router)
    monkeypatch.setattr(benchmark_module, "DEFAULT_RESULTS_PATH", tmp_path / "benchmark.json")
    st.cache_resource.clear()
    dashboard = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=120)
    dashboard.run()
    assert not dashboard.exception
    yield dashboard
    st.cache_resource.clear()
    get_settings.cache_clear()


def ask(page: Any, question: str = LOOKUP_Q) -> Any:
    page.text_area(key="query_text").set_value(question)
    next(button for button in page.button if button.label == "Run").click()
    page.run()
    assert not page.exception
    return page


def switch_on(page: Any) -> Any:
    page.toggle(key="feedback_on").set_value(True)
    page.run()
    assert not page.exception
    return page


def keys(page: Any) -> set:
    return {button.key for button in page.button}


def said(page: Any, *kinds: str) -> str:
    kinds = kinds or ("markdown", "caption")
    return " | ".join(str(element.value) for kind in kinds for element in getattr(page, kind))


def test_learning_is_off_by_default_and_then_nothing_is_shown_or_recorded(
    page: Any, router: NeuroRouter
) -> None:
    assert page.toggle(key="feedback_on").value is False
    assert "reset-feedback" not in keys(page)

    ask(page)

    assert "Historical feedback" not in [header.value for header in page.subheader]
    assert not {"verdict-correct", "verdict-wrong"} & keys(page)
    assert "feedback optimizer" not in said(page).lower()
    state = router.feedback.snapshot()
    assert state.observations == 0 and state.decisions == 0


def test_switched_on_it_explains_a_rule_based_decision_and_takes_a_verdict(
    page: Any, router: NeuroRouter
) -> None:
    switch_on(page)
    # The shared history may only be cleared by an administrator (ADMIN_CONTROLS=1).
    assert "reset-feedback" not in keys(page)

    ask(page)

    assert "Historical feedback" in [header.value for header in page.subheader]
    text = said(page)
    assert "**Rule-based decision.**" in text and "Only 0 of the 8 recent observations" in text
    assert "a heuristic, not proof that an answer was right" in text
    assert {"verdict-correct", "verdict-wrong"} <= keys(page)
    assert router.feedback.snapshot().observations == 1

    page.button(key="verdict-correct").click()
    page.run()

    assert not page.exception
    assert "Recorded as verified correct." in said(page, "caption")
    row = router.feedback.snapshot().strategies[0]
    assert (row.verified_total, row.verified_correct) == (1, 1)


def test_a_feedback_driven_decision_is_shown_as_one_and_the_history_can_be_reset(
    page: Any, router: NeuroRouter, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ADMIN_CONTROLS", "1")  # resetting is an administrator control
    get_settings.cache_clear()
    models.small_is_unsure = True
    switch_on(page)
    assert "reset-feedback" in keys(page)
    for _ in range(8):
        ask(page)
        assert "**Rule-based decision.**" in said(page, "markdown")

    ask(page)

    text = said(page)
    assert "**Feedback-driven decision.**" in text and "escalated" in text
    assert "medium model" in text
    assert router.feedback.snapshot().adjustments == 1

    page.button(key="reset-feedback").click()
    page.run()

    assert not page.exception
    assert "Optimization history cleared." in said(page, "caption")
    state = router.feedback.snapshot()
    assert state.observations == 0 and state.adjustments == 0


def tables(page: Any) -> list:
    return [element.value for element in page.dataframe]


def test_the_optimization_tab_shows_preferences_and_policy_changes_from_runtime_state(
    page: Any, router: NeuroRouter, models: Models
) -> None:
    switch_on(page)
    assert "**Active routing preferences**" in said(page)
    assert "None: every kind of query starts on the model the rules choose." in said(page)
    assert "No policy change yet." in said(page)
    assert "Learning from past queries: **on** for this session" in said(page)

    models.small_is_unsure = True
    for _ in range(9):
        ask(page)

    state = router.feedback.snapshot()
    assert len(state.preferences) == 1  # the page shows what the optimizer holds
    preferences = next(table for table in tables(page) if "Preferred start" in table.columns)
    assert preferences["Rule-based start"].tolist() == ["small model"]
    assert preferences["Preferred start"].tolist() == ["medium model"]
    assert preferences["Status"].tolist() == ["in force"]
    changes = next(table for table in tables(page) if "Change" in table.columns)
    assert changes["Change"].tolist() == ["Preference started"]
    assert changes["Reason"].tolist() == [state.events[0].reason]
    assert LOOKUP_Q not in " ".join(str(table.to_dict()) for table in tables(page) if "Change" in table.columns)
