"""The dashboard's document panel and Sources section, driven through Streamlit's test harness.

The real dashboard script runs with scripted model replies and the real local
embedding model over a temporary database, so nothing here calls Groq. The
module is skipped when the embedding model has not been downloaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

import app.tracking.benchmark as benchmark_module
from app.components.retriever import Retriever
from app.config import get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import KnowledgeBase
from tests import upload_fixtures as fx
from tests.fakes import FakeLLM
from tests.test_upload_routing import BATTERY_Q, scripted

_MODEL_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
pytestmark = pytest.mark.skipif(
    not _MODEL_DIR.exists(), reason="the local embedding model is not downloaded"
)

DASHBOARD = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
FILES = [
    (fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"), "text/markdown"),
    (fx.MANUAL_NAME, fx.manual_pdf(), "application/pdf"),
    (fx.NOTES_NAME, fx.NOTES.encode("utf-8"), "text/plain"),
]


@pytest.fixture(scope="module")
def router(tmp_path_factory) -> NeuroRouter:
    """One router for the module: scripted models, real retrieval, temporary database."""
    base = get_settings()
    rag = base.rag.model_copy(update={"persist_dir": tmp_path_factory.mktemp("dashboard") / "chroma"})
    settings = base.model_copy(update={"rag": rag})
    return NeuroRouter(settings, llm=FakeLLM(scripted), retriever=Retriever(settings))


@pytest.fixture
def new_session(router: NeuroRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A function that opens the dashboard as a new browser session."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    import app.core.pipeline as pipeline_module

    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    get_settings.cache_clear()
    monkeypatch.setattr(pipeline_module, "NeuroRouter", lambda *args, **kwargs: router)
    monkeypatch.setattr(benchmark_module, "DEFAULT_RESULTS_PATH", tmp_path / "benchmark.json")
    st.cache_resource.clear()

    def open_dashboard() -> Any:
        page = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=120)
        page.run()
        assert not page.exception
        return page

    yield open_dashboard
    st.cache_resource.clear()
    get_settings.cache_clear()


def upload(page: Any, files: List[tuple]) -> Any:
    page.file_uploader[0].set_value(files)
    page.run()
    assert not page.exception
    return page


def ask(page: Any, question: str, knowledge_base: KnowledgeBase) -> Any:
    page.radio(key="knowledge_base").set_value(knowledge_base)
    page.text_area(key="query_text").set_value(question)
    next(button for button in page.button if button.label == "Run").click()
    page.run()
    assert not page.exception
    return page


def said(page: Any, *kinds: str) -> str:
    kinds = kinds or ("markdown", "caption", "info", "warning", "success", "error", "text")
    return " | ".join(str(element.value) for kind in kinds for element in getattr(page, kind))


def remove_buttons(page: Any) -> int:
    return sum(1 for button in page.button if button.label == "Remove")


def documents_title(page: Any) -> str:
    return next(expander.label for expander in page.expander if expander.label.startswith("Your documents"))


def test_the_panel_offers_three_knowledge_bases_and_starts_empty(new_session) -> None:
    page = new_session()

    radio = page.radio(key="knowledge_base")
    assert radio.value is KnowledgeBase.DEFAULT and len(radio.options) == 3
    assert documents_title(page) == "Your documents · 0 of 5 · 0 passages indexed"
    assert page.file_uploader[0].accept_multiple_files
    assert sorted(page.file_uploader[0].allowed_type) == [".md", ".pdf", ".txt"]
    assert "No documents yet" in said(page, "caption")
    assert "Your documents: none uploaded" in said(page, "markdown")
    assert remove_buttons(page) == 0


def test_uploaded_files_are_indexed_listed_and_counted(new_session) -> None:
    page = upload(new_session(), FILES)

    messages = said(page, "success")
    assert f"{fx.HANDBOOK_NAME} indexed: 4 passages." in messages
    assert f"{fx.MANUAL_NAME} indexed: 3 passages." in messages
    assert f"{fx.NOTES_NAME} indexed: 1 passage." in messages
    assert documents_title(page) == "Your documents · 3 of 5 · 8 passages indexed"
    assert "Your documents: 3 uploaded" in said(page, "markdown")
    assert remove_buttons(page) == 3
    # The upload box is emptied, so a rerun does not read the files again.
    assert not page.file_uploader[0].value


def test_a_duplicate_and_unreadable_files_are_reported_and_not_added(new_session) -> None:
    page = upload(new_session(), [FILES[0]])
    page = upload(
        page,
        [
            ("handbook copy.md", FILES[0][1], "text/markdown"),
            ("broken.pdf", b"this is not a pdf", "application/pdf"),
            ("scan.pdf", fx.make_pdf([""]), "application/pdf"),
            # (Other file types never get this far: the upload box refuses them.)
            ("empty.txt", b"", "text/plain"),
        ],
    )

    assert f"handbook copy.md is already indexed as {fx.HANDBOOK_NAME}" in said(page, "info")
    errors = said(page, "error")
    assert "broken.pdf was not added. The file is not a valid PDF." in errors
    assert "scan.pdf was not added. The PDF holds no readable text." in errors
    assert "empty.txt was not added. The file is empty." in errors
    assert documents_title(page) == "Your documents · 1 of 5 · 4 passages indexed"


def test_the_document_limit_is_enforced_in_the_panel(new_session) -> None:
    files = [(f"note {n}.txt", f"Note {n} is about bird number {n}.".encode(), "text/plain") for n in range(1, 7)]
    page = upload(new_session(), files)

    assert documents_title(page).startswith("Your documents · 5 of 5")
    assert "note 6.txt was not added. This session already holds 5 documents" in said(page, "error")


def test_an_answer_from_an_upload_shows_its_document_page_and_passage(new_session) -> None:
    page = ask(upload(new_session(), FILES), BATTERY_Q, KnowledgeBase.CUSTOM)

    assert [header.value for header in page.subheader][:3] == ["Answer", "Sources", "Path taken"]
    assert "72 minutes" in said(page, "markdown")
    assert "✓ Answered from" in said(page, "markdown") and "Support score" in said(page, "markdown")
    sources = [expander.label for expander in page.expander if "relevance" in expander.label]
    assert sources and sources[0].startswith(f"{fx.MANUAL_NAME} (page")
    assert "uploaded" in sources[0]
    assert "Page 2 · relevance" in said(page, "caption")
    assert "The standard battery gives a flight time of 72 minutes" in said(page, "text")


def test_a_general_question_is_marked_as_answered_without_documents(new_session) -> None:
    page = ask(upload(new_session(), FILES), "What is the capital of France?", KnowledgeBase.COMBINED)

    assert "No document was used" in said(page, "info")
    assert not [expander.label for expander in page.expander if "relevance" in expander.label]


def test_one_document_or_all_of_them_can_be_removed(new_session, router: NeuroRouter) -> None:
    page = upload(new_session(), FILES)
    session_id = page.session_state["session_id"]
    manual = next(d for d in router.retriever.uploads.list(session_id) if d.name == fx.MANUAL_NAME)

    page.button(key=f"remove-{manual.doc_id}").click()
    page.run()
    assert not page.exception
    assert f"{fx.MANUAL_NAME} removed." in said(page, "info")
    assert documents_title(page) == "Your documents · 2 of 5 · 5 passages indexed"
    # Its passages are gone: the same question now finds nothing to read.
    page = ask(page, BATTERY_Q, KnowledgeBase.CUSTOM)
    assert "No document was used" in said(page, "info")

    page.button(key="reset-documents").click()
    page.run()
    assert not page.exception
    assert "2 documents removed. Your knowledge base is empty." in said(page, "info")
    assert documents_title(page) == "Your documents · 0 of 5 · 0 passages indexed"
    assert router.retriever.uploads.list(session_id) == []


def test_another_browser_session_sees_none_of_the_documents(new_session, router: NeuroRouter) -> None:
    first = upload(new_session(), FILES)
    second = new_session()

    assert first.session_state["session_id"] != second.session_state["session_id"]
    assert len(first.session_state["session_id"]) >= 32
    assert documents_title(second) == "Your documents · 0 of 5 · 0 passages indexed"
    assert remove_buttons(second) == 0
    second = ask(second, BATTERY_Q, KnowledgeBase.CUSTOM)
    assert "No document was used" in said(second, "info")
    # (The scripted model answers from its script; what matters is that no passage was read.)
    assert not [expander.label for expander in second.expander if "relevance" in expander.label]
    # The question and the scripted answer are on the page; no file name and no passage is.
    assert fx.MANUAL_NAME not in said(second)
    assert "The standard battery gives a flight time" not in said(second, "text", "caption")
    # The first session still has its files.
    assert len(router.retriever.uploads.list(first.session_state["session_id"])) == 3
