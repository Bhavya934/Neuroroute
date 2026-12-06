"""Recovery from ChromaDB 1.5.9's in-process segment-reader fault, and explicit reporting of
retrieval failures (docs/investigations/chromadb_hnsw_flake.md).

The fault is injected into a real on-disk ChromaDB index (word-hash embedding, no download):
a collection handle raises ``InternalError("... Error creating hnsw segment reader ...")``
until the retriever reopens its client, which is what a fresh Chroma system does in the
reproduction script.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, List, Optional

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.errors import InternalError

from app.components import retriever as retriever_module
from app.components.grounding import GroundingStatus, describe_grounding
from app.components.retriever import Retriever, is_segment_reader_fault
from app.config import ModelTier, RAGSettings, Settings, get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import NodeType, QueryRequest
from tests.fakes import FakeLLM, FakeRetriever
from tests.test_retriever import WordHashEmbedding

FAULT = "Error executing plan: Internal error: Error creating hnsw segment reader: Nothing found on disk"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "limits.md").write_text("API rate limits. The Pro plan allows 600 requests per minute.", encoding="utf-8")
    (docs / "refunds.md").write_text("Refund policy. Annual plans are refunded within 30 days.", encoding="utf-8")
    rag = RAGSettings(docs_dir=docs, persist_dir=tmp_path / "chroma", min_relevance=0.0)
    return get_settings().model_copy(update={"rag": rag})


class Broken:
    """A collection handle that fails like the fault while ``state["broken"]`` is set."""

    def __init__(self, inner: Any, state: dict) -> None:
        self.inner, self.state = inner, state

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self.inner, name)
        if name not in {"query", "count", "get"}:
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            if self.state["broken"]:
                self.state["raised"] += 1
                raise InternalError(self.state.get("message", FAULT))
            return attr(*args, **kwargs)

        return call


def break_handle(retriever: Retriever, state: dict) -> None:
    """Replace the retriever's current collection handle with a broken one."""
    retriever._collection = Broken(retriever._get_collection(), state)


@pytest.fixture()
def cleared(monkeypatch: pytest.MonkeyPatch) -> List[int]:
    """Count calls to Chroma's cache clear (still really clearing it)."""
    calls: List[int] = []
    original = SharedSystemClient.clear_system_cache

    def counting() -> None:
        calls.append(1)
        original()

    monkeypatch.setattr(retriever_module.SharedSystemClient, "clear_system_cache", staticmethod(counting))
    return calls


def test_only_the_segment_reader_fault_is_recognised() -> None:
    assert is_segment_reader_fault(InternalError(FAULT))
    assert not is_segment_reader_fault(InternalError("Database error: unable to open database file"))
    assert not is_segment_reader_fault(RuntimeError(FAULT))


def test_a_read_recovers_once_by_reopening_the_client(settings: Settings, cleared: List[int], caplog: pytest.LogCaptureFixture) -> None:
    retriever = Retriever(settings=settings, embedding_function=WordHashEmbedding())
    retriever.index_documents()
    old_client = retriever._get_client()
    state = {"broken": True, "raised": 0}
    break_handle(retriever, state)
    with caplog.at_level(logging.WARNING, logger="app.components.retriever"):
        results = retriever.retrieve("Pro plan requests per minute")
    assert results and results[0].source == "limits.md"
    assert state["raised"] == 1 and len(cleared) == 1 and retriever.recoveries == 1
    assert retriever._get_client() is not old_client
    assert "retrying once" in caplog.text


def test_the_same_fault_after_the_retry_is_raised_not_swallowed(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = Retriever(settings=settings, embedding_function=WordHashEmbedding())
    retriever.index_documents()
    state = {"broken": True, "raised": 0}
    original = Retriever._get_collection

    def always_broken(self: Retriever) -> Any:
        return Broken(original(self), state)

    monkeypatch.setattr(Retriever, "_get_collection", always_broken)
    with pytest.raises(InternalError, match="hnsw segment reader"):
        retriever.retrieve("Pro plan requests per minute")
    assert state["raised"] == 2  # the read and exactly one retry


def test_any_other_error_is_raised_at_once_without_reopening(settings: Settings, cleared: List[int]) -> None:
    retriever = Retriever(settings=settings, embedding_function=WordHashEmbedding())
    retriever.index_documents()
    state = {"broken": True, "raised": 0, "message": "Database error: disk I/O error"}
    break_handle(retriever, state)
    with pytest.raises(InternalError, match="disk I/O"):
        retriever.count()
    assert state["raised"] == 1 and cleared == [] and retriever.recoveries == 0


def test_after_a_reopen_every_session_collection_moves_to_the_new_client(settings: Settings) -> None:
    root = Retriever(settings=settings, embedding_function=WordHashEmbedding())
    root.index_documents()
    session = root.sibling("upload_session_test")
    session.write_chunks(["s::0"], ["Session note: the drone flies for 72 minutes."], [{"source": "manual.md"}])
    assert session._get_client() is root._get_client()
    session_handle = session._get_collection()

    state = {"broken": True, "raised": 0}
    break_handle(root, state)
    root.count()  # recovers
    assert root.recoveries == 1
    # The session's next read uses a handle from the new client, and still sees its data;
    # the built-in collection never shows the session's chunk.
    assert session._get_client() is root._get_client()
    assert session._get_collection() is not session_handle
    assert [d.source for d in session.retrieve("drone flies minutes")] == ["manual.md"]
    assert all(d.source != "manual.md" for d in root.retrieve("drone flies minutes", min_relevance=0.0))
    # A handle a request was already holding still answers (Chroma does not stop old systems).
    assert session_handle.count() == 1


def test_concurrent_reads_that_hit_the_fault_reopen_the_client_once(settings: Settings, cleared: List[int]) -> None:
    retriever = Retriever(settings=settings, embedding_function=WordHashEmbedding())
    retriever.index_documents()
    state = {"broken": True, "raised": 0}
    break_handle(retriever, state)
    barrier = threading.Barrier(8)
    errors: List[BaseException] = []
    counts: List[int] = []

    def read() -> None:
        try:
            barrier.wait()
            counts.append(retriever.count())
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert errors == [] and counts == [2] * 8
    assert len(cleared) == 1  # one reopen, however many threads saw the fault


# --------------------------------------------------------------------------- #
# Explicit reporting


class FailingRetriever(FakeRetriever):
    """Raises like a broken index on every read."""

    def retrieve(self, query: str, top_k: Optional[int] = None, min_relevance: Optional[float] = None, **extra: Any):
        raise InternalError(FAULT)


def _answer(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
    if node_type is NodeType.VERIFIER:
        return "SCORE: 90\nREASON: ok."
    return "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 90"


def test_a_persistent_retrieval_failure_is_reported_not_passed_off_as_general_knowledge(caplog: pytest.LogCaptureFixture) -> None:
    router = NeuroRouter(llm=FakeLLM(_answer), retriever=FailingRetriever())
    with caplog.at_level(logging.ERROR):
        response = router.route(QueryRequest(query="How many requests per minute does the Pro plan allow?"))
    assert response.complexity.retrieval_error and "hnsw segment reader" in response.complexity.retrieval_error
    assert "could not be searched" in response.complexity.retrieval_reason
    grounding = describe_grounding(response)
    assert grounding.status is GroundingStatus.RETRIEVAL_FAILED
    assert "could not be searched" in grounding.summary and "general knowledge" not in grounding.summary
    assert "probe failed" in caplog.text


def test_a_failed_retrieval_step_is_reported_too() -> None:
    class ProbeOkStepFails(FakeRetriever):
        def best_relevance(self, query: str, **extra: Any) -> float:
            return 0.8

        def retrieve(self, query: str, top_k: Optional[int] = None, min_relevance: Optional[float] = None, **extra: Any):
            raise InternalError(FAULT)

    response = NeuroRouter(llm=FakeLLM(_answer), retriever=ProbeOkStepFails()).route(
        QueryRequest(query="How many requests per minute does the Pro plan allow?")
    )
    assert response.complexity.retrieval_error is None and response.complexity.needs_retrieval
    assert describe_grounding(response).status is GroundingStatus.RETRIEVAL_FAILED


def test_a_question_that_needs_no_documents_is_still_general_knowledge() -> None:
    response = NeuroRouter(llm=FakeLLM(_answer), retriever=FakeRetriever({})).route(
        QueryRequest(query="What is the capital of France?")
    )
    assert response.complexity.retrieval_error is None
    assert describe_grounding(response).status is GroundingStatus.GENERAL_KNOWLEDGE
