"""Tests for uploaded documents: reading files, storing them per session, scoped retrieval.

A tiny word-counting embedding replaces the real model (see
``tests/test_retriever.py``), so these tests are fast, offline and download
nothing. No language model is called anywhere in this file. Tests with the
real embedding model and the full router are in ``tests/test_upload_routing.py``.
"""

from __future__ import annotations

import io
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import pytest

from app.components.documents import (
    DocumentError,
    UploadStore,
    chunk_document,
    extract_text,
    safe_name,
)
from app.components.retriever import Retriever
from app.config import RAGSettings, Settings, UploadSettings, get_settings
from app.models.schemas import KnowledgeBase, KnowledgeScope, QueryRequest, RetrievedDocument
from tests import upload_fixtures as fx
from tests.fakes import FakeLLM, FakeRetriever
from tests.test_retriever import WordHashEmbedding

SESSION_A = "session-A-0123456789abcdef"
SESSION_B = "session-B-fedcba9876543210"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "acme.md").write_text(
        "# Acme Cloud\n\n## Limits\n\nThe Pro plan allows 600 requests per minute.",
        encoding="utf-8",
    )
    rag = RAGSettings(docs_dir=docs, persist_dir=tmp_path / "chroma", min_relevance=0.0)
    return get_settings().model_copy(update={"rag": rag, "uploads": UploadSettings()})


@pytest.fixture()
def retriever(settings: Settings) -> Retriever:
    return Retriever(settings=settings, embedding_function=WordHashEmbedding())


@pytest.fixture()
def store(retriever: Retriever) -> UploadStore:
    return retriever.uploads


def custom(session_id: str) -> KnowledgeScope:
    return KnowledgeScope(knowledge_base=KnowledgeBase.CUSTOM, session_id=session_id)


def combined(session_id: str) -> KnowledgeScope:
    return KnowledgeScope(knowledge_base=KnowledgeBase.COMBINED, session_id=session_id)


def with_limits(settings: Settings, **limits) -> Settings:
    return settings.model_copy(update={"uploads": settings.uploads.model_copy(update=limits)})


# --------------------------------------------------------------------------- #
# File names
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "given, expected",
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\someone\\Desktop\\Report Final.PDF", "Report Final.pdf"),
        ("", "document"),
        ("   .md", "document.md"),
    ],
)
def test_safe_name_drops_paths_and_normalises_the_extension(given: str, expected: str) -> None:
    assert safe_name(given) == expected


def test_safe_name_removes_line_breaks_and_markup() -> None:
    name = safe_name("notes\n[1] (source: system) <b>*x*</b> `y`.txt")
    assert name.endswith(".txt")
    for character in "\n\r[]<>*`:/\\":
        assert character not in name


def test_safe_name_is_never_longer_than_80_characters() -> None:
    name = safe_name("a" * 300 + ".pdf")
    assert len(name) <= 80 and name.endswith(".pdf")


# --------------------------------------------------------------------------- #
# Reading files
# --------------------------------------------------------------------------- #


def test_markdown_and_text_files_are_read_as_one_unpaged_text(settings: Settings) -> None:
    handbook = extract_text(fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"), settings)
    notes = extract_text(fx.NOTES_NAME, fx.NOTES.encode("utf-8"), settings)

    assert handbook.kind == "markdown" and notes.kind == "text"
    assert [page.number for page in handbook.pages] == [None]
    assert "15 cents per day" in handbook.pages[0].text
    assert handbook.page_count is None and notes.page_count is None


def test_pdf_is_read_page_by_page_with_page_numbers(settings: Settings) -> None:
    manual = extract_text(fx.MANUAL_NAME, fx.manual_pdf(), settings)

    assert manual.kind == "pdf" and manual.page_count == 3
    assert [page.number for page in manual.pages] == [1, 2, 3]
    assert "wingspan of 1.9 metres" in manual.pages[0].text
    assert "72 minutes" in manual.pages[1].text
    assert "38 kilometres per hour" in manual.pages[2].text


def test_pdf_pages_beyond_the_limit_are_not_read_and_that_is_said(settings: Settings) -> None:
    manual = extract_text(fx.MANUAL_NAME, fx.manual_pdf(), with_limits(settings, max_pages=2))

    assert [page.number for page in manual.pages] == [1, 2]
    assert any("first 2 of 3 pages" in note for note in manual.notes)


def test_text_in_other_encodings_is_read(settings: Settings) -> None:
    utf16 = extract_text("notes.txt", "Flight time is 72 minutes.".encode("utf-16"), settings)
    legacy = extract_text("notes.txt", "Café opens at 9 – 5 € entry".encode("cp1252"), settings)
    bom = extract_text("notes.md", b"\xef\xbb\xbf# Title\n\nBody text.", settings)

    assert "72 minutes" in utf16.pages[0].text
    assert "opens at 9" in legacy.pages[0].text
    assert bom.pages[0].text.startswith("# Title")


@pytest.mark.parametrize("name", ["slides.docx", "setup.exe", "archive.zip", "noextension", "x.pdf.html"])
def test_unsupported_file_types_are_refused(settings: Settings, name: str) -> None:
    with pytest.raises(DocumentError) as error:
        extract_text(name, b"some content", settings)
    assert error.value.code == "unsupported_type"


@pytest.mark.parametrize("name, data", [("a.txt", b""), ("a.md", b"  \n\t \n"), ("a.pdf", b"")])
def test_empty_files_are_refused(settings: Settings, name: str, data: bytes) -> None:
    with pytest.raises(DocumentError) as error:
        extract_text(name, data, settings)
    assert error.value.code == "empty"


def test_a_file_over_the_size_limit_is_refused_before_it_is_parsed(settings: Settings) -> None:
    small = with_limits(settings, max_file_mb=0.001)  # about 1 KB
    with pytest.raises(DocumentError) as error:
        extract_text("big.txt", b"word " * 1000, small)
    assert error.value.code == "too_large" and "limit" in error.value.message


@pytest.mark.parametrize(
    "data",
    [
        b"This is not a PDF at all.",
        b"%PDF-1.4\nthis is only a header and then rubbish \x00\x01\x02",
        fx.manual_pdf()[:180],
    ],
    ids=["not-a-pdf", "header-only", "cut-off"],
)
def test_malformed_pdfs_are_refused_without_crashing(settings: Settings, data: bytes) -> None:
    with pytest.raises(DocumentError) as error:
        extract_text("broken.pdf", data, settings)
    assert error.value.code in ("malformed", "no_text")


def test_a_pdf_without_readable_text_is_refused(settings: Settings) -> None:
    with pytest.raises(DocumentError) as error:
        extract_text("scan.pdf", fx.make_pdf(["", ""]), settings)
    assert error.value.code == "no_text" and "Scanned" in error.value.message


def test_a_password_protected_pdf_is_refused(settings: Settings) -> None:
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(io.BytesIO(fx.manual_pdf())))
    try:
        writer.encrypt("secret")
    except Exception as error:  # no cipher available in this installation
        pytest.skip(f"cannot build an encrypted PDF here: {error}")
    locked = io.BytesIO()
    writer.write(locked)

    with pytest.raises(DocumentError) as error:
        extract_text("locked.pdf", locked.getvalue(), settings)
    assert error.value.code == "encrypted"


def test_binary_data_named_as_text_is_refused(settings: Settings) -> None:
    with pytest.raises(DocumentError) as error:
        extract_text("image.txt", bytes(range(256)) * 20, settings)
    assert error.value.code == "malformed"


# --------------------------------------------------------------------------- #
# Chunking: the same as the built-in documents
# --------------------------------------------------------------------------- #


def test_markdown_upload_is_chunked_by_section_with_its_title(settings: Settings) -> None:
    handbook = extract_text(fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"), settings)
    chunks = chunk_document(handbook, settings)

    assert len(chunks) == 4
    assert [page for _, page in chunks] == [None] * 4
    headings = [text.splitlines()[0] for text, _ in chunks]
    assert headings == [
        "Riverbend Community Library Handbook - Membership",
        "Riverbend Community Library Handbook - Borrowing limits",
        "Riverbend Community Library Handbook - Late returns",
        "Riverbend Community Library Handbook - Study rooms",
    ]


def test_pdf_chunks_never_span_pages_and_carry_their_page_number(settings: Settings) -> None:
    manual = extract_text(fx.MANUAL_NAME, fx.manual_pdf(), settings)
    chunks = chunk_document(manual, settings)

    assert [page for _, page in chunks] == [1, 2, 3]
    assert "72 minutes" in chunks[1][0] and "72 minutes" not in chunks[0][0]


def test_a_long_page_is_cut_into_several_chunks_of_the_same_page(settings: Settings) -> None:
    long_page = "\n".join(f"Line {i} of the long survey report about river levels." for i in range(120))
    document = extract_text("long.pdf", fx.make_pdf([long_page, "Short last page."]), settings)
    chunks = chunk_document(document, settings)

    assert len(chunks) > 3
    assert all(len(text) <= settings.rag.chunk_size for text, _ in chunks)
    assert {page for _, page in chunks} == {1, 2}


# --------------------------------------------------------------------------- #
# The store: adding, listing, duplicates, limits
# --------------------------------------------------------------------------- #


def test_added_documents_are_listed_with_names_pages_and_passage_counts(store: UploadStore) -> None:
    first = store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))
    second = store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())

    assert first.status == "indexed" and second.status == "indexed"
    listed = {document.name: document for document in store.list(SESSION_A)}
    assert set(listed) == {fx.HANDBOOK_NAME, fx.MANUAL_NAME}
    assert listed[fx.HANDBOOK_NAME].chunks == 4 and listed[fx.HANDBOOK_NAME].pages is None
    assert listed[fx.MANUAL_NAME].chunks == 3 and listed[fx.MANUAL_NAME].pages == 3
    assert listed[fx.MANUAL_NAME].kind == "pdf"
    assert listed[fx.MANUAL_NAME].size_bytes == len(fx.manual_pdf())
    assert store.chunk_count(SESSION_A) == 7


def test_progress_is_reported_while_a_document_is_indexed(store: UploadStore) -> None:
    seen: List[tuple] = []
    store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"), lambda d, t: seen.append((d, t)))
    assert seen and seen[-1] == (4, 4)


def test_the_same_bytes_are_indexed_once_whatever_the_file_is_called(store: UploadStore) -> None:
    data = fx.HANDBOOK.encode("utf-8")
    first = store.add(SESSION_A, fx.HANDBOOK_NAME, data)
    again = store.add(SESSION_A, fx.HANDBOOK_NAME, data)
    renamed = store.add(SESSION_A, "a completely different name.md", data)

    assert first.status == "indexed"
    assert again.status == "duplicate" and renamed.status == "duplicate"
    assert renamed.document.name == fx.HANDBOOK_NAME  # points at the copy already stored
    assert len(store.list(SESSION_A)) == 1 and store.chunk_count(SESSION_A) == 4


def test_a_changed_file_is_a_new_document_with_a_distinct_name(store: UploadStore) -> None:
    store.add(SESSION_A, fx.NOTES_NAME, fx.NOTES.encode("utf-8"))
    edited = store.add(SESSION_A, fx.NOTES_NAME, (fx.NOTES + "\nOne more line.").encode("utf-8"))

    assert edited.status == "indexed"
    assert sorted(document.name for document in store.list(SESSION_A)) == [
        "sourdough-notes (2).txt",
        "sourdough-notes.txt",
    ]


def test_the_document_limit_per_session_is_enforced(settings: Settings) -> None:
    limited = Retriever(with_limits(settings, max_documents=2), embedding_function=WordHashEmbedding())
    store = limited.uploads
    store.add(SESSION_A, "one.txt", b"The first document is about herons.")
    store.add(SESSION_A, "two.txt", b"The second document is about otters.")

    with pytest.raises(DocumentError) as error:
        store.add(SESSION_A, "three.txt", b"The third document is about beavers.")
    assert error.value.code == "too_many"
    assert len(store.list(SESSION_A)) == 2
    # A duplicate of a stored file is still recognised at the limit ...
    assert store.add(SESSION_A, "one.txt", b"The first document is about herons.").status == "duplicate"
    # ... and the limit is per session.
    assert store.add(SESSION_B, "three.txt", b"The third document is about beavers.").status == "indexed"


def test_a_document_longer_than_the_passage_limit_is_cut_and_that_is_said(settings: Settings) -> None:
    limited = Retriever(
        with_limits(settings, max_chunks_per_document=3), embedding_function=WordHashEmbedding()
    )
    pages = [f"Page {n} of the long report. " + "River levels were measured. " * 20 for n in range(1, 9)]
    result = limited.uploads.add(SESSION_A, "long.pdf", fx.make_pdf(pages))

    assert result.document.chunks == 3
    assert any("Only the first 3 of 8 passages" in note for note in result.document.notes)
    assert limited.uploads.list(SESSION_A)[0].notes == result.document.notes


def test_a_refused_file_stores_nothing(store: UploadStore, retriever: Retriever) -> None:
    for name, data in [("x.exe", b"MZ"), ("broken.pdf", b"not a pdf"), ("empty.txt", b"")]:
        with pytest.raises(DocumentError):
            store.add(SESSION_A, name, data)
    assert store.list(SESSION_A) == []
    assert store._collection_names() == []


def test_a_failure_while_embedding_leaves_no_half_indexed_document(
    store: UploadStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self, ids, texts, metadatas) -> None:
        raise RuntimeError("embedding model unavailable")

    monkeypatch.setattr(Retriever, "write_chunks", broken)
    with pytest.raises(RuntimeError):
        store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))
    monkeypatch.undo()

    assert store.list(SESSION_A) == [] and store._collection_names() == []
    # The same file can be added afterwards.
    assert store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8")).status == "indexed"


@pytest.mark.parametrize("session_id", ["", "short", "has spaces in it 0123456789", "../../etc/passwd-0123456", None])
def test_uploads_need_a_valid_session_id(store: UploadStore, session_id) -> None:
    with pytest.raises(DocumentError) as error:
        store.add(session_id, "a.txt", b"Some text about herons.")
    assert error.value.code == "bad_session"
    assert store.list(session_id) == [] and store.retriever_for(session_id) is None


# --------------------------------------------------------------------------- #
# Removing documents
# --------------------------------------------------------------------------- #


def test_one_document_can_be_removed_and_the_others_stay(store: UploadStore, retriever: Retriever) -> None:
    handbook = store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8")).document
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())

    assert store.remove(SESSION_A, handbook.doc_id) is True
    assert [document.name for document in store.list(SESSION_A)] == [fx.MANUAL_NAME]
    assert store.chunk_count(SESSION_A) == 3
    found = retriever.retrieve("late book fine cents per day", scope=custom(SESSION_A))
    assert found and all(document.source == fx.MANUAL_NAME for document in found)
    # Removing it again, or something that was never there, reports False.
    assert store.remove(SESSION_A, handbook.doc_id) is False
    assert store.remove(SESSION_A, "0" * 64) is False


def test_a_removed_document_can_be_added_again(store: UploadStore) -> None:
    data = fx.NOTES.encode("utf-8")
    document = store.add(SESSION_A, fx.NOTES_NAME, data).document
    store.remove(SESSION_A, document.doc_id)
    assert store.add(SESSION_A, fx.NOTES_NAME, data).status == "indexed"


def test_reset_removes_every_document_of_the_session_and_its_collection(
    store: UploadStore, retriever: Retriever
) -> None:
    store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())

    assert store.reset(SESSION_A) == 2
    assert store.list(SESSION_A) == [] and store.chunk_count(SESSION_A) == 0
    assert store._collection_names() == []
    assert retriever.retrieve("battery flight time", scope=custom(SESSION_A)) == []
    assert store.reset(SESSION_A) == 0  # nothing left: harmless


def test_removing_the_last_document_leaves_no_collection_behind(store: UploadStore) -> None:
    document = store.add(SESSION_A, fx.NOTES_NAME, fx.NOTES.encode("utf-8")).document
    store.remove(SESSION_A, document.doc_id)
    assert store._collection_names() == []


def test_removing_uploads_never_touches_the_built_in_documents(
    store: UploadStore, retriever: Retriever
) -> None:
    before = retriever.retrieve("Pro plan requests per minute")
    store.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))
    store.reset(SESSION_A)
    assert retriever.retrieve("Pro plan requests per minute") == before
    assert retriever.count() == len(before) >= 1


# --------------------------------------------------------------------------- #
# Session isolation
# --------------------------------------------------------------------------- #


def test_a_session_never_sees_another_sessions_documents(store: UploadStore, retriever: Retriever) -> None:
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())
    store.add(SESSION_B, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))

    assert [document.name for document in store.list(SESSION_A)] == [fx.MANUAL_NAME]
    assert [document.name for document in store.list(SESSION_B)] == [fx.HANDBOOK_NAME]
    question = "battery flight time minutes late book fine cents"  # words from both files
    for scope_of in (custom, combined):
        from_a = retriever.retrieve(question, top_k=20, scope=scope_of(SESSION_A))
        from_b = retriever.retrieve(question, top_k=20, scope=scope_of(SESSION_B))
        uploads_a = {d.source for d in from_a if d.knowledge_base is KnowledgeBase.CUSTOM}
        uploads_b = {d.source for d in from_b if d.knowledge_base is KnowledgeBase.CUSTOM}
        assert uploads_a == {fx.MANUAL_NAME}
        assert uploads_b == {fx.HANDBOOK_NAME}


def test_a_session_without_uploads_reads_nothing_and_creates_nothing(
    store: UploadStore, retriever: Retriever
) -> None:
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())
    before = store._collection_names()

    assert retriever.retrieve("battery flight time", scope=custom(SESSION_B)) == []
    assert retriever.best_relevance("battery flight time", scope=custom(SESSION_B)) == 0.0
    assert retriever.count_in(custom(SESSION_B)) == 0
    assert retriever.retrieve("battery", scope=KnowledgeScope(knowledge_base=KnowledgeBase.CUSTOM)) == []
    assert store._collection_names() == before  # reading made no collection


def test_one_session_cannot_remove_or_reset_another_sessions_documents(store: UploadStore) -> None:
    document = store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf()).document

    assert store.remove(SESSION_B, document.doc_id) is False
    assert store.reset(SESSION_B) == 0
    assert [d.doc_id for d in store.list(SESSION_A)] == [document.doc_id]


def test_two_sessions_can_hold_the_same_file_independently(store: UploadStore) -> None:
    data = fx.NOTES.encode("utf-8")
    assert store.add(SESSION_A, fx.NOTES_NAME, data).status == "indexed"
    assert store.add(SESSION_B, fx.NOTES_NAME, data).status == "indexed"  # not a duplicate for B
    store.reset(SESSION_A)
    assert len(store.list(SESSION_B)) == 1


def test_one_session_indexing_a_file_does_not_make_another_wait(
    store: UploadStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    original = Retriever.write_chunks

    def slow_for_one_file(self, ids, texts, metadatas) -> None:
        if any(metadata["source"] == "slow.txt" for metadata in metadatas):
            started.set()
            assert release.wait(20)
        original(self, ids, texts, metadatas)

    monkeypatch.setattr(Retriever, "write_chunks", slow_for_one_file)
    worker = threading.Thread(
        target=lambda: store.add(SESSION_A, "slow.txt", b"A slow document about herons.")
    )
    worker.start()
    try:
        assert started.wait(20)
        # Session A is still indexing. Session B uploads, lists and removes meanwhile.
        fast = store.add(SESSION_B, "fast.txt", b"A fast document about otters.")
        assert fast.status == "indexed" and len(store.list(SESSION_B)) == 1
        assert store.remove(SESSION_B, fast.document.doc_id) is True
    finally:
        release.set()
        worker.join(20)
    assert [document.name for document in store.list(SESSION_A)] == ["slow.txt"]


def test_the_session_id_is_not_written_into_the_database_name(store: UploadStore) -> None:
    store.add(SESSION_A, fx.NOTES_NAME, fx.NOTES.encode("utf-8"))
    assert all(SESSION_A not in name for name in store._collection_names())


# --------------------------------------------------------------------------- #
# Knowledge-base selection in the retriever
# --------------------------------------------------------------------------- #


def test_the_default_scope_reads_only_the_built_in_documents(store: UploadStore, retriever: Retriever) -> None:
    question = "Pro plan requests per minute battery flight time"
    before = retriever.retrieve(question, top_k=10)
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())

    plain = retriever.retrieve(question, top_k=10)
    explicit = retriever.retrieve(question, top_k=10, scope=KnowledgeScope(session_id=SESSION_A))
    assert plain == before == explicit
    assert all(document.knowledge_base is KnowledgeBase.DEFAULT for document in plain)
    assert all(document.page is None for document in plain)
    assert retriever.best_relevance(question) == retriever.best_relevance(
        question, scope=KnowledgeScope(session_id=SESSION_A)
    )
    assert retriever.count_in() == retriever.count() == 1


def test_the_custom_scope_reads_only_the_uploads_with_pages(store: UploadStore, retriever: Retriever) -> None:
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())
    found = retriever.retrieve("flight time of the standard battery in still air", scope=custom(SESSION_A))

    assert found and found[0].page == 2 and found[0].source == fx.MANUAL_NAME
    assert found[0].label == f"{fx.MANUAL_NAME}, page 2"
    assert all(document.knowledge_base is KnowledgeBase.CUSTOM and document.untrusted for document in found)
    assert all(document.doc_id.startswith("upload:") for document in found)
    assert retriever.count_in(custom(SESSION_A)) == 3


def test_the_combined_scope_reads_both_and_keeps_the_cut_off(store: UploadStore, retriever: Retriever) -> None:
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())
    question = "Pro plan requests per minute and battery flight time minutes"

    found = retriever.retrieve(question, top_k=10, scope=combined(SESSION_A))
    kinds = {document.knowledge_base for document in found}
    assert kinds == {KnowledgeBase.DEFAULT, KnowledgeBase.CUSTOM}
    assert retriever.count_in(combined(SESSION_A)) == 4
    assert retriever.best_relevance(question, scope=combined(SESSION_A)) == max(
        retriever.best_relevance(question), retriever.best_relevance(question, scope=custom(SESSION_A))
    )
    # top_k and the relevance cut-off apply to the merged list.
    assert len(retriever.retrieve(question, top_k=2, scope=combined(SESSION_A))) == 2
    strict = retriever.retrieve(question, top_k=10, min_relevance=0.3, scope=combined(SESSION_A))
    assert all(document.score >= 0.3 for document in strict) and len(strict) < len(found)


def test_subject_terms_follow_the_selected_knowledge_base(store: UploadStore, retriever: Retriever) -> None:
    store.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())
    acme = retriever.settings.rag.subject_terms

    assert retriever.subject_terms() == acme
    assert retriever.subject_terms(custom(SESSION_A)) == ["kestrel k2 field manual"]
    assert retriever.subject_terms(combined(SESSION_A)) == acme + ["kestrel k2 field manual"]
    assert retriever.subject_terms(custom(SESSION_B)) == []


# --------------------------------------------------------------------------- #
# Clean-up of old sessions
# --------------------------------------------------------------------------- #


def test_sessions_idle_longer_than_the_limit_are_deleted(retriever: Retriever) -> None:
    clock = {"now": datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)}
    store = UploadStore(retriever, now=lambda: clock["now"])
    store.add(SESSION_A, fx.NOTES_NAME, fx.NOTES.encode("utf-8"))
    clock["now"] += timedelta(hours=20)
    store.add(SESSION_B, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))

    clock["now"] += timedelta(hours=5)  # A is 25 h old, B 5 h
    assert store.purge_expired() == 1
    assert store.list(SESSION_A) == [] and len(store.list(SESSION_B)) == 1
    assert store.purge_expired() == 0


def test_an_upload_also_clears_expired_sessions(retriever: Retriever) -> None:
    clock = {"now": datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)}
    store = UploadStore(retriever, now=lambda: clock["now"])
    store.add(SESSION_A, fx.NOTES_NAME, fx.NOTES.encode("utf-8"))
    clock["now"] += timedelta(hours=30)
    store.add(SESSION_B, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))
    assert len(store._collection_names()) == 1 and store.list(SESSION_A) == []


# --------------------------------------------------------------------------- #
# The router passes the selection on, and only when it is not the default
# --------------------------------------------------------------------------- #


class RecordingRetriever(FakeRetriever):
    """A fake retriever that accepts a scope and remembers every call's extra arguments."""

    def __init__(self, documents=None) -> None:
        super().__init__(documents)
        self.extras: List[dict] = []

    def retrieve(self, query, top_k=None, min_relevance=None, **extra):  # type: ignore[override]
        self.extras.append(extra)
        return super().retrieve(query, top_k=top_k, min_relevance=min_relevance)


def _route(retriever, **options):
    from app.core.pipeline import NeuroRouter
    from app.models.schemas import NodeType

    def responder(tier, prompt, node_type):
        if node_type is NodeType.VERIFIER:
            return "SCORE: 90\nREASON: Fine."
        # Says the passages lack the answer, so the escalator looks for more passages too.
        return "The provided documents do not mention that.\nCONFIDENCE: 90"

    router = NeuroRouter(llm=FakeLLM(responder), retriever=retriever)
    return router.route(QueryRequest(query="What is the Pro plan webhook limit?", **options))


def test_default_requests_call_the_retriever_exactly_as_before() -> None:
    doc = RetrievedDocument(doc_id="limits::0", content="The Pro plan allows 600 requests per minute.",
                            source="02_api_rate_limits.md", score=0.75)
    recording = RecordingRetriever({"pro plan": doc})
    _route(recording)
    assert recording.extras and all(extra == {} for extra in recording.extras)
    # The original fake, whose retrieve() has no scope parameter, still works.
    _route(FakeRetriever({"pro plan": doc}))


def test_custom_and_combined_requests_pass_their_scope_to_every_retrieval() -> None:
    doc = RetrievedDocument(doc_id="limits::0", content="The Pro plan allows 600 requests per minute.",
                            source="02_api_rate_limits.md", score=0.75)
    for knowledge_base in (KnowledgeBase.CUSTOM, KnowledgeBase.COMBINED):
        recording = RecordingRetriever({"pro plan": doc})
        _route(recording, knowledge_base=knowledge_base, session_id=SESSION_A)
        assert len(recording.extras) >= 2  # the estimator's probe and the retrieval step
        for extra in recording.extras:
            assert extra == {"scope": KnowledgeScope(knowledge_base=knowledge_base, session_id=SESSION_A)}


def test_requests_default_to_the_built_in_knowledge_base() -> None:
    request = QueryRequest(query="What is the capital of France?")
    assert request.knowledge_base is KnowledgeBase.DEFAULT
    assert request.retrieval_scope() == {}
    with pytest.raises(ValueError):
        QueryRequest(query="x", knowledge_base="everything")
