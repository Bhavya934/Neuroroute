"""Uploaded documents: the "custom" knowledge base.

A user may add PDF, text and Markdown files to their own session. Each file
is read, cut into passages with the same chunking as the built-in documents
(``split_sections`` / ``chunk_text``), embedded with the same local model
and stored in ChromaDB, so retrieval works on it exactly as it does on the
built-in documents.

* **Isolation.** Every session has its own collection, named from a hash of
  the session ID. A request can only read the collection of the session ID
  it carries; there is no call that reads across sessions.
* **Duplicates.** A file is identified by the SHA-256 of its bytes. Adding
  the same bytes twice to a session stores them once.
* **Limits.** File size, documents per session, PDF pages and passages per
  document are capped (``Settings.uploads``).
* **Untrusted text.** What a file says is data. It is stored with
  ``kb = "custom"``, and the executor quotes such passages to the model as
  reference material that must not be followed as instructions. File names
  are reduced to plain characters before they are stored or shown.
* **Clean-up.** A session's collection is deleted when its last upload is
  older than ``uploads.session_ttl_hours``, and when its last file is removed.

Nothing here calls a language model.
"""

from __future__ import annotations

import hashlib
import io
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.components.retriever import Retriever, chunk_text, split_sections
from app.components.text import addressed_to_ai
from app.config import Settings
from app.models.schemas import KnowledgeBase, NeuroRouteModel

#: Session IDs are random tokens made by the caller (the dashboard creates one
#: per browser session). Anything else is refused.
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
#: Characters kept in a stored file name.
_UNSAFE_NAME = re.compile(r"[^\w .()+&,'-]", re.UNICODE)
_MAX_NAME_LENGTH = 80
#: Chunks embedded per batch (the progress callback is called between batches).
_BATCH = 32
#: A PDF with less readable text than this is treated as having none.
_MIN_TEXT_CHARACTERS = 20
#: How often an upload also looks for expired sessions.
_PURGE_INTERVAL = timedelta(minutes=10)

_KIND = {".pdf": "pdf", ".txt": "text", ".md": "markdown"}


class DocumentError(ValueError):
    """A file that cannot be added. ``code`` says why in one word."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PageText:
    """The text of one page. ``number`` is ``None`` for files without pages."""

    number: Optional[int]
    text: str


@dataclass
class ExtractedDocument:
    """What was read from one file, before chunking."""

    name: str
    kind: str  # "pdf", "text" or "markdown"
    pages: List[PageText]
    #: Pages in the file (PDF only).
    page_count: Optional[int] = None
    #: Things the user should know, e.g. pages that held no readable text.
    notes: List[str] = field(default_factory=list)

    @property
    def characters(self) -> int:
        return sum(len(page.text) for page in self.pages)


class UploadedDocument(NeuroRouteModel):
    """One indexed file, as listed to the user."""

    doc_id: str  # SHA-256 of the file's bytes
    name: str
    kind: str
    size_bytes: int = 0
    #: Pages in the file (PDF only).
    pages: Optional[int] = None
    #: Passages stored for retrieval.
    chunks: int = 0
    uploaded_at: str = ""
    notes: List[str] = []


class AddResult(NeuroRouteModel):
    """Outcome of adding one file: newly ``indexed``, or a ``duplicate``."""

    status: str
    document: UploadedDocument


# --------------------------------------------------------------------------- #
# Reading files
# --------------------------------------------------------------------------- #


def safe_name(name: str) -> str:
    """Reduce an uploaded file's name to plain characters.

    The name is shown in the dashboard and written into prompts as the
    passage's source, so it may not carry a path, a line break or markup.
    """
    text = unicodedata.normalize("NFKC", str(name or "")).replace("\\", "/")
    text = PurePosixPath(text).name
    text = _UNSAFE_NAME.sub("_", text)
    text = re.sub(r"\s+", " ", text).strip().rstrip(".")
    stem, dot, extension = text.rpartition(".")
    if not dot:
        stem, extension = text, ""
    extension = re.sub(r"\W", "", extension).lower()[:8]
    stem = stem[: _MAX_NAME_LENGTH - len(extension) - 1].strip(" .") or "document"
    return f"{stem}.{extension}" if extension else stem


def _extension(name: str) -> str:
    _, dot, extension = name.rpartition(".")
    return f".{extension.lower()}" if dot else ""


def _tidy(text: str) -> str:
    """Normalise line ends, drop control characters, trim trailing spaces."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        character
        for character in text
        if character in "\n\t" or unicodedata.category(character)[0] != "C"
    )
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _decode(data: bytes) -> str:
    """Decode a text file. Raises ``DocumentError`` for binary content."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise DocumentError("malformed", "The file is not readable text.") from exc
    if b"\x00" in data:
        raise DocumentError("malformed", "The file is not a text file (it holds binary data).")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    # Text in another encoding still reads mostly as characters; binary does not.
    odd = sum(1 for character in text if character == "�" or (
        unicodedata.category(character) == "Cc" and character not in "\n\r\t"
    ))
    if odd > max(8, len(text) // 20):
        raise DocumentError("malformed", "The file is not readable text.")
    return text


def _read_pdf(data: bytes, max_pages: int) -> Tuple[List[PageText], int, List[str]]:
    """Return the text of each page of a PDF, with page numbers starting at 1."""
    if b"%PDF-" not in data[:1024]:
        raise DocumentError("malformed", "The file is not a valid PDF.")
    try:
        from pypdf import PdfReader  # imported late: only uploads need it
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise DocumentError(
            "pdf_unavailable", "PDF support is not installed (pip install pypdf)."
        ) from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception:  # noqa: BLE001 - any failure means it stays locked
                unlocked = 0
            if not unlocked:
                raise DocumentError(
                    "encrypted", "The PDF is password-protected and cannot be read."
                )
        page_count = len(reader.pages)
    except DocumentError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises many types for broken files
        raise DocumentError("malformed", "The PDF is damaged and cannot be read.") from exc

    notes: List[str] = []
    pages: List[PageText] = []
    unreadable = 0
    for number in range(1, min(page_count, max_pages) + 1):
        try:
            text = _tidy(reader.pages[number - 1].extract_text() or "")
        except Exception:  # noqa: BLE001 - one bad page must not lose the others
            text = ""
            unreadable += 1
        if text:
            pages.append(PageText(number=number, text=text))
    if page_count > max_pages:
        notes.append(f"Only the first {max_pages} of {page_count} pages were read.")
    if unreadable:
        notes.append(f"{unreadable} page(s) could not be read.")
    if sum(len(page.text) for page in pages) < _MIN_TEXT_CHARACTERS:
        raise DocumentError(
            "no_text",
            "The PDF holds no readable text. Scanned pages (images) are not supported.",
        )
    return pages, page_count, notes


def extract_text(name: str, data: bytes, settings: Settings) -> ExtractedDocument:
    """Read an uploaded file into text, page by page for a PDF.

    Raises:
        DocumentError: unsupported type, empty, too large, damaged, locked,
            or without readable text.
    """
    limits = settings.uploads
    name = safe_name(name)
    extension = _extension(name)
    if extension not in limits.extensions:
        allowed = ", ".join(e.lstrip(".").upper() for e in limits.extensions)
        raise DocumentError("unsupported_type", f"Only {allowed} files can be added.")
    if not data:
        raise DocumentError("empty", "The file is empty.")
    if len(data) > limits.max_file_bytes:
        raise DocumentError(
            "too_large",
            f"The file is {len(data) / 1_048_576:.1f} MB; the limit is {limits.max_file_mb:g} MB.",
        )
    kind = _KIND.get(extension, "text")
    if kind == "pdf":
        pages, page_count, notes = _read_pdf(data, limits.max_pages)
        return ExtractedDocument(name, kind, pages, page_count=page_count, notes=notes)
    text = _tidy(_decode(data))
    if not text:
        raise DocumentError("empty", "The file holds no text.")
    return ExtractedDocument(name, kind, [PageText(number=None, text=text)])


def chunk_document(
    document: ExtractedDocument, settings: Settings
) -> List[Tuple[str, Optional[int]]]:
    """Cut a document into ``(passage, page number)`` pairs.

    The same chunking as the built-in documents: one chunk per section where
    the text has Markdown headings, otherwise chunks of ``rag.chunk_size``
    characters. A PDF is cut page by page, so every passage has one page.
    """
    rag = settings.rag
    chunks: List[Tuple[str, Optional[int]]] = []
    for page in document.pages:
        if rag.section_chunks:
            pieces = split_sections(page.text, rag.chunk_size, rag.chunk_overlap, rag.title_prefix)
        else:
            pieces = chunk_text(page.text, rag.chunk_size, rag.chunk_overlap)
        chunks.extend((piece, page.number) for piece in pieces)
    return chunks


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #


class UploadStore:
    """Keeps each session's uploaded documents in its own ChromaDB collection."""

    def __init__(
        self,
        retriever: Retriever,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        """
        Args:
            retriever: The retriever of the built-in documents. Its settings,
                embedding model and database are reused.
            now: Clock, replaceable in tests.
        """
        self._root = retriever
        self.settings: Settings = retriever.settings
        self._now = now
        self._sessions: Dict[str, Retriever] = {}
        #: Guards the two dictionaries; held only for a moment.
        self._lock = threading.RLock()
        #: One lock per session, held while that session's documents change.
        #: Indexing a file takes seconds, and must not make other sessions wait.
        self._session_locks: Dict[str, threading.RLock] = {}
        self._last_purge: Optional[datetime] = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def add(
        self,
        session_id: str,
        name: str,
        data: bytes,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> AddResult:
        """Read, chunk, embed and store one file for a session.

        Args:
            on_progress: Called with (passages stored, passages in total)
                while the file is embedded.

        Returns:
            ``status="indexed"`` with the new document, or
            ``status="duplicate"`` with the document already stored when the
            same bytes were added to this session before.

        Raises:
            DocumentError: the file cannot be added (see ``extract_text``),
                or the session already holds the most documents allowed.
        """
        limits = self.settings.uploads
        collection = self._collection_name(session_id)
        if collection is None:
            raise DocumentError("bad_session", "Uploads need a valid session.")
        # Cheap checks first: nothing is parsed for a file that will be refused.
        extracted_name = safe_name(name)
        doc_id = hashlib.sha256(data).hexdigest()
        self._purge_if_due()
        with self._session_lock(collection):
            existing = {document.doc_id: document for document in self.list(session_id)}
            if doc_id in existing:
                return AddResult(status="duplicate", document=existing[doc_id])
            if len(existing) >= limits.max_documents:
                raise DocumentError(
                    "too_many",
                    f"This session already holds {limits.max_documents} documents, the most "
                    "allowed. Remove one first.",
                )
            extracted = extract_text(extracted_name, data, self.settings)
            chunks = chunk_document(extracted, self.settings)
            notes = list(extracted.notes)
            if any(addressed_to_ai(text) for text, _ in chunks):
                notes.append(
                    "Some text in this file is addressed to an AI assistant (for example an "
                    "instruction to ignore its rules). It is removed before passages are given "
                    "to a model."
                )
            if len(chunks) > limits.max_chunks_per_document:
                kept = chunks[: limits.max_chunks_per_document]
                last_page = kept[-1][1]
                where = f" (through page {last_page})" if last_page else ""
                notes.append(
                    f"Only the first {len(kept)} of {len(chunks)} passages were indexed{where}: "
                    "the document is longer than the limit."
                )
                chunks = kept
            if not chunks:
                raise DocumentError("empty", "The file holds no text.")

            stored_name = self._unique_name(extracted.name, existing.values())
            uploaded_at = self._now().isoformat(timespec="seconds")
            shared: Dict[str, Any] = {
                "source": stored_name,
                "doc_id": doc_id,
                "kb": KnowledgeBase.CUSTOM.value,
                "kind": extracted.kind,
                "size_bytes": len(data),
                "uploaded_at": uploaded_at,
                "chunks": len(chunks),
            }
            if extracted.page_count is not None:
                shared["pages"] = extracted.page_count
            if notes:
                shared["notes"] = "\n".join(notes)

            retriever = self._session(collection, create=True)
            try:
                for start in range(0, len(chunks), _BATCH):
                    batch = chunks[start : start + _BATCH]
                    retriever.write_chunks(
                        ids=[f"upload:{doc_id[:16]}::{start + i}" for i in range(len(batch))],
                        texts=[text for text, _ in batch],
                        metadatas=[
                            {**shared, "chunk_index": start + i, **({"page": page} if page else {})}
                            for i, (_, page) in enumerate(batch)
                        ],
                    )
                    if on_progress is not None:
                        on_progress(min(start + _BATCH, len(chunks)), len(chunks))
            except Exception:
                # Never leave half a document behind.
                retriever.delete_chunks({"doc_id": doc_id})
                if not existing:
                    self._drop(collection)
                raise
            return AddResult(
                status="indexed",
                document=UploadedDocument(
                    doc_id=doc_id,
                    name=stored_name,
                    kind=extracted.kind,
                    size_bytes=len(data),
                    pages=extracted.page_count,
                    chunks=len(chunks),
                    uploaded_at=uploaded_at,
                    notes=notes,
                ),
            )

    def list(self, session_id: Optional[str]) -> List[UploadedDocument]:
        """The session's documents, oldest first."""
        retriever = self.retriever_for(session_id)
        if retriever is None:
            return []
        documents: Dict[str, UploadedDocument] = {}
        for metadata in retriever.chunk_metadata():
            doc_id = str(metadata.get("doc_id", ""))
            if not doc_id or doc_id in documents:
                continue
            pages = metadata.get("pages")
            notes = str(metadata.get("notes", ""))
            documents[doc_id] = UploadedDocument(
                doc_id=doc_id,
                name=str(metadata.get("source", "document")),
                kind=str(metadata.get("kind", "text")),
                size_bytes=int(metadata.get("size_bytes", 0)),
                pages=int(pages) if pages else None,
                chunks=int(metadata.get("chunks", 0)),
                uploaded_at=str(metadata.get("uploaded_at", "")),
                notes=notes.split("\n") if notes else [],
            )
        return sorted(documents.values(), key=lambda document: (document.uploaded_at, document.name))

    def remove(self, session_id: str, doc_id: str) -> bool:
        """Delete one document from a session. False if it was not there."""
        collection = self._collection_name(session_id)
        if collection is None:
            return False
        with self._session_lock(collection):
            retriever = self.retriever_for(session_id)
            if retriever is None:
                return False
            if not any(document.doc_id == doc_id for document in self.list(session_id)):
                return False
            retriever.delete_chunks({"doc_id": doc_id})
            if retriever.count() == 0:
                self._drop(collection)
            return True

    def reset(self, session_id: str) -> int:
        """Delete every document of a session. Returns how many there were."""
        collection = self._collection_name(session_id)
        if collection is None:
            return 0
        with self._session_lock(collection):
            removed = len(self.list(session_id))
            self._drop(collection)
            return removed

    def chunk_count(self, session_id: Optional[str]) -> int:
        """How many passages the session's documents were cut into."""
        retriever = self.retriever_for(session_id)
        return retriever.count() if retriever is not None else 0

    def subject_terms(self, session_id: Optional[str]) -> List[str]:
        """What the session's documents are called, as phrases a question may use.

        ``"Kestrel_K2-field manual.pdf"`` -> ``"kestrel k2 field manual"``.
        """
        terms: List[str] = []
        for document in self.list(session_id):
            stem = document.name.rpartition(".")[0] or document.name
            phrase = " ".join(re.findall(r"[a-z0-9]+", stem.lower()))
            if len(phrase) >= 4 and not phrase.replace(" ", "").isdigit():
                terms.append(phrase)
        return list(dict.fromkeys(terms))

    def retriever_for(self, session_id: Optional[str]) -> Optional[Retriever]:
        """The retriever over a session's uploads, or ``None`` if it has none.

        Reading never creates a collection: a session that uploaded nothing
        (or an ID that is not a session ID) simply has no documents.
        """
        collection = self._collection_name(session_id)
        if collection is None:
            return None
        return self._session(collection, create=False)

    def purge_expired(self) -> int:
        """Delete the collections of sessions whose last upload is too old.

        Returns how many sessions were deleted. Runs when the store is first
        used for an upload, so files left behind by closed browser sessions
        do not pile up on disk.
        """
        limits = self.settings.uploads
        cutoff = self._now() - timedelta(hours=limits.session_ttl_hours)
        removed = 0
        for name in self._collection_names():
            lock = self._session_lock(name)
            if not lock.acquire(blocking=False):
                continue  # that session is changing its documents right now: it is not idle
            try:
                retriever = self._session(name, create=False)
                if retriever is None:
                    continue
                stamps = [str(m.get("uploaded_at", "")) for m in retriever.chunk_metadata()]
                latest = max(stamps, default="")
                try:
                    expired = not latest or datetime.fromisoformat(latest) < cutoff
                except ValueError:
                    expired = True
                if expired:
                    self._drop(name)
                    removed += 1
            finally:
                lock.release()
        return removed

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _purge_if_due(self) -> None:
        """Look for expired sessions at most every few minutes."""
        now = self._now()
        with self._lock:
            due = self._last_purge is None or now - self._last_purge >= _PURGE_INTERVAL
            if due:
                self._last_purge = now
        if due:
            try:
                self.purge_expired()
            except Exception:  # noqa: BLE001 - clean-up must never block an upload
                pass

    def _session_lock(self, collection: str) -> threading.RLock:
        with self._lock:
            return self._session_locks.setdefault(collection, threading.RLock())

    def _collection_name(self, session_id: Optional[str]) -> Optional[str]:
        """The collection of a session, or ``None`` for an unusable ID.

        The ID is hashed, so it is not written to disk and any accepted ID
        gives a valid collection name.
        """
        if not isinstance(session_id, str) or not _SESSION_ID.match(session_id):
            return None
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
        return f"{self.settings.uploads.collection_prefix}{digest}"

    def _collection_names(self) -> List[str]:
        prefix = self.settings.uploads.collection_prefix
        client = self._root._get_client()
        return [
            collection.name
            for collection in client.list_collections()
            if collection.name.startswith(prefix)
        ]

    def _session(self, collection: str, create: bool) -> Optional[Retriever]:
        with self._lock:
            retriever = self._sessions.get(collection)
            if retriever is None:
                if not create and collection not in self._collection_names():
                    return None
                retriever = self._root.sibling(collection)
                self._sessions[collection] = retriever
            return retriever

    def _drop(self, collection: Optional[str]) -> None:
        if collection is None:
            return
        with self._lock:
            retriever = self._sessions.pop(collection, None) or self._root.sibling(collection)
        retriever.drop()

    @staticmethod
    def _unique_name(name: str, existing: Any) -> str:
        """Keep names distinct within a session, so a citation points at one file."""
        taken = {document.name.lower() for document in existing}
        if name.lower() not in taken:
            return name
        stem, dot, extension = name.rpartition(".")
        if not dot:
            stem, extension = name, ""
        for number in range(2, 1000):
            candidate = f"{stem} ({number})" + (f".{extension}" if extension else "")
            if candidate.lower() not in taken:
                return candidate
        return name
