"""RAG component: a local ChromaDB vector store over ``data/sample_docs``.

How it works:

1. ``index_documents`` reads every ``.md`` / ``.txt`` file, splits it into
   overlapping chunks, and stores the chunks in ChromaDB. ChromaDB turns each
   chunk into an embedding (a list of numbers that captures its meaning)
   using its built-in MiniLM model, which runs locally.
2. ``retrieve`` embeds the query the same way and scores every candidate
   chunk by closeness of meaning (cosine similarity, the 0-1 *relevance*).
3. **Hybrid ranking.** Meaning alone can miss a passage that holds the exact
   word asked for ("free trial", "GST") when another passage is about the
   same general subject. So a keyword score (BM25, computed in memory over
   the same chunks) is added to the relevance as a bonus before the best
   ``top_k`` are picked. The relevance cut-off is unchanged: a passage whose
   meaning is too far from the question is never returned, whatever words it
   shares with it.

The first real indexing run downloads the embedding model (about 80 MB) to
``~/.cache/chroma``. After that everything is offline.

**Knowledge bases.** The built-in documents live in one collection. Files a
user uploads live in a separate collection per session (see
``app/components/documents.py``), searched by a second ``Retriever`` that
shares this one's embedding model, database and query cache. ``retrieve`` and
``best_relevance`` take an optional ``scope`` that says which of the two to
read; without it they read the built-in documents exactly as before.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
from collections import Counter
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import InternalError as ChromaInternalError
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.components.text import TermCoverage, keyword_terms, term_coverage  # noqa: F401
from app.config import Settings, get_settings
from app.models.schemas import KnowledgeBase, KnowledgeScope, RetrievedDocument

#: File types that are indexed.
SUPPORTED_EXTENSIONS = (".md", ".txt")

#: How many query embeddings to remember (see ``Retriever._embed_query``).
_QUERY_CACHE_SIZE = 256

#: Where a chunk may be cut, best choice first: paragraph, line, sentence, word.
_BREAK_POINTS = ("\n\n", "\n", ". ", " ")

#: BM25 constants (the usual defaults).
_BM25_K1 = 1.5
_BM25_B = 0.75


#: Texts embedded per ONNX run (ChromaDB's default is 32).
_EMBED_BATCH = 8

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

#: ChromaDB 1.5.9 can lose a collection's HNSW segment reader inside a running process after
#: another collection is created in the same client ("Error creating hnsw segment reader:
#: Nothing found on disk"). The data on disk is intact and a fresh Chroma system reads it
#: (docs/investigations/chromadb_hnsw_flake.md). Only this error is recovered from, once.
_SEGMENT_READER_FAULT = "hnsw segment reader"
#: Serialises opening and reopening the database client across threads.
_CLIENT_LOCK = threading.RLock()


def is_segment_reader_fault(exc: BaseException) -> bool:
    """True for ChromaDB's in-process segment-reader fault (and nothing else)."""
    return isinstance(exc, ChromaInternalError) and _SEGMENT_READER_FAULT in str(exc)


class LeanMiniLM(ONNXMiniLM_L6_V2):
    """ChromaDB's MiniLM embedder with a lower memory peak: same model, same vectors.

    Texts are embedded 8 at a time instead of 32, and ONNX Runtime's memory
    arena, which keeps the memory of the largest batch for good, is off.
    Embedding 200 long passages peaked at about 690 MB with the defaults and
    about 305 MB this way (measured on 5 December 2026), which decides whether
    the demo fits a 512 MB server. The vectors agree to six decimals.
    """

    def _forward(self, documents: List[str], batch_size: int = _EMBED_BATCH) -> Any:
        return super()._forward(documents, batch_size=min(batch_size, _EMBED_BATCH))

    @cached_property
    def model(self) -> Any:  # same session as ChromaDB's, without the arena
        options = self.ort.SessionOptions()
        options.log_severity_level = 3
        options.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_cpu_mem_arena = False
        providers = [
            provider
            for provider in (self._preferred_providers or self.ort.get_available_providers())
            if provider != "CoreMLExecutionProvider"
        ]
        return self.ort.InferenceSession(
            os.path.join(self.DOWNLOAD_PATH, self.EXTRACTED_FOLDER_NAME, "model.onnx"),
            providers=providers,
            sess_options=options,
        )


class _KeywordIndex:
    """BM25 over the indexed chunks, kept in memory.

    BM25 scores a chunk by the query words it contains: a rare word counts
    for more than a common one, and repeating a word helps less each time.
    """

    def __init__(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        self.ids = list(ids)
        self._counts = [Counter(keyword_terms(text)) for text in texts]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._average_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 1.0
        self._document_frequency: Counter[str] = Counter(
            term for counts in self._counts for term in counts
        )

    def __len__(self) -> int:
        return len(self.ids)

    def _idf(self, term: str) -> float:
        total = len(self.ids)
        frequency = self._document_frequency.get(term, 0)
        return math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))

    def match(self, query: str) -> Dict[str, float]:
        """Return ``{chunk id: keyword match}`` for the chunks sharing a query word.

        The match is 0-1: the chunk's BM25 score as a share of what a chunk
        mentioning *every* query word once would score. A chunk that only
        shares a common word with the query therefore gets a small value.
        """
        terms = list(dict.fromkeys(keyword_terms(query)))
        ideal = sum(self._idf(term) for term in terms)
        if ideal <= 0:
            return {}
        matches: Dict[str, float] = {}
        for chunk_id, counts, length in zip(self.ids, self._counts, self._lengths):
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * length / self._average_length)
                score += self._idf(term) * frequency * (_BM25_K1 + 1) / (frequency + norm)
            if score > 0:
                matches[chunk_id] = min(1.0, score / ideal)
        return matches


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into chunks of at most ``chunk_size`` characters.

    Consecutive chunks share about ``chunk_overlap`` characters so a fact that
    sits on a boundary still appears whole in one chunk. Cuts are made at a
    paragraph, line, sentence or word boundary where possible.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")

    text = text.strip()
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Look for a clean break in the second half of the window.
            earliest_cut = start + chunk_size // 2
            for separator in _BREAK_POINTS:
                cut = text.rfind(separator, earliest_cut, end)
                if cut != -1:
                    end = cut + len(separator)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        # Step back by the overlap, but always move forward.
        start = max(end - chunk_overlap, start + 1)
    return chunks


_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*\S)[ \t]*$")


def split_sections(
    text: str, chunk_size: int, chunk_overlap: int, title_prefix: bool = True
) -> List[str]:
    """Split a Markdown document into one chunk per section.

    A chunk cut every N characters mixes several sections, so its embedding
    is about none of them in particular and a specific question matches it
    poorly. Here every section under a heading becomes its own chunk, and
    each chunk starts with the document title and its section heading, so it
    still says what it is about when read on its own. A section longer than
    ``chunk_size`` is cut further with ``chunk_text``. Text with no headings
    is chunked by size as before.
    """
    title = ""
    heading = ""
    body: List[str] = []
    sections: List[tuple[str, str]] = []

    def close() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((heading, content))
        body.clear()

    found_heading = False
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match is None:
            body.append(line)
            continue
        found_heading = True
        close()
        if len(match.group(1)) == 1 and not title:
            title, heading = match.group(2), ""
        else:
            heading = match.group(2)
    close()
    if not found_heading:
        return chunk_text(text, chunk_size, chunk_overlap)

    chunks: List[str] = []
    for section_heading, content in sections:
        label = " - ".join(
            part for part in ((title if title_prefix else ""), section_heading) if part
        )
        for piece in chunk_text(content, chunk_size, chunk_overlap):
            chunks.append(f"{label}\n{piece}" if label else piece)
    return chunks


class Retriever:
    """Indexes documents and returns the chunks most relevant to a query."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_function: Optional[Any] = None,
        collection_name: Optional[str] = None,
        auto_index: bool = True,
    ) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            embedding_function: Custom ChromaDB embedding function. Leave
                empty to use ChromaDB's built-in local MiniLM model; tests
                pass a tiny fake so nothing is downloaded.
            collection_name: Collection to read and write. Defaults to the
                built-in documents' collection (``rag.collection_name``).
            auto_index: Index ``rag.docs_dir`` on first use when the
                collection is empty. Off for collections of uploaded files.
        """
        self.settings: Settings = settings or get_settings()
        self._collection_name: str = collection_name or self.settings.rag.collection_name
        self._auto_index: bool = auto_index
        #: Uploaded documents, created on first use (see ``uploads``).
        self._uploads: Optional[Any] = None
        # One MiniLM instance is created here and reused for every call.
        # (ChromaDB's implicit default reloads the model on each query, which
        # adds roughly 0.7 s per retrieval.) Creating it is cheap: the model
        # file is only loaded the first time text is embedded.
        if embedding_function is None and self.settings.rag.embedding_model_dir is not None:
            # ChromaDB reads the model's folder from this class attribute.
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = self.settings.rag.embedding_model_dir / "all-MiniLM-L6-v2"
        self._embedding_function: Any = embedding_function or LeanMiniLM()
        #: Name of the built-in embedding model; ``None`` with a custom function.
        self._embedding_name: Optional[str] = (
            None if embedding_function is not None else "onnx-all-MiniLM-L6-v2"
        )
        self._client: Optional[Any] = None
        self._collection: Optional[Any] = None
        self._query_cache: Dict[str, Any] = {}
        self._keyword_index: Optional[_KeywordIndex] = None
        #: The retriever whose database client this one uses (set for siblings).
        self._parent: Optional["Retriever"] = None
        #: Bumped each time the database client is reopened after the segment-reader fault
        #: (kept on the root); a collection handle from an older client is reopened on next use.
        self._client_generation: int = 0
        self._collection_generation: int = -1
        #: How many times this retriever recovered from the segment-reader fault.
        self.recoveries: int = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def index_documents(self, docs_dir: Optional[Path] = None, reset: bool = True) -> int:
        """Chunk and index every document in ``docs_dir``.

        Args:
            docs_dir: Folder to index. Defaults to ``settings.rag.docs_dir``.
            reset: Delete the existing index first, so removed or edited
                files do not leave stale chunks behind.

        Returns:
            The number of chunks stored.
        """
        rag = self.settings.rag
        docs_dir = Path(docs_dir or rag.docs_dir)
        if not docs_dir.is_dir():
            raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

        if reset:
            self._reset_collection()

        ids: List[str] = []
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        for path in sorted(docs_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            source = path.relative_to(docs_dir).as_posix()
            content = path.read_text(encoding="utf-8", errors="replace")
            if rag.section_chunks:
                chunks = split_sections(content, rag.chunk_size, rag.chunk_overlap, rag.title_prefix)
            else:
                chunks = chunk_text(content, rag.chunk_size, rag.chunk_overlap)
            for index, chunk in enumerate(chunks):
                ids.append(f"{source}::{index}")
                texts.append(chunk)
                metadatas.append({"source": source, "chunk_index": index})

        if ids:
            # upsert = insert, or replace a chunk that has the same ID.
            self._get_collection().upsert(ids=ids, documents=texts, metadatas=metadatas)
        self._keyword_index = None  # rebuilt from the new chunks on next use
        return len(ids)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_relevance: Optional[float] = None,
        scope: Optional[KnowledgeScope] = None,
    ) -> List[RetrievedDocument]:
        """Return the best chunks for the query, best first.

        Each chunk's ``score`` is its relevance: the cosine similarity of its
        meaning to the query's. Chunks below ``min_relevance`` are dropped,
        so an off-topic query returns an empty list instead of misleading
        context. With ``rag.hybrid`` on, the order (and so which chunks make
        the ``top_k``) also rewards chunks that contain the query's words.

        ``scope`` chooses the knowledge base: the built-in documents (the
        default, also when ``scope`` is left out), one session's uploaded
        files, or both. The same cut-off and ranking apply to every chunk
        wherever it comes from.
        """
        rag = self.settings.rag
        top_k = top_k or rag.top_k
        min_relevance = rag.min_relevance if min_relevance is None else min_relevance
        if scope is None or scope.is_default:
            ranked = self._ranked(query, top_k, min_relevance)
        else:
            ranked = [
                pair
                for member in self._members(scope)
                for pair in member._ranked(query, top_k, min_relevance)
            ]
            ranked.sort(key=lambda pair: -pair[0])
        return [document for _, document in ranked[:top_k]]

    def _ranked(
        self, query: str, top_k: int, min_relevance: float
    ) -> List[Tuple[float, RetrievedDocument]]:
        """This collection's chunks at or above ``min_relevance``, as (rank, chunk), best first.

        The rank is the relevance plus the keyword bonus. It only orders the
        chunks; ``RetrievedDocument.score`` stays the plain relevance.
        """
        rag = self.settings.rag
        total = self.count()
        if total == 0 and self._auto_index and rag.docs_dir.is_dir():
            # First use: build the index automatically.
            total = self.index_documents()
        if total == 0:
            return []

        hybrid = rag.hybrid and rag.keyword_weight > 0
        # Without the keyword side only the closest top_k are needed.
        pool = min(total, max(top_k * 3, rag.candidate_pool)) if hybrid else min(top_k, total)
        embedding = self._embed_query(query)
        result = self._read(
            lambda collection: collection.query(
                query_embeddings=[embedding],
                n_results=pool,
                include=["documents", "metadatas", "distances"],
            )
        )
        # Results come back as one list per query; we sent a single query.
        candidates: Dict[str, RetrievedDocument] = {
            doc_id: self._document(doc_id, text, metadata, self._distance_to_score(distance))
            for doc_id, text, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        }

        keyword: Dict[str, float] = {}
        if hybrid:
            keyword = self._get_keyword_index().match(query)
            # Chunks found by their words but outside the semantic pool.
            outside = sorted(
                (doc_id for doc_id in keyword if doc_id not in candidates),
                key=lambda doc_id: -keyword[doc_id],
            )[:pool]
            candidates.update(self._fetch(outside, embedding))

        kept = [document for document in candidates.values() if document.score >= min_relevance]
        kept.sort(
            key=lambda document: -(
                document.score + rag.keyword_weight * keyword.get(document.doc_id, 0.0)
            )
        )
        return [
            (document.score + rag.keyword_weight * keyword.get(document.doc_id, 0.0), document)
            for document in kept
        ]

    def best_relevance(self, query: str, scope: Optional[KnowledgeScope] = None) -> float:
        """Relevance (0-1) of the chunk closest in meaning to the query; 0 if none.

        With a ``scope``, the best over the knowledge bases it names.
        """
        if scope is not None and not scope.is_default:
            return max(
                (member.best_relevance(query) for member in self._members(scope)), default=0.0
            )
        total = self.count()
        if total == 0 and self._auto_index and self.settings.rag.docs_dir.is_dir():
            total = self.index_documents()
        if total == 0:
            return 0.0
        embedding = self._embed_query(query)
        result = self._read(
            lambda collection: collection.query(
                query_embeddings=[embedding], n_results=1, include=["distances"]
            )
        )
        distances = result["distances"][0]
        return self._distance_to_score(distances[0]) if distances else 0.0

    def embed_texts(self, texts: Sequence[str]) -> List[Any]:
        """Embed texts with the index's own model (used by the risk detector)."""
        return list(self._embedding_function(list(texts)))

    def embed_query(self, query: str) -> Any:
        """Embed a query, sharing the cache that retrieval uses."""
        return self._embed_query(query)

    def embedding_cache_file(self, texts: Sequence[str]) -> Optional[Path]:
        """Where the embeddings of a fixed list of texts may be kept on disk.

        The file name depends on the embedding model and on the texts, so a
        change to either is never answered from an old file. ``None`` with a
        custom embedding function (tests): nothing is written then.
        """
        if self._embedding_name is None:
            return None
        digest = hashlib.sha256("\n".join([self._embedding_name, *texts]).encode("utf-8"))
        return self.settings.rag.persist_dir / f"embeddings_{digest.hexdigest()[:16]}.npy"

    def count(self) -> int:
        """Return how many chunks are in the index."""
        return int(self._read(lambda collection: collection.count()))

    # ------------------------------------------------------------------ #
    # Knowledge bases
    # ------------------------------------------------------------------ #

    @property
    def uploads(self) -> Any:
        """The store of uploaded documents (``UploadStore``), created on first use."""
        if self._uploads is None:
            from app.components.documents import UploadStore  # imports this module

            self._uploads = UploadStore(self)
        return self._uploads

    def sibling(self, collection_name: str) -> "Retriever":
        """A retriever over another collection of the same database.

        It shares this one's embedding model, database connection and query
        cache, so a query is embedded once however many collections are read.
        It never indexes the built-in documents into its collection.
        """
        other = Retriever(
            self.settings,
            embedding_function=self._embedding_function,
            collection_name=collection_name,
            auto_index=False,
        )
        other._embedding_name = self._embedding_name
        other._parent = self._root()  # the client is looked up through it, so a reopen reaches every collection
        other._query_cache = self._query_cache
        return other

    def count_in(self, scope: Optional[KnowledgeScope] = None) -> int:
        """How many chunks the scope can read (the built-in documents without one)."""
        if scope is None or scope.is_default:
            return self.count()
        return sum(member.count() for member in self._members(scope))

    def subject_terms(self, scope: Optional[KnowledgeScope] = None) -> List[str]:
        """Names the scope's documents are about (see ``rag.subject_terms``)."""
        if scope is None or scope.is_default:
            return list(self.settings.rag.subject_terms)
        terms = list(self.settings.rag.subject_terms) if scope.uses_default else []
        if scope.uses_custom:
            terms.extend(self.uploads.subject_terms(scope.session_id))
        return terms

    def _members(self, scope: KnowledgeScope) -> List["Retriever"]:
        """The retrievers that hold the scope's documents."""
        members: List[Retriever] = [self] if scope.uses_default else []
        if scope.uses_custom:
            custom = self.uploads.retriever_for(scope.session_id)
            if custom is not None:
                members.append(custom)
        return members

    def write_chunks(
        self, ids: Sequence[str], texts: Sequence[str], metadatas: Sequence[Dict[str, Any]]
    ) -> None:
        """Embed and store chunks (replacing any that have the same ID)."""
        if ids:
            self._get_collection().upsert(
                ids=list(ids), documents=list(texts), metadatas=list(metadatas)
            )
        self._keyword_index = None

    def delete_chunks(self, where: Dict[str, Any]) -> None:
        """Delete the chunks whose metadata matches ``where``."""
        self._get_collection().delete(where=where)
        self._keyword_index = None

    def chunk_metadata(self, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """The metadata of every stored chunk (or of those matching ``where``)."""
        stored = self._read(lambda collection: collection.get(where=where, include=["metadatas"]))
        return [dict(metadata or {}) for metadata in stored["metadatas"]]

    def drop(self) -> None:
        """Delete this retriever's whole collection."""
        self._reset_collection()

    def clear_query_cache(self) -> None:
        """Forget remembered query embeddings.

        The benchmark calls this before each run, so an approach never gets a
        query's embedding for free because another approach asked first.
        """
        self._query_cache.clear()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _embed_query(self, query: str) -> Any:
        """Turn a query into an embedding, remembering recent ones.

        Embedding is the slow part of retrieval (the vector search itself
        takes a few milliseconds). Caching means a query that is retried on a
        stronger route after escalation does not pay for it twice.
        """
        if query not in self._query_cache:
            if len(self._query_cache) >= _QUERY_CACHE_SIZE:
                # Drop the oldest entry (dicts keep insertion order).
                self._query_cache.pop(next(iter(self._query_cache)))
            self._query_cache[query] = self._embedding_function([query])[0]
        return self._query_cache[query]

    @staticmethod
    def _distance_to_score(distance: float) -> float:
        """Convert cosine distance (0 = identical, 2 = opposite) to a 0-1 score."""
        return max(0.0, min(1.0, 1.0 - float(distance)))

    @staticmethod
    def _document(doc_id: str, text: str, metadata: Any, score: float) -> RetrievedDocument:
        metadata = metadata or {}
        page = metadata.get("page")
        return RetrievedDocument(
            doc_id=doc_id,
            content=text,
            source=str(metadata.get("source", "unknown")),
            score=score,
            page=int(page) if page else None,
            knowledge_base=KnowledgeBase(metadata.get("kb", KnowledgeBase.DEFAULT.value)),
        )

    def _get_keyword_index(self) -> _KeywordIndex:
        """Build the in-memory keyword index on first use (and after re-indexing)."""
        if self._keyword_index is None or len(self._keyword_index) != self.count():
            stored = self._read(lambda collection: collection.get(include=["documents"]))
            self._keyword_index = _KeywordIndex(stored["ids"], stored["documents"])
        return self._keyword_index

    def _fetch(self, ids: Sequence[str], query_embedding: Any) -> Dict[str, RetrievedDocument]:
        """Load chunks by ID and score their relevance to the query embedding."""
        if not ids:
            return {}
        stored = self._read(
            lambda collection: collection.get(
                ids=list(ids), include=["documents", "metadatas", "embeddings"]
            )
        )
        query_vector = [float(value) for value in query_embedding]
        query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
        documents: Dict[str, RetrievedDocument] = {}
        for doc_id, text, metadata, vector in zip(
            stored["ids"], stored["documents"], stored["metadatas"], stored["embeddings"]
        ):
            values = [float(value) for value in vector]
            norm = math.sqrt(sum(value * value for value in values)) or 1.0
            cosine = sum(a * b for a, b in zip(query_vector, values)) / (query_norm * norm)
            documents[doc_id] = self._document(
                doc_id, text, metadata, max(0.0, min(1.0, cosine))
            )
        return documents

    def _root(self) -> "Retriever":
        """The retriever that owns the database client (itself unless a sibling)."""
        return self if self._parent is None else self._parent._root()

    def _get_client(self) -> Any:
        """Open the on-disk ChromaDB database on first use (shared by every sibling)."""
        root = self._root()
        if root._client is None:
            with _CLIENT_LOCK:
                if root._client is None:
                    persist_dir = root.settings.rag.persist_dir
                    persist_dir.mkdir(parents=True, exist_ok=True)
                    root._client = chromadb.PersistentClient(
                        path=str(persist_dir),
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
        return root._client

    def _get_collection(self) -> Any:
        """Open the collection, creating it (with cosine distance) if needed.

        A handle opened from a client that has since been reopened is replaced, so two
        Chroma systems never keep working on the same collection.
        """
        generation = self._root()._client_generation
        if self._collection is None or self._collection_generation != generation:
            self._collection = self._get_client().get_or_create_collection(
                name=self._collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=self._embedding_function,
            )
            self._collection_generation = generation
        return self._collection

    def _read(self, operation: Callable[[Any], _T]) -> _T:
        """Run one read on this collection.

        On ChromaDB's segment-reader fault (and only that), reopen the database client and
        retry once. Any other error, or the same fault again, is raised to the caller.
        """
        generation = self._root()._client_generation
        try:
            return operation(self._get_collection())
        except Exception as exc:
            if not is_segment_reader_fault(exc):
                raise
            logger.warning(
                "ChromaDB could not read collection %r (%s); reopening the database client "
                "and retrying once.",
                self._collection_name,
                exc,
            )
            self._reopen_client(generation)
            self.recoveries += 1
        return operation(self._get_collection())

    def _reopen_client(self, seen_generation: int) -> None:
        """Drop Chroma's cached system and this database's client, once per fault.

        If another thread has already reopened the client since ``seen_generation``, the
        new client is simply used. Requests already running on the old client finish on it.
        """
        root = self._root()
        with _CLIENT_LOCK:
            if root._client_generation != seen_generation:
                return
            SharedSystemClient.clear_system_cache()
            root._client = None
            root._client_generation += 1

    def _reset_collection(self) -> None:
        """Delete the collection so the next access recreates it empty."""
        client = self._get_client()
        name = self._collection_name
        if any(collection.name == name for collection in client.list_collections()):
            client.delete_collection(name)
        self._collection = None
        self._collection_generation = -1
        self._keyword_index = None
