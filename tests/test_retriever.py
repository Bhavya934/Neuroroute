"""Tests for the retriever.

A tiny word-counting embedding replaces ChromaDB's real model, so the tests
run offline and download nothing. Two texts are "similar" here when they
share words.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.components.retriever import Retriever, chunk_text, split_sections
from app.config import RAGSettings, Settings, get_settings


class WordHashEmbedding(EmbeddingFunction[Documents]):
    """Deterministic test embedding: one slot per hashed word."""

    DIMENSIONS = 256

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors: List[Any] = []
        for text in input:
            vector = np.zeros(self.DIMENSIONS, dtype=np.float32)
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vector[zlib.crc32(word.encode()) % self.DIMENSIONS] += 1.0
            vectors.append(vector)
        return vectors

    @staticmethod
    def name() -> str:
        return "word-hash-test"

    def get_config(self) -> Dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "WordHashEmbedding":
        return WordHashEmbedding()


@pytest.fixture()
def docs_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "refunds.md").write_text(
        "Refund policy. Monthly plans get a full refund within 7 days of payment.",
        encoding="utf-8",
    )
    (folder / "limits.txt").write_text(
        "API rate limits. The Pro plan allows 600 requests per minute.",
        encoding="utf-8",
    )
    (folder / "notes.pdf").write_text("This file type is not indexed.", encoding="utf-8")
    return folder


@pytest.fixture()
def settings(tmp_path: Path, docs_dir: Path) -> Settings:
    rag = RAGSettings(docs_dir=docs_dir, persist_dir=tmp_path / "chroma", min_relevance=0.0)
    return get_settings().model_copy(update={"rag": rag})


def make_retriever(settings: Settings) -> Retriever:
    return Retriever(settings=settings, embedding_function=WordHashEmbedding())


# --------------------------------------------------------------------------- #
# chunk_text
# --------------------------------------------------------------------------- #


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("Hello world.", chunk_size=100, chunk_overlap=10) == ["Hello world."]


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("   \n  ", chunk_size=100, chunk_overlap=10) == []


def test_long_text_is_split_within_size_and_loses_nothing() -> None:
    words = [f"word{i}" for i in range(400)]
    chunks = chunk_text(" ".join(words), chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    # Every word appears whole in at least one chunk.
    seen = {word for chunk in chunks for word in chunk.split()}
    assert set(words) <= seen


def test_chunks_prefer_paragraph_boundaries() -> None:
    text = ("a" * 70) + "\n\n" + ("b" * 70)
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
    assert chunks == ["a" * 70, "b" * 70]


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, chunk_overlap=100)


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #


def test_index_counts_chunks_and_skips_unsupported_files(settings: Settings) -> None:
    retriever = make_retriever(settings)
    assert retriever.index_documents() == 2
    assert retriever.count() == 2


def test_retrieve_ranks_the_matching_document_first(settings: Settings) -> None:
    retriever = make_retriever(settings)
    retriever.index_documents()

    results = retriever.retrieve("refund within 7 days")
    assert results[0].source == "refunds.md"
    assert 0 <= results[0].score <= 1
    assert results == sorted(results, key=lambda doc: doc.score, reverse=True)

    assert retriever.retrieve("requests per minute")[0].source == "limits.txt"


def test_retrieve_builds_the_index_on_first_use(settings: Settings) -> None:
    retriever = make_retriever(settings)
    assert retriever.count() == 0
    assert retriever.retrieve("refund")  # indexes automatically
    assert retriever.count() == 2


def test_irrelevant_chunks_are_filtered_out(settings: Settings) -> None:
    retriever = make_retriever(settings)
    retriever.index_documents()
    assert retriever.retrieve("zebra giraffe elephant", min_relevance=0.3) == []


def test_top_k_limits_the_number_of_results(settings: Settings) -> None:
    retriever = make_retriever(settings)
    retriever.index_documents()
    assert len(retriever.retrieve("plan", top_k=1)) == 1


def test_reindexing_does_not_duplicate_and_drops_deleted_files(
    settings: Settings, docs_dir: Path
) -> None:
    retriever = make_retriever(settings)
    retriever.index_documents()
    retriever.index_documents()
    assert retriever.count() == 2

    (docs_dir / "limits.txt").unlink()
    assert retriever.index_documents() == 1
    assert retriever.count() == 1


def test_missing_docs_folder_raises(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        make_retriever(settings).index_documents(tmp_path / "nope")


def test_repeated_query_is_embedded_only_once(settings: Settings) -> None:
    class CountingEmbedding(WordHashEmbedding):
        calls = 0

        def __call__(self, input: Documents) -> Embeddings:
            CountingEmbedding.calls += 1
            return super().__call__(input)

    retriever = Retriever(settings=settings, embedding_function=CountingEmbedding())
    retriever.index_documents()
    before = CountingEmbedding.calls

    first = retriever.retrieve("refund within 7 days")
    second = retriever.retrieve("refund within 7 days")

    assert CountingEmbedding.calls == before + 1
    assert first == second


# --------------------------------------------------------------------------- #
# Section chunks (one chunk per Markdown section, labelled with its heading)
# --------------------------------------------------------------------------- #

HANDBOOK = """# Acme Handbook

Welcome to the handbook.

## Free trial

The trial lasts 14 days. No credit card is needed.

## Refunds

Monthly plans get a full refund within 7 days of payment.

### Yearly plans

Yearly plans are refunded pro rata.
"""


def test_each_section_is_one_chunk_labelled_with_title_and_heading() -> None:
    chunks = split_sections(HANDBOOK, chunk_size=800, chunk_overlap=100)

    assert chunks == [
        "Acme Handbook\nWelcome to the handbook.",
        "Acme Handbook - Free trial\nThe trial lasts 14 days. No credit card is needed.",
        "Acme Handbook - Refunds\nMonthly plans get a full refund within 7 days of payment.",
        "Acme Handbook - Yearly plans\nYearly plans are refunded pro rata.",
    ]
    # A chunk no longer mixes sections: the refund chunk says nothing about the trial.
    assert "trial" not in chunks[2]


def test_section_labels_can_leave_out_the_title() -> None:
    chunks = split_sections(HANDBOOK, chunk_size=800, chunk_overlap=100, title_prefix=False)
    assert chunks[1].startswith("Free trial\n")
    assert chunks[0] == "Welcome to the handbook."


def test_long_section_is_cut_further_and_every_piece_keeps_its_label() -> None:
    body = " ".join(f"word{i}" for i in range(300))
    chunks = split_sections(f"# Guide\n\n## Limits\n\n{body}\n", chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(chunk.startswith("Guide - Limits\n") for chunk in chunks)
    assert {f"word{i}" for i in range(300)} <= {word for chunk in chunks for word in chunk.split()}


def test_text_without_headings_is_chunked_by_size_as_before() -> None:
    text = ("a" * 70) + "\n\n" + ("b" * 70)
    assert split_sections(text, chunk_size=100, chunk_overlap=0) == chunk_text(text, 100, 0)
    assert split_sections("", chunk_size=100, chunk_overlap=0) == []


def test_index_uses_section_chunks_unless_switched_off(settings: Settings, docs_dir: Path) -> None:
    (docs_dir / "handbook.md").write_text(HANDBOOK, encoding="utf-8")

    sections = make_retriever(settings)
    assert sections.index_documents() == 2 + 4
    top = sections.retrieve("how long does the free trial last", top_k=1)[0]
    assert top.content.startswith("Acme Handbook - Free trial")

    fixed_rag = settings.rag.model_copy(
        update={"section_chunks": False, "collection_name": "fixed_size"}
    )
    fixed = make_retriever(settings.model_copy(update={"rag": fixed_rag}))
    assert fixed.index_documents() == 2 + 1  # the short handbook is a single mixed chunk


# --------------------------------------------------------------------------- #
# Hybrid ranking (keywords reorder; the relevance cut-off still decides entry)
# --------------------------------------------------------------------------- #

RANKING_Q = "how long is the trial"


@pytest.fixture()
def ranking_docs(tmp_path: Path) -> Path:
    folder = tmp_path / "ranking"
    folder.mkdir()
    # Shares the query's filler words, but not the word that matters.
    (folder / "filler.txt").write_text("how long is the contract term", encoding="utf-8")
    # Has the word that matters, in different phrasing.
    (folder / "trial.txt").write_text("the trial is 14 days", encoding="utf-8")
    (folder / "other.txt").write_text("servers run in three regions", encoding="utf-8")
    return folder


def ranking_retriever(tmp_path: Path, docs: Path, **rag_fields: Any) -> Retriever:
    fields = {"docs_dir": docs, "persist_dir": tmp_path / "chroma", "min_relevance": 0.0}
    fields.update(rag_fields)
    settings = get_settings().model_copy(update={"rag": RAGSettings(**fields)})
    retriever = make_retriever(settings)
    retriever.index_documents()
    return retriever


def test_keyword_match_moves_the_passage_with_the_asked_for_word_up(
    tmp_path: Path, ranking_docs: Path
) -> None:
    semantic = ranking_retriever(tmp_path, ranking_docs, hybrid=False, collection_name="sem")
    hybrid = ranking_retriever(tmp_path, ranking_docs, hybrid=True, collection_name="hyb")

    by_meaning = semantic.retrieve(RANKING_Q, top_k=2)
    by_both = hybrid.retrieve(RANKING_Q, top_k=2)

    assert [doc.source for doc in by_meaning] == ["filler.txt", "trial.txt"]
    assert [doc.source for doc in by_both] == ["trial.txt", "filler.txt"]
    # ``score`` stays the semantic relevance: the keyword side only changes the order.
    assert {doc.source: doc.score for doc in by_both} == pytest.approx(
        {doc.source: doc.score for doc in by_meaning}
    )
    # With room for one passage, the one that holds the asked-for word is read.
    assert hybrid.retrieve(RANKING_Q, top_k=1)[0].source == "trial.txt"


def test_keyword_match_never_admits_a_passage_below_the_relevance_cutoff(
    tmp_path: Path, ranking_docs: Path
) -> None:
    loose = ranking_retriever(tmp_path, ranking_docs, hybrid=True, collection_name="loose")
    trial_score = next(
        doc.score for doc in loose.retrieve(RANKING_Q, top_k=3) if doc.source == "trial.txt"
    )
    cutoff = trial_score + 0.05  # just above the keyword-matching passage

    strict = ranking_retriever(
        tmp_path, ranking_docs, hybrid=True, collection_name="strict", min_relevance=cutoff
    )
    kept = strict.retrieve(RANKING_Q, top_k=3)

    assert [doc.source for doc in kept] == ["filler.txt"]  # a perfect keyword match is not enough
    assert all(doc.score >= cutoff for doc in kept)
    # An off-topic query still returns nothing at all.
    assert strict.retrieve("zebra giraffe elephant") == []


def test_keyword_match_reaches_passages_outside_the_semantic_candidates(
    tmp_path: Path, ranking_docs: Path
) -> None:
    for number in range(12):  # passages closer in wording than the one that matters
        (ranking_docs / f"filler{number}.txt").write_text(
            f"how long is the contract in region {number} for annual teams", encoding="utf-8"
        )
    (ranking_docs / "trial.txt").write_text("trial is free for 14 days", encoding="utf-8")
    hybrid = ranking_retriever(
        tmp_path, ranking_docs, hybrid=True, collection_name="pool", candidate_pool=1
    )
    semantic = ranking_retriever(tmp_path, ranking_docs, hybrid=False, collection_name="pool_sem")

    # 15 passages, and the 9 closest in wording (3 x top_k) do not include it.
    assert "trial.txt" not in [doc.source for doc in semantic.retrieve(RANKING_Q, top_k=9)]
    found = hybrid.retrieve(RANKING_Q, top_k=3)
    assert "trial.txt" in [doc.source for doc in found]
    assert all(0 <= doc.score <= 1 for doc in found)
    # Its relevance is still its semantic score, measured against the query.
    trial = next(doc for doc in found if doc.source == "trial.txt")
    in_full = semantic.retrieve(RANKING_Q, top_k=15)
    assert trial.score == pytest.approx(
        next(doc.score for doc in in_full if doc.source == "trial.txt"), abs=1e-4
    )


def test_reindexing_refreshes_the_keyword_index(tmp_path: Path, ranking_docs: Path) -> None:
    hybrid = ranking_retriever(tmp_path, ranking_docs, hybrid=True, collection_name="fresh")
    assert hybrid.retrieve(RANKING_Q, top_k=1)[0].source == "trial.txt"

    (ranking_docs / "trial.txt").unlink()
    hybrid.index_documents()
    assert "trial.txt" not in [doc.source for doc in hybrid.retrieve(RANKING_Q, top_k=3)]


def test_best_relevance_ignores_the_cutoff_and_the_keywords(settings: Settings) -> None:
    retriever = make_retriever(settings)
    retriever.index_documents()

    best = retriever.best_relevance("refund within 7 days")
    assert best == pytest.approx(retriever.retrieve("refund within 7 days", top_k=1)[0].score)
    assert 0 <= retriever.best_relevance("zebra giraffe elephant") < 0.3


def test_embedding_helpers_use_the_index_model_and_the_query_cache(settings: Settings) -> None:
    retriever = make_retriever(settings)
    vectors = retriever.embed_texts(["refund policy", "rate limits"])
    assert len(vectors) == 2 and len(vectors[0]) == WordHashEmbedding.DIMENSIONS
    first = retriever.embed_query("refund within 7 days")
    assert retriever.embed_query("refund within 7 days") is first  # cached, not embedded again
