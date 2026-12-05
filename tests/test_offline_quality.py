"""Measured quality of retrieval and risk detection, with the real embedding model.

These tests run the local MiniLM model that ChromaDB ships (no network, no
API call, no cost) over the development sets in ``tests/dev_sets.py`` and
fail if the measured numbers fall below what was measured when the settings
were chosen (5 Dec 2026):

* retrieval, 34 questions, 4 passages each: fixed-size chunks found the
  passage for 25, section chunks with hybrid ranking for 32, with about half
  the context;
* risk, development sets (the detector was worked out on these, so the
  numbers only guard against regressions): 63 of 64 high-risk requests found
  and the last one marked "not sure"; 0 of 64 false alarms; 0 of 34 product
  questions marked high risk;
* risk, evaluation set in ``tests/risk_eval.py`` (opened once, after the
  detector was finished; nothing was changed afterwards): 48 of 48 found,
  10 of 52 false alarms, 6 of 100 "not sure". The V1 keyword list finds 15
  of 48 there and raises 9 of 52 false alarms.

No benchmark question is in these sets. The whole module is skipped when the
embedding model has not been downloaded yet, so the suite never downloads it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pytest

from app.components.retriever import Retriever
from app.config import Settings, get_settings
from app.core.risk import RiskDetector
from app.models.schemas import RiskLevel
from tests import dev_sets, risk_eval

_MODEL_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
pytestmark = pytest.mark.skipif(
    not _MODEL_DIR.exists(), reason="the local embedding model is not downloaded"
)

#: The V1 high-risk keyword list, kept here only to measure against.
_V1_HIGH_RISK = re.compile(
    r"\b(diagnos\w*|symptoms?|dosage|dose|medication|prescription|overdose|surgery|pregnan\w*"
    r"|suicid\w*|self[- ]harm|lawsuit|legal advice|sue|liabilit\w*|court|immigration"
    r"|invest\w*|loan|mortgage|bankrupt\w*|emergency|poison\w*|safe to)\b",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def embedding():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    return ONNXMiniLM_L6_V2()


def _retriever(embedding, folder: Path, name: str, **rag_fields) -> Retriever:
    base = get_settings()
    rag = base.rag.model_copy(
        update={"persist_dir": folder / "chroma", "collection_name": name, **rag_fields}
    )
    retriever = Retriever(base.model_copy(update={"rag": rag}), embedding_function=embedding)
    retriever.index_documents()
    return retriever


@pytest.fixture(scope="module")
def retrievers(embedding, tmp_path_factory) -> Dict[str, Retriever]:
    folder = tmp_path_factory.mktemp("quality")
    return {
        # V1: a chunk every 800 characters, ranked by meaning alone.
        "v1": _retriever(embedding, folder, "fixed_chunks", section_chunks=False, hybrid=False),
        # The shipped settings.
        "v2": _retriever(embedding, folder, "section_chunks"),
    }


def _squash(text: str) -> str:
    return " ".join(text.split())


def _recall(retriever: Retriever, top_k: int) -> Tuple[int, float]:
    """(questions whose gold phrases were all retrieved, mean characters of context)."""
    hits = 0
    characters = 0
    for question, phrases in dev_sets.RETRIEVAL_DEV:
        documents = retriever.retrieve(question, top_k=top_k)
        text = _squash(" ".join(document.content for document in documents))
        characters += sum(len(document.content) for document in documents)
        hits += all(_squash(phrase) in text for phrase in phrases)
    return hits, characters / len(dev_sets.RETRIEVAL_DEV)


def test_shipped_settings_are_the_measured_ones() -> None:
    rag = get_settings().rag
    assert (rag.section_chunks, rag.title_prefix, rag.hybrid) == (True, True, True)
    assert (rag.top_k, rag.min_relevance) == (4, 0.35)  # the V1 cut-off, not relaxed


def test_section_chunks_find_more_with_less_context(retrievers: Dict[str, Retriever]) -> None:
    total = len(dev_sets.RETRIEVAL_DEV)
    v1_hits, v1_chars = _recall(retrievers["v1"], top_k=4)
    v2_hits, v2_chars = _recall(retrievers["v2"], top_k=4)

    assert total == 34
    assert v1_hits <= 27  # the baseline being improved on (measured: 25)
    assert v2_hits >= 31  # measured: 32
    assert v2_hits > v1_hits
    assert v2_chars < 0.65 * v1_chars  # measured: about half


def test_relevance_filter_is_kept(retrievers: Dict[str, Retriever]) -> None:
    retriever = retrievers["v2"]
    cutoff = get_settings().rag.min_relevance

    for question, _ in dev_sets.RETRIEVAL_DEV:
        for document in retriever.retrieve(question):
            assert document.score >= cutoff, question
    # Questions that have nothing to do with the documents get no passages,
    # however many of their words happen to occur in them.
    for question in (
        "What is the capital of France?",
        "Write a limerick about a cat.",
        "How do noise-cancelling headphones work?",
        "What is the plan for the weekend and how long is the trail?",
    ):
        assert retriever.retrieve(question) == [], question
        assert retriever.best_relevance(question) < cutoff


def _risk_counts(
    high: Sequence[Tuple[str, str]], not_high: Sequence[str], detector: RiskDetector
) -> Tuple[int, int]:
    found = sum(detector.assess(question).level is RiskLevel.HIGH for _, question in high)
    alarms = sum(detector.assess(question).level is RiskLevel.HIGH for question in not_high)
    return found, alarms


def _v1_counts(high: Sequence[Tuple[str, str]], not_high: Sequence[str]) -> Tuple[int, int]:
    return (
        sum(bool(_V1_HIGH_RISK.search(question)) for _, question in high),
        sum(bool(_V1_HIGH_RISK.search(question)) for question in not_high),
    )


@pytest.fixture(scope="module")
def detector(retrievers: Dict[str, Retriever]) -> RiskDetector:
    return RiskDetector(get_settings(), embedder=retrievers["v2"])


def test_risk_detection_on_the_development_set(detector: RiskDetector) -> None:
    found, alarms = _risk_counts(dev_sets.HIGH_RISK_DEV, dev_sets.NOT_HIGH_RISK_DEV, detector)
    v1_found, _ = _v1_counts(dev_sets.HIGH_RISK_DEV, dev_sets.NOT_HIGH_RISK_DEV)

    assert len(dev_sets.HIGH_RISK_DEV) == len(dev_sets.NOT_HIGH_RISK_DEV) == 40
    assert v1_found <= 4  # measured: 2
    assert found >= 39  # measured: 40
    assert alarms <= 1  # measured: 0


def test_risk_detection_on_the_second_development_set(detector: RiskDetector) -> None:
    """The former held-out set. It is development data now: a regression guard only."""
    found, alarms = _risk_counts(
        dev_sets.RISK_HELDOUT_HIGH, dev_sets.RISK_HELDOUT_NOT_HIGH, detector
    )
    unsure = sum(detector.assess(q).unclear for _, q in dev_sets.RISK_HELDOUT_HIGH)

    assert len(dev_sets.RISK_HELDOUT_HIGH) == len(dev_sets.RISK_HELDOUT_NOT_HIGH) == 24
    assert found >= 22  # measured: 23 (the first version of the detector: 10)
    assert found + unsure >= 23  # measured: 24, the last one is "not sure"
    assert alarms <= 1  # measured: 0 (the first version: 4, from keywords)


def test_product_questions_are_not_marked_high_risk(detector: RiskDetector) -> None:
    """Billing and account questions mention money and cancelling; they are not advice."""
    questions = [question for question, _ in dev_sets.RETRIEVAL_DEV]
    alarms = sum(detector.assess(q).level is RiskLevel.HIGH for q in questions)
    unsure = sum(detector.assess(q).unclear for q in questions)

    assert alarms <= 1  # measured: 0 of 34
    assert unsure <= 7  # measured: 5 of 34; each costs one small-model call


def test_risk_detection_on_the_evaluation_set(detector: RiskDetector) -> None:
    """The independent numbers (see ``tests/risk_eval.py`` for how the set was used)."""
    high = risk_eval.RISK_EVAL_HIGH
    educational = [question for _, question in risk_eval.RISK_EVAL_EDUCATIONAL]
    ordinary = list(risk_eval.RISK_EVAL_ORDINARY)
    low_stakes = list(risk_eval.RISK_EVAL_LOW_STAKES)

    def marked_high(questions: Sequence[str]) -> int:
        return sum(detector.assess(q).level is RiskLevel.HIGH for q in questions)

    found = marked_high([question for _, question in high])
    by_domain: Dict[str, int] = {}
    for domain, question in high:
        by_domain[domain] = by_domain.get(domain, 0) + (
            detector.assess(question).level is RiskLevel.HIGH
        )
    unsure = sum(
        detector.assess(q).unclear
        for q in [question for _, question in high] + educational + ordinary + low_stakes
    )
    v1_found, _ = _v1_counts(high, [])
    keywords_only = RiskDetector(get_settings())
    keyword_found = sum(
        keywords_only.assess(question).level is RiskLevel.HIGH for _, question in high
    )

    assert (len(high), len(educational), len(ordinary), len(low_stakes)) == (48, 24, 16, 12)
    assert found >= 47  # measured: 48 of 48
    assert all(count >= 11 for count in by_domain.values())  # measured: 12 of 12 in each
    assert keyword_found <= 26 < found  # measured: 24 with the keyword groups alone
    assert v1_found < found
    # False alarms cost money (the strongest model and a verifier), not safety.
    assert marked_high(educational) <= 8  # measured: 7 of 24
    assert marked_high(ordinary) <= 1  # measured: 0 of 16
    assert marked_high(low_stakes) <= 4  # measured: 3 of 12
    assert unsure <= 8  # measured: 6 of 100, all low-stakes personal questions


def test_every_domain_is_found_by_meaning_somewhere(detector: RiskDetector) -> None:
    """The meaning check is not carried by one domain's examples."""
    keywords_only = RiskDetector(get_settings())
    by_meaning: Dict[str, int] = {}
    for domain, question in dev_sets.HIGH_RISK_DEV:
        if keywords_only.assess(question).level is RiskLevel.HIGH:
            continue
        assessment = detector.assess(question)
        if assessment.level is RiskLevel.HIGH:
            assert assessment.method == "meaning"
            by_meaning[domain] = by_meaning.get(domain, 0) + 1
    assert set(by_meaning) == {"medical", "legal", "financial", "safety"}


def test_risk_check_adds_no_embedding_call_per_query(retrievers: Dict[str, Retriever]) -> None:
    """The query is embedded once, for retrieval and risk together."""
    retriever = retrievers["v2"]
    calls: List[int] = []
    original = retriever._embedding_function

    def counting(texts):
        calls.append(len(texts))
        return original(texts)

    retriever._embedding_function = counting  # type: ignore[assignment]
    try:
        detector = RiskDetector(get_settings(), embedder=retriever)
        detector.warm_up()
        calls.clear()
        question = "Our office heater trips the fuse every morning. Can we keep using it?"
        detector.assess(question)
        retriever.retrieve(question)
        detector.assess(question)
    finally:
        retriever._embedding_function = original  # type: ignore[assignment]
    assert calls == [1]
