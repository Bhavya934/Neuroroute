"""What an answer rests on: its source documents, pages and passages.

``describe_grounding`` reads a finished ``FinalResponse`` and says, without
calling a model:

* which passages the returned answer was written from, grouped by document,
  with page numbers where the document has pages;
* whether the answer is supported by them, only partly, not at all, or was
  written from the model's general knowledge with no document involved;
* what the answer itself says it could not find, and which figures in the
  answer do not appear in any passage it was given.

It adds no judgement of its own to the router's: the status comes from the
confidence check and the route that ran.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional

from app.components.text import keyword_terms
from app.models.schemas import (
    AnswerStatus,
    AttemptRecord,
    FinalResponse,
    KnowledgeBase,
    NeuroRouteModel,
    NodeStatus,
    NodeType,
    RetrievedDocument,
)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


class GroundingStatus(str, Enum):
    """How the returned answer relates to the selected documents."""

    GROUNDED = "grounded"  # written from passages, nothing reported missing
    PARTIAL = "partial"  # passages cover part; the answer says the rest is missing
    NOT_IN_DOCUMENTS = "not_in_documents"  # the documents do not hold what was asked
    GENERAL_KNOWLEDGE = "general_knowledge"  # no passage was used at all
    #: The documents could not be searched (an error, not an empty result).
    RETRIEVAL_FAILED = "retrieval_failed"
    NO_ANSWER = "no_answer"


class SourceDocument(NeuroRouteModel):
    """One document the answer drew on."""

    name: str
    knowledge_base: KnowledgeBase = KnowledgeBase.DEFAULT
    #: Pages the passages came from, in order. Empty for files without pages.
    pages: List[int] = []
    #: Its passages, the one closest to the answer first.
    passages: List[RetrievedDocument] = []
    best_relevance: float = 0.0

    @property
    def citation(self) -> str:
        """``handbook.pdf (pages 3, 7)`` or just the name."""
        if not self.pages:
            return self.name
        word = "page" if len(self.pages) == 1 else "pages"
        return f"{self.name} ({word} {', '.join(str(page) for page in self.pages)})"


class Grounding(NeuroRouteModel):
    """Sources and support of one answer."""

    status: GroundingStatus
    #: One sentence for the user.
    summary: str
    sources: List[SourceDocument] = []
    #: Every passage the answering model was given, best support first.
    passages: List[RetrievedDocument] = []
    #: The router's 0-1 score of how well the passages back the answer
    #: (``None`` when no passage was used).
    support: Optional[float] = None
    #: The answer's own sentences about what it could not find.
    unsupported_parts: List[str] = []
    #: Figures in the answer that appear in no passage it was given. They may
    #: be calculated or general knowledge; they are not from the documents.
    unsupported_numbers: List[str] = []


def describe_grounding(response: FinalResponse, scope_name: str = "the knowledge base") -> Grounding:
    """Describe what the returned answer is based on.

    Args:
        response: A finished response.
        scope_name: The selected knowledge base in words, for the summary
            (``KnowledgeScope.description``).
    """
    record = _answer_attempt(response)
    if record is None or not response.answer:
        return Grounding(status=GroundingStatus.NO_ANSWER, summary="No answer was produced.")

    passages = [
        document
        for result in record.execution.node_results
        if result.node_type is NodeType.RETRIEVAL and result.status is NodeStatus.SUCCESS
        for document in result.documents
    ]
    passages = _by_support(response.answer, passages)
    sources = _group(passages)
    confidence = record.confidence
    unsupported = list(response.unsupported_parts)

    retrieval_errors = [
        result.error
        for attempt in response.attempts
        for result in attempt.execution.node_results
        if result.node_type is NodeType.RETRIEVAL and result.status is NodeStatus.FAILED
    ]
    if response.complexity is not None and response.complexity.retrieval_error:
        retrieval_errors.append(response.complexity.retrieval_error)

    if not passages and retrieval_errors:
        return Grounding(
            status=GroundingStatus.RETRIEVAL_FAILED,
            summary=(
                f"{scope_name[0].upper()}{scope_name[1:]} could not be searched because of a "
                "retrieval error, so this answer does not use them. Try again; if it keeps "
                "happening, the document index needs attention."
            ),
            unsupported_parts=unsupported,
        )
    if not passages:
        if confidence.insufficient_grounding or response.answer_status is (
            AnswerStatus.INSUFFICIENT_GROUNDING
        ):
            status = GroundingStatus.NOT_IN_DOCUMENTS
            summary = (
                f"Not supported: the question depends on {scope_name}, and no passage in "
                "them is relevant to it."
            )
        else:
            status = GroundingStatus.GENERAL_KNOWLEDGE
            summary = (
                f"No document was used. This answer comes from the model's general "
                f"knowledge, not from {scope_name}."
            )
        return Grounding(status=status, summary=summary, unsupported_parts=unsupported)

    counted = f"{_count(len(passages), 'passage')} from {_count(len(sources), 'document')}"
    if confidence.partial or response.answer_status is AnswerStatus.PARTIAL:
        status = GroundingStatus.PARTIAL
        summary = (
            f"Partly supported: {counted} cover part of the question, and the answer says "
            "the rest is not in them."
        )
    elif confidence.evidence_missing or response.answer_status is (
        AnswerStatus.INSUFFICIENT_GROUNDING
    ):
        status = GroundingStatus.NOT_IN_DOCUMENTS
        summary = (
            f"Not supported: {counted} were read, and the answer says they do not hold "
            "what was asked."
        )
    else:
        status = GroundingStatus.GROUNDED
        summary = f"Answered from {counted}."
    return Grounding(
        status=status,
        summary=summary,
        sources=sources,
        passages=passages,
        support=confidence.signals.retrieval_grounding,
        unsupported_parts=unsupported,
        unsupported_numbers=_numbers_not_in(response.answer, passages),
    )


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _answer_attempt(response: FinalResponse) -> Optional[AttemptRecord]:
    """The attempt whose answer was returned."""
    successful = [record for record in response.attempts if record.execution.success]
    for record in reversed(successful):
        if record.confidence == response.confidence:
            return record
    return successful[-1] if successful else None


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _numbers(text: str) -> List[str]:
    return [number.replace(",", "") for number in _NUMBER.findall(text.lower())]


def _overlap(answer_terms: set, answer_numbers: set, passage: RetrievedDocument) -> float:
    """How much of the answer one passage repeats: numbers count double."""
    terms = set(keyword_terms(passage.content))
    numbers = set(_numbers(passage.content))
    return 2.0 * len(answer_numbers & numbers) + len(answer_terms & terms)


def _by_support(answer: str, passages: List[RetrievedDocument]) -> List[RetrievedDocument]:
    """Order passages by how much of the answer they repeat, then by relevance."""
    unique: Dict[str, RetrievedDocument] = {}
    for passage in passages:
        unique.setdefault(passage.doc_id, passage)
    terms, numbers = set(keyword_terms(answer)), set(_numbers(answer))
    return sorted(
        unique.values(),
        key=lambda passage: (-_overlap(terms, numbers, passage), -passage.score),
    )


def _group(passages: List[RetrievedDocument]) -> List[SourceDocument]:
    """Group passages by document, keeping the order of first appearance."""
    grouped: Dict[tuple, SourceDocument] = {}
    for passage in passages:
        key = (passage.knowledge_base, passage.source)
        source = grouped.get(key)
        if source is None:
            source = grouped[key] = SourceDocument(
                name=passage.source, knowledge_base=passage.knowledge_base
            )
        source.passages.append(passage)
        source.best_relevance = max(source.best_relevance, passage.score)
        if passage.page and passage.page not in source.pages:
            source.pages.append(passage.page)
    for source in grouped.values():
        source.pages.sort()
    return list(grouped.values())


def _numbers_not_in(answer: str, passages: List[RetrievedDocument]) -> List[str]:
    """Figures the answer states that no passage contains."""
    known = {number for passage in passages for number in _numbers(passage.content)}
    missing = [number for number in _numbers(answer) if number not in known]
    # List markers and tiny counts ("1.", "2 plans") say little; keep real figures.
    return list(dict.fromkeys(number for number in missing if len(number) > 1))
