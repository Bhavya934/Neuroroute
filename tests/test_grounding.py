"""Tests for ``describe_grounding``: what the returned answer rests on.

The LLM and the retriever are test doubles, so nothing is downloaded or called.
"""

from __future__ import annotations

from typing import Optional

from app.components.grounding import GroundingStatus, describe_grounding
from app.config import ModelTier
from app.core.pipeline import NeuroRouter
from app.models.schemas import (
    FinalResponse,
    KnowledgeBase,
    NodeType,
    QueryRequest,
    RetrievedDocument,
)
from tests.fakes import PRO_PLAN_DOC, FakeLLM, FakeRetriever, knowledge_base

UPLOAD_P2 = RetrievedDocument(
    doc_id="upload:abc::1",
    content="The standard battery gives a flight time of 72 minutes in still air.",
    source="manual.pdf",
    score=0.71,
    page=2,
    knowledge_base=KnowledgeBase.CUSTOM,
)
UPLOAD_P5 = RetrievedDocument(
    doc_id="upload:abc::4",
    content="Do not launch in winds above 38 kilometres per hour.",
    source="manual.pdf",
    score=0.52,
    page=5,
    knowledge_base=KnowledgeBase.CUSTOM,
)


class ScopedFake(FakeRetriever):
    """A fake retriever that tolerates the scope argument."""

    def retrieve(self, query, top_k=None, min_relevance=None, **extra):  # type: ignore[override]
        return super().retrieve(query, top_k=top_k, min_relevance=min_relevance)


def answer(text: str):
    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 92\nREASON: Supported."
        return f"{text}\nCONFIDENCE: 93"

    return responder


def route(query: str, text: str, retriever=None, **options) -> FinalResponse:
    router = NeuroRouter(llm=FakeLLM(answer(text)), retriever=retriever or knowledge_base())
    return router.route(QueryRequest(query=query, **options))


def test_an_answer_from_the_sample_documents_names_its_document() -> None:
    response = route(
        "How many requests per minute does the Pro plan allow?",
        "The Pro plan allows 600 requests per minute.",
    )
    grounding = describe_grounding(response)

    assert grounding.status is GroundingStatus.GROUNDED
    assert grounding.summary == "Answered from 1 passage from 1 document."
    source = grounding.sources[0]
    assert source.name == PRO_PLAN_DOC.source and source.pages == []
    assert source.citation == PRO_PLAN_DOC.source  # no page numbers for this file
    assert source.knowledge_base is KnowledgeBase.DEFAULT
    assert grounding.passages == [PRO_PLAN_DOC] and grounding.unsupported_numbers == []


def test_pages_are_listed_per_document_and_the_backing_passage_comes_first() -> None:
    retriever = ScopedFake({"battery": UPLOAD_P5, "kestrel": UPLOAD_P2})
    response = route(
        "How long does the Kestrel battery last?",
        "The standard battery gives a flight time of 72 minutes in still air.",
        retriever=retriever,
        knowledge_base=KnowledgeBase.CUSTOM,
        session_id="session-A-0123456789abcdef",
    )
    grounding = describe_grounding(response, "the uploaded documents")

    assert grounding.status is GroundingStatus.GROUNDED
    assert len(grounding.sources) == 1
    assert grounding.sources[0].citation == "manual.pdf (pages 2, 5)"
    assert grounding.sources[0].best_relevance == 0.71
    assert [passage.page for passage in grounding.passages] == [2, 5]


def test_an_answer_written_without_documents_is_called_general_knowledge() -> None:
    response = route("What is the capital of France?", "The capital of France is Paris.")
    grounding = describe_grounding(response, "the uploaded documents")

    assert grounding.status is GroundingStatus.GENERAL_KNOWLEDGE
    assert grounding.sources == [] and grounding.support is None
    assert grounding.summary == (
        "No document was used. This answer comes from the model's general knowledge, "
        "not from the uploaded documents."
    )


def test_a_document_question_with_no_relevant_passage_is_not_supported() -> None:
    response = route(
        "What is Acme Cloud's policy on quantum computing?",
        "The knowledge base does not contain this information.",
    )
    grounding = describe_grounding(response)

    assert grounding.status is GroundingStatus.NOT_IN_DOCUMENTS
    assert grounding.summary.startswith("Not supported: the question depends on the knowledge base")


def test_a_failed_request_has_no_grounding() -> None:
    router = NeuroRouter(llm=FakeLLM(lambda *_: None), retriever=knowledge_base())
    response = router.route(QueryRequest(query="What is the capital of France?"))
    assert describe_grounding(response).status is GroundingStatus.NO_ANSWER
