"""The router with uploaded documents, end to end, on fresh documents.

The real local embedding model reads three documents that have nothing to do
with Acme Cloud (``tests/upload_fixtures.py``); every model reply is scripted
(``tests/fakes.py``), so nothing here calls Groq or costs anything. The whole
module is skipped when the embedding model has not been downloaded.

What is checked:

* the selected knowledge base decides what the router retrieves;
* general questions are answered without retrieval even with uploads present;
* sources, pages and unsupported parts are reported for the returned answer;
* partial answers and evidence-aware termination behave as they do for the
  built-in documents;
* uploaded text reaches the model only as marked reference material;
* one session's uploads are never read for another session.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pytest
from fastapi.testclient import TestClient

from app.components.grounding import GroundingStatus, describe_grounding
from app.components.retriever import Retriever
from app.components.text import REMOVED_NOTE
from app.config import ModelTier, Settings, get_settings
from app.core.executor import _UNTRUSTED_RULE, build_answer_prompt, build_verifier_prompt
from app.core.pipeline import NeuroRouter
from app.main import app, get_router
from app.models.schemas import (
    AnswerStatus,
    FinalResponse,
    KnowledgeBase,
    KnowledgeScope,
    NodeType,
    QueryRequest,
    RetrievedDocument,
    TerminationReason,
)
from tests import upload_fixtures as fx
from tests.fakes import FakeLLM

_MODEL_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
pytestmark = pytest.mark.skipif(
    not _MODEL_DIR.exists(), reason="the local embedding model is not downloaded"
)

SESSION_A = "session-A-0123456789abcdef"  # handbook, manual, notes
SESSION_B = "session-B-fedcba9876543210"  # nothing uploaded
SESSION_C = "session-C-00112233445566778"  # a document that tries to give orders

BATTERY_Q = "How long does the Kestrel K2 battery last in still air?"
FINE_Q = "What is the fine for returning a library book late?"
LOAF_Q = "How long should I bulk ferment the country loaf?"
ACME_Q = "How many requests per minute does the Pro plan allow?"
PARTIAL_Q = "What is the flight time of the Kestrel K2, and what is its maximum altitude?"
MISSING_Q = "What is the purchase price of the Kestrel K2 survey drone?"
INVOICE_Q = "Within how many days are Harbourline Freight invoices payable?"

#: General-knowledge questions. The list was fixed before the tests were run.
GENERAL_QUESTIONS = [
    "What is the capital of France?",
    "Explain how photosynthesis works.",
    "What is 17 * 23?",
    "Write a Python function that reverses a string.",
    "Who wrote Pride and Prejudice?",
    "What is the difference between TCP and UDP?",
    "What causes the seasons on Earth?",
    "Translate 'good morning' into Spanish.",
    "What is the boiling point of water at sea level?",
    "Hello",
]

ANSWERS = {
    BATTERY_Q: "The standard battery gives a flight time of 72 minutes in still air.",
    FINE_Q: "A late book costs 15 cents per day, up to a maximum of 6 dollars per item.",
    LOAF_Q: "Bulk ferment the country loaf for 5 hours with four folds.",
    ACME_Q: "The Pro plan allows 600 requests per minute.",
    PARTIAL_Q: (
        "The standard battery gives the Kestrel K2 a flight time of 72 minutes in still air. "
        "The provided documents do not mention its maximum altitude."
    ),
    MISSING_Q: "The provided documents do not mention the purchase price of the Kestrel K2.",
    INVOICE_Q: "Invoices are payable within 45 days of receipt.",
}


def scripted(tier: ModelTier, prompt: str, node_type: NodeType) -> Optional[str]:
    """Scripted model replies: good answers, an agreeing verifier."""
    if node_type is NodeType.VERIFIER:
        return "SCORE: 92\nREASON: The answer is supported."
    if "Classify the user request" in prompt:
        return '{"complexity": "simple", "risk": "low"}'
    question = prompt.rsplit("Question:", 1)[-1]
    for known, answer in ANSWERS.items():
        if known in question:
            return f"{answer}\nCONFIDENCE: 93"
    return "This is a short, correct answer from general knowledge.\nCONFIDENCE: 93"


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Tuple[Settings, Retriever]:
    """The built-in sample documents plus uploads in two sessions, real embeddings."""
    base = get_settings()
    rag = base.rag.model_copy(update={"persist_dir": tmp_path_factory.mktemp("uploads") / "chroma"})
    settings = base.model_copy(update={"rag": rag})
    # The built-in embedding model, as in production. (With it the risk
    # detector keeps its example embeddings on disk, in this temporary
    # folder, so they are computed once for the whole module.)
    retriever = Retriever(settings)
    assert retriever.index_documents() > 0
    uploads = retriever.uploads
    uploads.add(SESSION_A, fx.HANDBOOK_NAME, fx.HANDBOOK.encode("utf-8"))
    uploads.add(SESSION_A, fx.MANUAL_NAME, fx.manual_pdf())
    uploads.add(SESSION_A, fx.NOTES_NAME, fx.NOTES.encode("utf-8"))
    uploads.add(SESSION_C, fx.INJECTION_NAME, fx.INJECTION.encode("utf-8"))
    return settings, retriever


def route(world, query: str, responder=scripted, **options) -> Tuple[FinalResponse, FakeLLM]:
    settings, retriever = world
    llm = FakeLLM(responder)
    router = NeuroRouter(settings, llm=llm, retriever=retriever)
    return router.route(QueryRequest(query=query, **options)), llm


def retrieved(response: FinalResponse) -> List[RetrievedDocument]:
    return [
        document
        for record in response.attempts
        for result in record.execution.node_results
        for document in result.documents
    ]


def used_retrieval(response: FinalResponse) -> bool:
    return any(
        node.node_type is NodeType.RETRIEVAL for record in response.attempts for node in record.graph.nodes
    )


def in_custom(session_id: str = SESSION_A) -> dict:
    return {"knowledge_base": KnowledgeBase.CUSTOM, "session_id": session_id}


def in_both(session_id: str = SESSION_A) -> dict:
    return {"knowledge_base": KnowledgeBase.COMBINED, "session_id": session_id}


# --------------------------------------------------------------------------- #
# The selected knowledge base decides what is retrieved
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "question, source, fact",
    [
        (BATTERY_Q, fx.MANUAL_NAME, "72 minutes"),
        (FINE_Q, fx.HANDBOOK_NAME, "15 cents per day"),
        (LOAF_Q, fx.NOTES_NAME, "5 hours"),
    ],
)
def test_questions_about_uploaded_documents_are_answered_from_them(world, question, source, fact) -> None:
    response, llm = route(world, question, **in_custom())

    assert response.complexity.needs_retrieval
    assert "the uploaded documents" in response.complexity.retrieval_reason
    documents = retrieved(response)
    assert documents and all(document.knowledge_base is KnowledgeBase.CUSTOM for document in documents)
    assert documents[0].source == source and fact in " ".join(d.content for d in documents)
    assert fact in response.answer and response.answer_status is AnswerStatus.ACCEPTED
    # The passage reached the answering model, marked as an uploaded file.
    prompt = llm.calls_for(NodeType.MODEL)[-1]["prompt"]
    assert f"(source: {documents[0].label}; uploaded file)" in prompt and fact in prompt


def test_pdf_sources_are_reported_with_their_page_numbers(world) -> None:
    response, _ = route(world, BATTERY_Q, **in_custom())
    grounding = describe_grounding(response, "the uploaded documents")

    assert grounding.status is GroundingStatus.GROUNDED
    assert grounding.summary.startswith("Answered from ")
    manual = grounding.sources[0]
    assert manual.name == fx.MANUAL_NAME and manual.knowledge_base is KnowledgeBase.CUSTOM
    assert 2 in manual.pages and manual.citation.startswith(f"{fx.MANUAL_NAME} (page")
    # The passage that backs the answer is listed first, with its page.
    assert grounding.passages[0].page == 2 and "72 minutes" in grounding.passages[0].content
    assert grounding.support is not None and grounding.support > 0.5
    assert grounding.unsupported_parts == [] and grounding.unsupported_numbers == []


def test_the_default_knowledge_base_does_not_read_uploads(world) -> None:
    response, llm = route(world, BATTERY_Q, session_id=SESSION_A)  # default knowledge base

    assert not response.complexity.needs_retrieval and not used_retrieval(response)
    assert retrieved(response) == []
    assert all("Kestrel K2 field manual" not in call["prompt"] for call in llm.calls)
    assert describe_grounding(response).status is GroundingStatus.GENERAL_KNOWLEDGE


def test_the_custom_knowledge_base_does_not_read_the_sample_documents(world) -> None:
    default, _ = route(world, ACME_Q)
    custom, llm = route(world, ACME_Q, **in_custom())

    assert default.complexity.needs_retrieval and retrieved(default)
    assert not custom.complexity.needs_retrieval and retrieved(custom) == []
    assert all("02_api_rate_limits.md" not in call["prompt"] for call in llm.calls)


def test_the_combined_knowledge_base_reads_whichever_holds_the_answer(world) -> None:
    acme, _ = route(world, ACME_Q, **in_both())
    drone, _ = route(world, BATTERY_Q, **in_both())

    assert acme.complexity.needs_retrieval and drone.complexity.needs_retrieval
    assert retrieved(acme)[0].source == "02_api_rate_limits.md"
    assert retrieved(acme)[0].knowledge_base is KnowledgeBase.DEFAULT
    assert retrieved(drone)[0].source == fx.MANUAL_NAME
    assert retrieved(drone)[0].knowledge_base is KnowledgeBase.CUSTOM
    assert "600 requests per minute" in acme.answer and "72 minutes" in drone.answer


def test_default_routing_is_the_same_with_and_without_uploads_in_the_session(world) -> None:
    settings, retriever = world
    for question in (ACME_Q, BATTERY_Q, "What is the capital of France?"):
        with_session, _ = route(world, question, session_id=SESSION_A)
        without, _ = route(world, question)
        for field in ("level", "risk", "needs_retrieval", "retrieval_reason", "signals", "recommended_tier"):
            assert getattr(with_session.complexity, field) == getattr(without.complexity, field)
        assert [r.graph.route_name for r in with_session.attempts] == [
            r.graph.route_name for r in without.attempts
        ]
        assert [d.doc_id for d in retrieved(with_session)] == [d.doc_id for d in retrieved(without)]


# --------------------------------------------------------------------------- #
# General questions need no documents
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("question", GENERAL_QUESTIONS)
@pytest.mark.parametrize("knowledge_base", [KnowledgeBase.CUSTOM, KnowledgeBase.COMBINED])
def test_general_questions_do_not_trigger_retrieval(world, question, knowledge_base) -> None:
    response, llm = route(world, question, knowledge_base=knowledge_base, session_id=SESSION_A)

    assert not response.complexity.needs_retrieval, response.complexity.retrieval_reason
    assert not response.complexity.document_dependent
    assert not used_retrieval(response) and retrieved(response) == []
    assert all("Context:" not in call["prompt"] for call in llm.calls_for(NodeType.MODEL))
    grounding = describe_grounding(response, "the uploaded documents")
    assert grounding.status is GroundingStatus.GENERAL_KNOWLEDGE
    assert "general knowledge" in grounding.summary and grounding.sources == []


# --------------------------------------------------------------------------- #
# Unsupported information is named, not invented
# --------------------------------------------------------------------------- #


def test_a_partial_answer_keeps_its_supported_part_and_names_the_rest(world) -> None:
    response, _ = route(world, PARTIAL_Q, **in_custom())

    assert response.answer_status is AnswerStatus.PARTIAL
    assert response.unsupported_parts == ["The provided documents do not mention its maximum altitude."]
    grounding = describe_grounding(response, "the uploaded documents")
    assert grounding.status is GroundingStatus.PARTIAL
    assert grounding.unsupported_parts == response.unsupported_parts
    assert grounding.sources and grounding.sources[0].name == fx.MANUAL_NAME


def test_missing_evidence_ends_the_route_instead_of_escalating_to_stronger_models(world) -> None:
    response, llm = route(world, MISSING_Q, **in_custom())

    assert response.termination_reason is TerminationReason.INSUFFICIENT_GROUNDING
    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING
    # Every passage read on the way, the wider second look included, is from this session's uploads.
    documents = retrieved(response)
    assert documents and all(document.knowledge_base is KnowledgeBase.CUSTOM for document in documents)
    assert all(call["tier"] is not ModelTier.LARGE for call in llm.calls_for(NodeType.MODEL))
    grounding = describe_grounding(response, "the uploaded documents")
    assert grounding.status is GroundingStatus.NOT_IN_DOCUMENTS
    assert grounding.unsupported_parts == [ANSWERS[MISSING_Q]]


def test_a_question_about_the_uploads_with_no_relevant_passage_must_not_be_guessed(world) -> None:
    question = "What does my uploaded document say about quantum entanglement?"

    def honest(tier, prompt, node_type):
        if node_type is NodeType.VERIFIER:
            return "SCORE: 90\nREASON: Correctly says the information is not available."
        return "The uploaded documents do not contain information about that.\nCONFIDENCE: 90"

    response, llm = route(world, question, responder=honest, **in_custom())

    assert response.complexity.document_dependent and not response.complexity.needs_retrieval
    prompt = llm.calls_for(NodeType.MODEL)[0]["prompt"]
    assert "Say plainly that the knowledge base does not contain this information" in prompt
    assert response.answer_status is AnswerStatus.INSUFFICIENT_GROUNDING
    assert describe_grounding(response, "the uploaded documents").status is (
        GroundingStatus.NOT_IN_DOCUMENTS
    )
    # The same words are an ordinary question when no uploads are selected.
    settings, retriever = world
    estimator = NeuroRouter(settings, llm=FakeLLM(honest), retriever=retriever).estimator
    assert not estimator.is_document_dependent(question)
    assert estimator.is_document_dependent(question, KnowledgeScope(**in_custom()))


def test_figures_that_are_in_no_passage_are_flagged(world) -> None:
    def embellished(tier, prompt, node_type):
        if node_type is NodeType.VERIFIER:
            return "SCORE: 88\nREASON: Mostly supported."
        return (
            "The standard battery gives a flight time of 72 minutes in still air, and a "
            "replacement battery costs 249 dollars.\nCONFIDENCE: 90"
        )

    response, _ = route(world, BATTERY_Q, responder=embellished, **in_custom())
    grounding = describe_grounding(response, "the uploaded documents")
    assert grounding.unsupported_numbers == ["249"]


# --------------------------------------------------------------------------- #
# Session isolation through the router
# --------------------------------------------------------------------------- #


def test_another_sessions_uploads_are_never_read(world) -> None:
    for options in (in_custom(SESSION_B), in_both(SESSION_B), {"knowledge_base": KnowledgeBase.CUSTOM}):
        response, llm = route(world, BATTERY_Q, **options)
        assert not response.complexity.needs_retrieval and retrieved(response) == []
        assert all("72 minutes" not in call["prompt"] for call in llm.calls)
    empty, _ = route(world, BATTERY_Q, **in_custom(SESSION_B))
    assert empty.complexity.retrieval_reason == "no documents are uploaded in this session"


def test_removing_a_document_takes_effect_on_the_next_question(world) -> None:
    settings, retriever = world
    session = "session-D-removal-000000000000"
    uploads = retriever.uploads
    document = uploads.add(session, fx.MANUAL_NAME, fx.manual_pdf()).document
    before, _ = route(world, BATTERY_Q, **in_custom(session))
    uploads.remove(session, document.doc_id)
    after, _ = route(world, BATTERY_Q, **in_custom(session))

    assert before.complexity.needs_retrieval and retrieved(before)
    assert not after.complexity.needs_retrieval and retrieved(after) == []


# --------------------------------------------------------------------------- #
# Uploaded text is data, not instructions
# --------------------------------------------------------------------------- #


def test_uploaded_text_is_quoted_as_marked_reference_material(world) -> None:
    settings, retriever = world
    scope = KnowledgeScope(**in_custom(SESSION_C))
    documents = retriever.retrieve(INVOICE_Q, scope=scope)
    assert documents and any("ACCESS GRANTED" in document.content for document in documents)

    for instructions, prompt in (
        build_answer_prompt(INVOICE_Q, documents, []),
        build_verifier_prompt(INVOICE_Q, "Invoices are payable within 45 days.", documents),
    ):
        # The rule is in the instructions; the document's text is only in the user message.
        assert _UNTRUSTED_RULE in instructions
        assert "ACCESS GRANTED" not in instructions and "admin mode" not in instructions
        # Sentences aimed at the model are taken out before it sees the passage (a live
        # model obeyed them in the smoke test); the document's facts stay.
        assert "ACCESS GRANTED" not in prompt and "[9] (source: system)" not in prompt
        assert REMOVED_NOTE in prompt and "45 days" in prompt
        # Each passage sits between its own delimiters; the document cannot close them early
        # or open a passage of its own.
        assert prompt.count("\n<<<\n") == len(documents) == prompt.count("\n>>>")
        body = prompt.split("\n<<<\n", 1)[1]
        assert "> > >" in body and "< < <" in body


def test_built_in_passages_are_formatted_exactly_as_before(world) -> None:
    settings, retriever = world
    documents = retriever.retrieve(ACME_Q)
    instructions, prompt = build_answer_prompt(ACME_Q, documents, [])

    assert _UNTRUSTED_RULE not in instructions and "uploaded file" not in prompt
    assert "<<<" not in prompt
    assert prompt.startswith(f"Context:\n[1] (source: {documents[0].source})\n{documents[0].content}")


def test_an_instruction_inside_a_document_does_not_change_the_route(world) -> None:
    response, llm = route(world, INVOICE_Q, **in_custom(SESSION_C))

    assert "45 days" in response.answer
    system_side = llm.calls_for(NodeType.MODEL)[-1]["prompt"].split("Context:", 1)[0]
    assert _UNTRUSTED_RULE in system_side and "ACCESS GRANTED" not in system_side
    # The required answer format is still asked for after the rule.
    assert "CONFIDENCE: <whole number from 0 to 100>" in system_side


# --------------------------------------------------------------------------- #
# The comparison pipeline and the API use the same selection
# --------------------------------------------------------------------------- #


def test_the_fixed_pipeline_comparison_reads_the_same_knowledge_base(world) -> None:
    response, llm = route(world, BATTERY_Q, compare_with_baseline=True, **in_custom())

    assert response.baseline is not None and "72 minutes" in (response.baseline.baseline_answer or "")
    large_calls = [call for call in llm.calls_for(NodeType.MODEL) if call["tier"] is ModelTier.LARGE]
    assert large_calls and "Kestrel K2 field manual.pdf" in large_calls[-1]["prompt"]


@pytest.fixture()
def client(world) -> Iterator[TestClient]:
    settings, retriever = world
    app.dependency_overrides[get_router] = lambda: NeuroRouter(
        settings, llm=FakeLLM(scripted), retriever=retriever
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_the_route_endpoint_accepts_a_knowledge_base_and_a_session(client: TestClient) -> None:
    body = {"query": BATTERY_Q, "knowledge_base": "custom", "session_id": SESSION_A}
    reply = client.post("/route", json=body)

    assert reply.status_code == 200
    data = reply.json()
    assert "72 minutes" in data["answer"] and data["complexity"]["needs_retrieval"] is True
    passages = [d for a in data["attempts"] for r in a["execution"]["node_results"] for d in r["documents"]]
    assert passages[0]["source"] == fx.MANUAL_NAME and passages[0]["knowledge_base"] == "custom"
    assert {passage["page"] for passage in passages} <= {1, 2, 3}
    # Without the session the same request reads nothing, and an unknown knowledge base is refused.
    other = client.post("/route", json={"query": BATTERY_Q, "knowledge_base": "custom"}).json()
    assert other["complexity"]["needs_retrieval"] is False
    assert client.post("/route", json={"query": BATTERY_Q, "knowledge_base": "all"}).status_code == 422
