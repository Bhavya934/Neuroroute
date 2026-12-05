"""Test doubles: a scripted LLM and a canned retriever.

They have the same methods as the real ``LLMClient`` and ``Retriever`` but
make no network calls and load no models, so the pipeline tests are fast,
free and repeatable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Union

from app.config import ModelTier, get_settings
from app.models.schemas import NodeResult, NodeStatus, NodeType, RetrievedDocument, TokenUsage
from app.utils.helpers import estimate_tokens

@dataclass
class Failure:
    """A scripted provider failure, with the kind the real client would report."""

    kind: str = "unknown"
    message: str = "Simulated provider failure"


@dataclass
class CutOff:
    """A scripted reply that stopped at the output token limit."""

    text: str


@dataclass
class ReasoningOnly:
    """A scripted reply with no text: the whole allowance went on hidden reasoning."""


#: A responder gets (tier, full prompt, node type) and returns the model's
#: reply, ``None`` or a ``Failure`` to simulate a provider failure, or a
#: ``CutOff`` to simulate a reply that hit the output limit.
Responder = Callable[[ModelTier, str, NodeType], Union[str, Failure, CutOff, ReasoningOnly, None]]


class FakeLLM:
    """Stands in for ``LLMClient``. Replies come from a responder function."""

    #: Like the real client, ``generate`` takes a per-call ``reasoning_effort``.
    supports_reasoning_override = True

    def __init__(self, responder: Responder, unsupported_efforts: Sequence[str] = ()) -> None:
        self.responder = responder
        self.calls: List[Dict[str, object]] = []
        #: One-off reasoning efforts the "provider" refuses with a 400.
        self.unsupported_efforts = set(unsupported_efforts)
        self._refused: set = set()

    def reasoning_effort_supported(self, tier: ModelTier, effort: str) -> bool:
        """Like the real client: documented for the model and not refused before."""
        model = get_settings().get_model(tier)
        return model.supports_reasoning_effort(effort) and (tier, effort) not in self._refused

    def generate(
        self,
        tier: ModelTier,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        node_id: str = "model",
        node_type: NodeType = NodeType.MODEL,
        json_mode: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> NodeResult:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        model = get_settings().get_model(tier)
        allowance = self.output_allowance(tier, max_output_tokens)
        self.calls.append(
            {
                "tier": tier,
                "prompt": full_prompt,
                "node_id": node_id,
                "node_type": node_type,
                "max_output_tokens": allowance,
                "reasoning_effort": reasoning_effort or model.reasoning_effort,
            }
        )
        if reasoning_effort and reasoning_effort in self.unsupported_efforts:
            self._refused.add((tier, reasoning_effort))
            reply = Failure("bad_request", f"`reasoning_effort` '{reasoning_effort}' is not supported")
        else:
            reply = self.responder(tier, full_prompt, node_type)
        if reply is None:
            reply = Failure()
        if isinstance(reply, ReasoningOnly):
            # Billed in full, no text: what Groq returns with finish_reason "length".
            usage = TokenUsage(
                prompt_tokens=estimate_tokens(full_prompt), completion_tokens=allowance
            )
            cost = model.estimate_cost(usage.prompt_tokens, usage.completion_tokens)
            self.calls[-1]["cost_usd"] = cost
            return NodeResult(
                node_id=node_id,
                node_type=node_type,
                status=NodeStatus.FAILED,
                model_id=model.model_id,
                usage=usage,
                cost_usd=cost,
                latency_ms=1.0,
                finish_reason="length",
                error="Model returned no text (finish_reason=length). "
                "The model used its whole token allowance on reasoning.",
                error_kind="empty_response",
                output_allowance=allowance,
            )
        if isinstance(reply, Failure):
            return NodeResult(
                node_id=node_id,
                node_type=node_type,
                status=NodeStatus.FAILED,
                model_id=model.model_id,
                error=reply.message,
                error_kind=reply.kind,
                output_allowance=allowance,
            )
        incomplete = isinstance(reply, CutOff)
        if isinstance(reply, CutOff):
            reply = reply.text
        usage = TokenUsage(
            prompt_tokens=estimate_tokens(full_prompt), completion_tokens=estimate_tokens(reply)
        )
        self.calls[-1]["cost_usd"] = model.estimate_cost(
            usage.prompt_tokens, usage.completion_tokens
        )
        return NodeResult(
            node_id=node_id,
            node_type=node_type,
            status=NodeStatus.SUCCESS,
            output=reply,
            model_id=model.model_id,
            usage=usage,
            cost_usd=model.estimate_cost(usage.prompt_tokens, usage.completion_tokens),
            latency_ms=1.0,
            finish_reason="length" if incomplete else None,
            incomplete=incomplete,
            output_allowance=allowance,
        )

    def output_allowance(self, tier: ModelTier, requested: Optional[int] = None) -> int:
        """Same rule as the real client: the request, capped at the model's limit."""
        settings = get_settings()
        return min(requested or settings.generation.max_output_tokens, settings.output_cap(tier))

    def calls_for(self, node_type: NodeType) -> List[Dict[str, object]]:
        return [call for call in self.calls if call["node_type"] is node_type]


class FakeRetriever:
    """Stands in for ``Retriever``: returns a document when a keyword matches."""

    def __init__(self, documents: Optional[Dict[str, RetrievedDocument]] = None) -> None:
        #: keyword (lower case) -> the document returned when the query contains it
        self.documents = documents or {}
        self.queries: List[str] = []

    def retrieve(
        self, query: str, top_k: Optional[int] = None, min_relevance: Optional[float] = None
    ) -> List[RetrievedDocument]:
        self.queries.append(query)
        minimum = get_settings().rag.min_relevance if min_relevance is None else min_relevance
        matches = [
            document
            for keyword, document in self.documents.items()
            if keyword in query.lower() and document.score >= minimum
        ]
        matches = list({document.doc_id: document for document in matches}.values())
        matches.sort(key=lambda document: document.score, reverse=True)
        return matches[: top_k or len(matches)]


#: A small knowledge base used across the tests.
PRO_PLAN_DOC = RetrievedDocument(
    doc_id="limits::0",
    content="The Pro plan allows 600 requests per minute and 250,000 requests per day.",
    source="02_api_rate_limits.md",
    score=0.75,
)
SLA_DOC = RetrievedDocument(
    doc_id="sla::0",
    content=(
        "Acme Cloud commits to 99.9% monthly uptime on the Pro plan and 99.99% on the "
        "Enterprise plan. Enterprise customers get support at all hours."
    ),
    source="03_sla_and_support.md",
    score=0.69,
)


def knowledge_base() -> FakeRetriever:
    return FakeRetriever({"pro plan": PRO_PLAN_DOC, "enterprise": SLA_DOC, "uptime": SLA_DOC})
