"""Tests for the LLM wrapper. A fake Groq client is used, so no API call is made."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import groq
import httpx
import pytest

from app.components.models import LLMClient, strip_reasoning
from app.config import ModelTier, get_settings
from app.models.schemas import NodeStatus, NodeType

_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def make_response(
    text: Optional[str],
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    """Build an object shaped like a Groq chat completion."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeGroq:
    """Stands in for ``groq.Groq``: records calls and replays scripted results."""

    def __init__(self, *results: Any) -> None:
        self._results: List[Any] = list(results)
        self.calls: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_success_returns_text_usage_and_cost() -> None:
    fake = FakeGroq(make_response("Paris", prompt_tokens=1000, completion_tokens=500))
    result = LLMClient(client=fake).generate(ModelTier.SMALL, "Capital of France?", node_id="n1")

    model = get_settings().get_model(ModelTier.SMALL)
    assert result.status is NodeStatus.SUCCESS
    assert result.output == "Paris"
    assert result.node_id == "n1"
    assert result.model_id == model.model_id
    assert result.usage.total_tokens == 1500
    assert result.cost_usd == pytest.approx(model.estimate_cost(1000, 500))
    assert result.latency_ms >= 0


def test_request_uses_tier_model_and_folds_system_prompt_into_user_message() -> None:
    fake = FakeGroq(make_response("ok"))
    LLMClient(client=fake).generate(
        ModelTier.MEDIUM, "What is 2+2?", system_prompt="Answer briefly.", max_output_tokens=64
    )

    call = fake.calls[0]
    assert call["model"] == get_settings().get_model(ModelTier.MEDIUM).model_id
    assert call["max_completion_tokens"] == 64
    assert call["reasoning_effort"] == "medium"
    assert call["messages"] == [{"role": "user", "content": "Answer briefly.\n\nWhat is 2+2?"}]


def test_verifier_calls_keep_their_node_type_and_json_mode() -> None:
    fake = FakeGroq(make_response('{"ok": true}'))
    result = LLMClient(client=fake).generate(
        ModelTier.MEDIUM, "Return JSON.", node_type=NodeType.VERIFIER, json_mode=True
    )
    assert result.node_type is NodeType.VERIFIER
    assert fake.calls[0]["response_format"] == {"type": "json_object"}


def test_provider_error_becomes_a_failed_result() -> None:
    fake = FakeGroq(groq.APIConnectionError(request=_REQUEST))
    result = LLMClient(client=fake).generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.FAILED
    assert result.output is None
    assert "Could not reach Groq" in (result.error or "")
    assert result.cost_usd == 0


def test_rejected_reasoning_settings_are_retried_without_them() -> None:
    bad_request = groq.BadRequestError(
        "reasoning_effort is not supported",
        response=httpx.Response(400, request=_REQUEST),
        body=None,
    )
    fake = FakeGroq(bad_request, make_response("ok"))
    result = LLMClient(client=fake).generate(ModelTier.LARGE, "hello")

    assert result.status is NodeStatus.SUCCESS
    assert len(fake.calls) == 2
    assert "reasoning_effort" in fake.calls[0]
    assert "reasoning_effort" not in fake.calls[1]
    assert "include_reasoning" not in fake.calls[1]


def test_empty_answer_fails_but_still_records_cost() -> None:
    fake = FakeGroq(make_response(None, finish_reason="length"))
    result = LLMClient(client=fake).generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.FAILED
    assert "finish_reason=length" in (result.error or "")
    assert result.cost_usd > 0  # the tokens were still billed


def test_missing_api_key_fails_cleanly() -> None:
    settings = get_settings().model_copy(update={"groq_api_key": None})
    result = LLMClient(settings=settings).generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.FAILED
    assert "GROQ_API_KEY is not set" in (result.error or "")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Paris", "Paris"),
        ("<think>France... capital...</think>Paris", "Paris"),
        ("<think>a</think> Paris <think>b</think>", "Paris"),
        ("<think>still thinking when tokens ran out", ""),
    ],
)
def test_strip_reasoning(raw: str, expected: str) -> None:
    assert strip_reasoning(raw) == expected
