"""Tests for live-API readiness: request parameters, failures, secrets and ping.

Every Groq response and error here is a mock. Nothing calls the real API.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import groq
import httpx
import pytest
from pydantic import SecretStr
from rich.console import Console

import app.components.models as models_module
import run
from app.components.models import LLMClient
from app.config import ModelTier, Settings, get_settings
from app.models.schemas import NodeStatus
from tests.test_models import _REQUEST, FakeGroq, make_response

FAKE_KEY = "gsk_FAKEkeyForTestsOnly1234567890"


def settings_with_key() -> Settings:
    return get_settings().model_copy(update={"groq_api_key": SecretStr(FAKE_KEY)})


def status_error(error_class: type, status: int, message: str) -> groq.APIStatusError:
    """Build the exception the Groq SDK raises for an HTTP error status."""
    return error_class(
        f"Error code: {status}",
        response=httpx.Response(status, request=_REQUEST),
        body={"error": {"message": message, "type": "invalid_request_error"}},
    )


# --------------------------------------------------------------------------- #
# Request parameters differ per model
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("tier", [ModelTier.SMALL, ModelTier.MEDIUM])
def test_gpt_oss_models_hide_reasoning_with_include_reasoning(tier: ModelTier) -> None:
    fake = FakeGroq(make_response("ok"))
    LLMClient(client=fake).generate(tier, "hello")

    call = fake.calls[0]
    assert call["include_reasoning"] is False
    assert "reasoning_format" not in call  # GPT-OSS rejects this parameter
    assert call["reasoning_effort"] in ("low", "medium", "high")


def test_qwen_hides_reasoning_with_reasoning_format() -> None:
    fake = FakeGroq(make_response("ok"))
    LLMClient(client=fake).generate(ModelTier.LARGE, "hello")

    call = fake.calls[0]
    assert call["model"] == "qwen/qwen3.8-27b"
    assert call["reasoning_format"] == "hidden"
    assert "include_reasoning" not in call  # cannot be combined with reasoning_format
    assert call["reasoning_effort"] == "medium"


def test_every_request_uses_supported_basic_parameters() -> None:
    for tier in ModelTier:
        fake = FakeGroq(make_response("ok"))
        LLMClient(client=fake).generate(tier, "hello", max_output_tokens=10**9)
        call = fake.calls[0]
        model = get_settings().get_model(tier)
        assert "max_tokens" not in call  # deprecated name
        # Capped at the model's limit, or at the lower cap configured for the account.
        assert call["max_completion_tokens"] == model.output_cap <= model.max_output_tokens
        assert 0 <= call["temperature"] <= 2


def test_client_is_built_with_the_configured_timeout_and_retry_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: Dict[str, Any] = {}

    def fake_groq(**kwargs: Any) -> FakeGroq:
        captured.update(kwargs)
        return FakeGroq(make_response("ok"))

    monkeypatch.setattr(models_module.groq, "Groq", fake_groq)
    settings = settings_with_key()
    result = LLMClient(settings).generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.SUCCESS
    assert captured["api_key"] == FAKE_KEY
    assert captured["timeout"] == settings.generation.request_timeout_s
    assert captured["max_retries"] == settings.generation.max_retries
    assert 0 <= captured["max_retries"] <= 5  # never unlimited


# --------------------------------------------------------------------------- #
# Rejected reasoning settings
# --------------------------------------------------------------------------- #


def test_rejected_reasoning_settings_are_dropped_for_later_calls() -> None:
    rejection = status_error(groq.BadRequestError, 400, "`reasoning_effort` is not supported")
    fake = FakeGroq(rejection, make_response("ok"), make_response("ok again"))
    client = LLMClient(client=fake)

    first = client.generate(ModelTier.LARGE, "hello")
    second = client.generate(ModelTier.LARGE, "hello again")

    assert first.status is second.status is NodeStatus.SUCCESS
    assert len(fake.calls) == 3  # rejected, retried, then one clean call
    assert "reasoning_effort" not in fake.calls[2] and "reasoning_format" not in fake.calls[2]
    assert "qwen/qwen3.8-27b" in client.reasoning_fallbacks
    # Other models are not affected.
    assert "openai/gpt-oss-20b" not in client.reasoning_fallbacks


def test_other_bad_requests_are_retried_once_and_then_reported() -> None:
    too_long = status_error(groq.BadRequestError, 400, "context length exceeded")
    fake = FakeGroq(too_long, too_long, make_response("never reached"))
    client = LLMClient(client=fake)
    result = client.generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.FAILED
    assert len(fake.calls) == 2  # one retry, not more
    assert "HTTP 400" in (result.error or "") and "context length exceeded" in (result.error or "")
    assert client.reasoning_fallbacks == {}


# --------------------------------------------------------------------------- #
# Failures are reported, never mistaken for answers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (status_error(groq.AuthenticationError, 401, "Invalid API Key"), "Check GROQ_API_KEY in .env"),
        (status_error(groq.PermissionDeniedError, 403, "blocked"), "Model Permissions"),
        (status_error(groq.NotFoundError, 404, "model does not exist"), "Check model_id in app/config.py"),
        (status_error(groq.RateLimitError, 429, "Limit 8000, Used 7900"), "Rate limit reached (HTTP 429"),
        (status_error(groq.APIStatusError, 413, "Request too large"), "HTTP 413"),
        (status_error(groq.InternalServerError, 503, "over capacity"), "Groq server error (HTTP 503"),
        (groq.APITimeoutError(request=_REQUEST), "timed out after"),
        (groq.APIConnectionError(request=_REQUEST), "Could not reach Groq"),
    ],
)
def test_api_errors_become_failed_results_with_an_actionable_message(
    error: Exception, expected: str
) -> None:
    fake = FakeGroq(error)
    result = LLMClient(client=fake).generate(ModelTier.MEDIUM, "hello")

    assert result.status is NodeStatus.FAILED
    assert result.output is None
    assert result.cost_usd == 0  # Groq does not bill failed requests
    assert expected in (result.error or "")
    assert len(fake.calls) == 1  # this class adds no retries of its own for these errors


def test_unexpected_exceptions_do_not_escape() -> None:
    fake = FakeGroq(TypeError("create() got an unexpected keyword argument"))
    result = LLMClient(client=fake).generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.FAILED
    assert "Unexpected error calling Groq (TypeError)" in (result.error or "")


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(choices=[], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=None, finish_reason="stop")], usage=None),
        SimpleNamespace(choices=None, usage=SimpleNamespace(prompt_tokens=None, completion_tokens=None)),
        SimpleNamespace(),  # nothing we expect at all
        make_response("   "),
        make_response("<think>only thinking</think>"),
    ],
)
def test_empty_or_malformed_responses_fail_instead_of_crashing(response: Any) -> None:
    result = LLMClient(client=FakeGroq(response)).generate(ModelTier.SMALL, "hello")

    assert result.status is NodeStatus.FAILED
    assert result.output is None
    assert result.error


# --------------------------------------------------------------------------- #
# The API key stays secret
# --------------------------------------------------------------------------- #


def test_key_is_hidden_when_settings_are_printed_or_dumped() -> None:
    settings = settings_with_key()

    assert settings.has_groq_key
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)
    assert FAKE_KEY not in settings.model_dump_json()


def test_blank_key_counts_as_missing() -> None:
    settings = get_settings().model_copy(update={"groq_api_key": SecretStr("")})
    assert not settings.has_groq_key
    result = LLMClient(settings).generate(ModelTier.SMALL, "hello")
    assert result.status is NodeStatus.FAILED
    assert "GROQ_API_KEY is not set" in (result.error or "")


def test_error_messages_never_contain_the_key() -> None:
    echo = status_error(groq.AuthenticationError, 401, f"Invalid API Key: {FAKE_KEY}")
    other = status_error(groq.BadRequestError, 400, "bad header gsk_someOtherKey12345678")
    client = LLMClient(settings_with_key(), client=FakeGroq(echo, other, other))

    first = client.generate(ModelTier.SMALL, "hello")
    second = client.generate(ModelTier.SMALL, "hello")

    for result in (first, second):
        assert result.status is NodeStatus.FAILED
        assert "gsk_" not in (result.error or "")
        assert "[key hidden]" in (result.error or "")


# --------------------------------------------------------------------------- #
# python run.py ping
# --------------------------------------------------------------------------- #


def ping(monkeypatch: pytest.MonkeyPatch, settings: Settings, *results: Any) -> tuple:
    """Run the ping command against scripted Groq results. Returns (exit code, output, fake)."""
    fake = FakeGroq(*results)
    created: List[LLMClient] = []

    def make_client(given: Settings) -> LLMClient:
        created.append(LLMClient(given, client=fake))
        return created[-1]

    console = Console(record=True, width=220)
    monkeypatch.setattr(models_module, "LLMClient", make_client)
    monkeypatch.setattr(run, "console", console)
    code = run.run_ping(settings)
    return code, console.export_text(), fake


def test_ping_without_a_key_sends_nothing_and_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings().model_copy(update={"groq_api_key": None})
    code, output, fake = ping(monkeypatch, settings)

    assert code == 1
    assert fake.calls == []
    assert "GROQ_API_KEY is not set" in output and ".env" in output


def test_ping_tests_each_tier_and_reports_model_latency_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, output, fake = ping(monkeypatch, settings_with_key(), *[make_response("OK")] * 5)

    assert code == 0
    assert [call["model"] for call in fake.calls] == [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        # Then each model's recovery effort is checked against the API as well.
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]
    assert [call["reasoning_effort"] for call in fake.calls] == [
        "low", "medium", "medium", "low", "low"
    ]
    assert "every recovery effort was accepted" in output
    for model_id in ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
        assert model_id in output
    assert "150" in output  # tokens (100 prompt + 50 completion)
    assert "accepted" in output and "All three tiers answered" in output
    assert FAKE_KEY not in output


def test_ping_reports_one_failing_tier_without_hiding_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, output, fake = ping(
        monkeypatch,
        settings_with_key(),
        make_response("OK"),
        make_response("OK"),
        status_error(groq.NotFoundError, 404, "The model `qwen/qwen3.8-27b` does not exist"),
        make_response("OK"),  # the medium model's recovery effort
    )

    assert code == 1
    # Every tier was still tried; the recovery effort only where the model answered.
    assert [call["model"] for call in fake.calls][3:] == ["openai/gpt-oss-120b"]
    assert len(fake.calls) == 4
    assert output.count("ok") >= 2 and "failed" in output
    assert "large: Model not found (HTTP 404)" in output
    assert "All three tiers answered" not in output
    assert FAKE_KEY not in output


def test_ping_reports_rejected_reasoning_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    code, output, _ = ping(
        monkeypatch,
        settings_with_key(),
        make_response("OK"),
        make_response("OK"),
        status_error(groq.BadRequestError, 400, "reasoning_format is not supported"),
        make_response("OK"),
        make_response("OK"),  # the medium model's recovery effort
    )

    assert code == 0  # the tier works, but the setting needs attention
    assert "not accepted" in output
    assert "did not accept the reasoning settings" in output
