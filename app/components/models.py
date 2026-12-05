"""LLM wrappers for the three model tiers (small / medium / large).

``LLMClient`` is one thin class around the Groq SDK. You give it a tier and a
prompt; it calls the model configured for that tier and returns a
``NodeResult`` holding the answer plus token usage, cost and latency.

Design rules:

* ``generate`` never raises. A rate limit, a timeout, a bad or missing key, a
  malformed reply or any other failure comes back as a ``NodeResult`` with
  status FAILED and an error message, so the executor can treat every node
  the same way and a failed call is never mistaken for an answer.
* Error messages say what to do next and never contain the API key.
* Retries are bounded: the SDK retries rate limits, timeouts and server
  errors ``generation.max_retries`` times, and this class retries a rejected
  request at most once (without the reasoning settings).
* Cost is computed from the real token counts the provider reports, using the
  prices in ``app/config.py``. Failed requests are not billed by Groq.
* Latency is wall-clock time measured around the call, including retries.
* HTTP requests are counted as they are sent, so an error message reports
  the attempts that really happened rather than the configured maximum.
* A rate limit that is used up for the moment (worth trying again later) is
  told apart from a request that is larger than the account allows (never
  worth sending again). After the second kind, later requests to that
  model are capped at the limit Groq reported.
* Organisation and project IDs are masked in error messages, like the key.
* The provider's ``finish_reason`` is recorded. A reply that stopped at the
  token limit ("length") is marked ``incomplete`` so it is not treated as
  a finished answer.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import groq

from app.config import ModelConfig, ModelTier, Settings, get_settings
from app.models.schemas import NodeResult, NodeStatus, NodeType, TokenUsage
from app.utils.helpers import Timer

#: Some reasoning models can return their thinking inside <think> tags.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)

#: Anything that looks like a Groq API key. Used to scrub error messages.
_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9_\-]{6,}")

#: Account identifiers Groq includes in some messages. Not secrets, but not
#: something to show on a dashboard or in a demo video either.
# An ID has a digit in it, which keeps ordinary words such as "user_message" readable.
_ACCOUNT_ID_PATTERN = re.compile(r"\b(?:org|proj|project|user)_(?=[A-Za-z]*\d)[A-Za-z0-9]{6,}\b")

#: "Limit 1000, Requested 1024" in a rate-limit message.
_LIMIT_PATTERN = re.compile(r"Limit\s+(\d+),\s*Requested\s+(\d+)", re.IGNORECASE)

#: Response headers kept for diagnostics (see ``LLMClient.rate_limits``).
_RATE_LIMIT_HEADERS = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)

#: Longest error message stored on a NodeResult.
_MAX_ERROR_CHARS = 300


class MissingAPIKeyError(RuntimeError):
    """Raised internally when GROQ_API_KEY is not configured."""


def strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` blocks and return only the final answer.

    If a ``<think>`` tag was opened but never closed, the model ran out of
    tokens while still thinking, so there is no answer and "" is returned.
    """
    text = _THINK_BLOCK.sub("", text)
    unclosed = _THINK_OPEN.search(text)
    if unclosed:
        text = text[: unclosed.start()]
    return text.strip()


class LLMClient:
    """Calls the model configured for a tier and reports what it cost."""

    #: ``generate`` accepts a per-call ``reasoning_effort``.
    supports_reasoning_override = True

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[Any] = None,
        transport: Optional[Any] = None,
    ) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            client: A ready Groq client. Leave empty in normal use; tests pass
                a fake here so no real API call is made.
            transport: An ``httpx`` transport for the real Groq client. Tests
                pass a mock transport to run the real SDK without a network.
        """
        self.settings: Settings = settings or get_settings()
        self._client: Optional[Any] = client
        self._transport: Optional[Any] = transport
        #: Per-thread record of the call in progress: HTTP requests sent and
        #: the rate-limit headers of the last response.
        self._call = threading.local()
        #: model ID -> output-token limit Groq reported when it rejected a
        #: request as too large. Later requests to that model stay under it.
        self._output_limits: Dict[str, int] = {}
        #: model ID -> rate-limit headers from its most recent response.
        self._rate_limits: Dict[str, Dict[str, str]] = {}
        #: model ID -> Groq's message, for models that rejected the reasoning
        #: settings. Later calls to those models leave the settings out, so
        #: the rejected request is not repeated on every call.
        self._reasoning_rejected: Dict[str, str] = {}
        #: (model ID, effort) -> Groq's message, for a one-off reasoning
        #: effort a model refused. That effort is not sent to it again.
        self._effort_rejected: Dict[Tuple[str, str], str] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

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
        """Send a prompt to the tier's model and return a ``NodeResult``.

        Args:
            tier: Which model size to use.
            prompt: The user's question (plus any retrieved context).
            system_prompt: Instructions for the model. Groq advises against
                system messages for reasoning models, so these are placed at
                the top of the user message instead.
            max_output_tokens: Cap on output tokens. For reasoning models
                this includes hidden thinking tokens. Defaults to config.
            temperature: Sampling temperature. Defaults to config.
            node_id: ID of the graph node this call belongs to.
            node_type: MODEL for an answer, VERIFIER for a checking call.
            json_mode: Ask the model for a JSON object. The prompt must
                mention JSON for this to work.
            reasoning_effort: Use this reasoning effort for this one call
                instead of the model's configured one. Only the executor's
                bounded recovery passes it (see ``GraphExecutor``).
        """
        model = self.settings.get_model(tier)
        generation = self.settings.generation
        allowance = self.output_allowance(tier, max_output_tokens)

        # Parameters every model accepts.
        params: Dict[str, Any] = {
            "model": model.model_id,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": generation.temperature if temperature is None else temperature,
            "max_completion_tokens": allowance,
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}

        response: Any = None
        error: Optional[str] = None
        kind = "unknown"
        self._call.attempts = 0
        self._call.headers = {}
        with Timer() as timer:
            try:
                response = self._create(self._get_client(), params, model, reasoning_effort)
            except MissingAPIKeyError as exc:
                error, kind = str(exc), "missing_key"
            except groq.APIError as exc:
                error, kind = self._describe_error(exc, model, self._call.attempts)
            except Exception as exc:  # never let a provider problem crash the pipeline
                error = self._redact(f"Unexpected error calling Groq ({type(exc).__name__}): {exc}")
        if self._call.headers:
            self._rate_limits[model.model_id] = dict(self._call.headers)
        # How many HTTP requests were really sent (None when it cannot be known).
        http_attempts = self._call.attempts or None

        if response is None:
            return self._failed(
                model, node_id, node_type, timer.elapsed_ms, error, kind, allowance
            ).model_copy(update={"http_attempts": http_attempts})
        try:
            result = self._to_node_result(response, model, node_id, node_type, timer.elapsed_ms)
        except Exception as exc:  # a reply that does not have the expected shape
            return self._failed(
                model,
                node_id,
                node_type,
                timer.elapsed_ms,
                f"Groq returned a response that could not be read ({type(exc).__name__}).",
                "bad_response",
                allowance,
            )
        return result.model_copy(
            update={"output_allowance": allowance, "http_attempts": http_attempts}
        )

    def output_allowance(self, tier: ModelTier, requested: Optional[int] = None) -> int:
        """Return the ``max_completion_tokens`` a request to this tier will carry.

        It is the requested amount (or the configured default), held under
        the model's own limit, the cap configured for the account, and any
        limit Groq has reported for this model during this run.
        """
        model = self.settings.get_model(tier)
        allowance = min(requested or self.settings.generation.max_output_tokens, model.output_cap)
        learned = self._output_limits.get(model.model_id)
        return max(1, min(allowance, learned) if learned else allowance)

    @property
    def output_limits(self) -> Dict[str, int]:
        """Output-token limits learned from "request too large" errors, by model ID."""
        return dict(self._output_limits)

    @property
    def rate_limits(self) -> Dict[str, Dict[str, str]]:
        """Rate-limit headers from each model's most recent response.

        Per Groq's documentation the request headers describe the daily
        request limit and the token headers the tokens-per-minute limit.
        Empty when a test double is used instead of the real client.
        """
        return {model: dict(headers) for model, headers in self._rate_limits.items()}

    def reasoning_effort_supported(self, tier: ModelTier, effort: str) -> bool:
        """May this one-off ``reasoning_effort`` be sent to the tier's model?

        Three checks, none of which sends a request: the provider documents
        the value for the model (``ModelConfig.supported_reasoning_efforts``),
        the model has not refused that value earlier in this process, and the
        model has not refused its reasoning settings altogether (an override
        would then be dropped and the call would run on the provider's
        defaults, which must never happen silently).
        """
        model = self.settings.get_model(tier)
        return (
            model.supports_reasoning_effort(effort)
            and (model.model_id, effort) not in self._effort_rejected
            and model.model_id not in self._reasoning_rejected
        )

    @property
    def rejected_reasoning_efforts(self) -> Dict[Tuple[str, str], str]:
        """One-off reasoning efforts a model refused, with Groq's message."""
        return dict(self._effort_rejected)

    @property
    def reasoning_fallbacks(self) -> Dict[str, str]:
        """Models that rejected the reasoning settings, with Groq's message.

        Empty in a healthy setup. ``python run.py ping`` reports it, because
        a model in this list runs with the provider's default reasoning
        instead of the level set in ``app/config.py``.
        """
        return dict(self._reasoning_rejected)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _get_client(self) -> Any:
        """Create the Groq client on first use."""
        if self._client is None:
            key = self.settings.groq_api_key
            if key is None or not key.get_secret_value():
                raise MissingAPIKeyError(
                    "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                )
            http_options: Dict[str, Any] = {
                # Count every request and keep the rate-limit headers, so
                # errors can say what really happened.
                "event_hooks": {"request": [self._on_request], "response": [self._on_response]}
            }
            if self._transport is not None:
                http_options["transport"] = self._transport
            self._client = groq.Groq(
                api_key=key.get_secret_value(),
                timeout=self.settings.generation.request_timeout_s,
                # The SDK waits and retries rate limits (429), timeouts and
                # server errors up to this many times, unless Groq says a
                # retry is pointless (as it does for an over-size request).
                max_retries=self.settings.generation.max_retries,
                http_client=groq.DefaultHttpxClient(**http_options),
            )
        return self._client

    def _on_request(self, request: Any) -> None:
        """Called by httpx for every HTTP request, including SDK retries."""
        self._call.attempts = getattr(self._call, "attempts", 0) + 1

    def _on_response(self, response: Any) -> None:
        """Called by httpx for every HTTP response: keep the rate-limit headers."""
        headers = {
            name: response.headers[name] for name in _RATE_LIMIT_HEADERS if name in response.headers
        }
        headers["status"] = str(response.status_code)
        self._call.headers = headers

    def _headers(self) -> Dict[str, str]:
        """Headers of the last response in the call in progress."""
        return getattr(self._call, "headers", {}) or {}

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> List[Dict[str, str]]:
        """Build the chat messages, folding instructions into the user turn."""
        content = f"{system_prompt.strip()}\n\n{prompt}" if system_prompt else prompt
        return [{"role": "user", "content": content}]

    @staticmethod
    def _reasoning_params(model: ModelConfig) -> Dict[str, Any]:
        """Reasoning controls for one model.

        The parameters differ per model family (see app/config.py), so they
        are read from the model's own configuration rather than assumed.
        """
        params: Dict[str, Any] = dict(model.hide_reasoning_params)
        if model.reasoning_effort:
            params["reasoning_effort"] = model.reasoning_effort
        return params

    def _create(
        self,
        client: Any,
        params: Dict[str, Any],
        model: ModelConfig,
        reasoning_effort: Optional[str] = None,
    ) -> Any:
        """Call the API. If the request is rejected, retry once without the reasoning settings."""
        reasoning_params = (
            {} if model.model_id in self._reasoning_rejected else self._reasoning_params(model)
        )
        override = bool(reasoning_effort and reasoning_params)
        if override:
            reasoning_params["reasoning_effort"] = reasoning_effort
        try:
            return client.chat.completions.create(**params, **reasoning_params)
        except groq.BadRequestError as exc:
            if not reasoning_params:
                raise
            if override:
                # A one-off effort was refused. The request is not repeated
                # without its reasoning settings (that would change how the
                # model runs without anyone asking), and the model's normal
                # settings, which have worked, are not blamed for it.
                detail = self._provider_message(exc)
                if "reasoning" in f"{exc} {detail}".lower():
                    self._effort_rejected[(model.model_id, str(reasoning_effort))] = (
                        self._redact(detail)[:_MAX_ERROR_CHARS]
                    )
                raise
            response = client.chat.completions.create(**params)  # raises if still rejected
            detail = self._provider_message(exc)
            if "reasoning" in f"{exc} {detail}".lower():
                # The retry worked and Groq named a reasoning setting, so
                # stop sending them to this model.
                self._reasoning_rejected[model.model_id] = self._redact(detail)[:_MAX_ERROR_CHARS]
            return response

    def _redact(self, text: str) -> str:
        """Remove the API key (or anything shaped like one) and account IDs."""
        key = self.settings.groq_api_key
        secret = key.get_secret_value() if key is not None else ""
        if secret:
            text = text.replace(secret, "[key hidden]")
        text = _KEY_PATTERN.sub("[key hidden]", text)
        return _ACCOUNT_ID_PATTERN.sub("[id hidden]", text)

    def _describe_error(
        self, exc: groq.APIError, model: ModelConfig, attempts: int
    ) -> Tuple[str, str]:
        """Turn a provider exception into ``(message, kind)``.

        The message says what to do next. ``kind`` is a short code the router
        uses to decide whether another model is worth trying. ``attempts`` is
        how many HTTP requests were really sent (0 = not known), so the
        message never claims retries that did not happen.
        """
        if attempts > 1:
            tries = f" after {attempts} attempts"
        elif attempts == 1:
            tries = ", not retried"
        else:
            tries = ""
        status = getattr(exc, "status_code", None)
        detail = self._provider_message(exc)

        if isinstance(exc, groq.APITimeoutError):
            kind = "timeout"
            label = f"Request timed out after {self.settings.generation.request_timeout_s:.0f} s{tries}"
        elif isinstance(exc, groq.APIConnectionError):
            kind = "connection"
            label = "Could not reach Groq. Check the internet connection"
        elif isinstance(exc, groq.RateLimitError) or status == 413:
            limit = self._parse_limit(detail)
            if status == 413 or limit is not None or "request too large" in detail.lower():
                # The request itself is bigger than the account allows. Sending
                # it again, now or later, cannot succeed.
                kind = "request_too_large"
                cap_name = f"OUTPUT_CAP_{model.tier.value.upper()}"
                label = f"Request too large for this account's limit (HTTP {status}{tries})."
                if limit is not None:
                    label += (
                        f" It asked for up to {limit[1]} tokens and the limit is {limit[0]} per "
                        "minute."
                    )
                label += f" Waiting will not help: lower {cap_name} in .env"
                if limit is not None and "output" in detail.lower():
                    self._output_limits[model.model_id] = limit[0]
            else:
                kind = "rate_limit"
                wait = self._headers().get("retry-after")
                advice = f"Groq says to retry in {wait} s" if wait else "Wait a minute and try again"
                label = (
                    f"Rate limit reached (HTTP 429{tries}). {advice}, or check the limits page "
                    "in the Groq console"
                )
        elif isinstance(exc, groq.AuthenticationError):
            kind = "auth"
            label = "Groq rejected the API key (HTTP 401). Check GROQ_API_KEY in .env"
        elif isinstance(exc, groq.PermissionDeniedError):
            kind = "model_unavailable"
            label = (
                "Access denied (HTTP 403). The key may not be allowed to use this model; "
                "check Model Permissions in the Groq console"
            )
        elif isinstance(exc, groq.NotFoundError):
            kind = "model_unavailable"
            label = "Model not found (HTTP 404). Check model_id in app/config.py"
        elif isinstance(exc, groq.BadRequestError):
            kind = "bad_request"
            label = "Groq rejected the request (HTTP 400)"
        elif isinstance(exc, groq.InternalServerError):
            kind = "server_error"
            label = f"Groq server error (HTTP {status}{tries}). Try again later"
        elif status is not None:
            kind = "unknown"
            label = f"Groq returned HTTP {status}"
        else:
            kind = "unknown"
            label = type(exc).__name__
        return self._redact(f"{label}: {detail}")[:_MAX_ERROR_CHARS], kind

    @staticmethod
    def _parse_limit(message: str) -> Optional[Tuple[int, int]]:
        """Return ``(limit, requested)`` when one request asks for more than the limit.

        Groq words this as "Limit 1000, Requested 1024". A request larger than
        the limit differs from a limit that is merely used up for the moment
        ("Limit 8000, Used 7900"): the first can never succeed as it stands.
        """
        match = _LIMIT_PATTERN.search(message)
        if not match:
            return None
        limit, requested = int(match.group(1)), int(match.group(2))
        return (limit, requested) if requested > limit else None

    @staticmethod
    def _provider_message(exc: groq.APIError) -> str:
        """Groq's own explanation, taken from the error body when there is one."""
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            detail = body.get("error")
            if isinstance(detail, dict) and detail.get("message"):
                return str(detail["message"])
        return str(exc)

    @staticmethod
    def _failed(
        model: ModelConfig,
        node_id: str,
        node_type: NodeType,
        latency_ms: float,
        error: Optional[str],
        kind: str = "unknown",
        allowance: Optional[int] = None,
    ) -> NodeResult:
        return NodeResult(
            node_id=node_id,
            node_type=node_type,
            status=NodeStatus.FAILED,
            model_id=model.model_id,
            latency_ms=latency_ms,
            output_allowance=allowance,
            error=error,
            error_kind=kind,
        )

    @staticmethod
    def _to_node_result(
        response: Any,
        model: ModelConfig,
        node_id: str,
        node_type: NodeType,
        latency_ms: float,
    ) -> NodeResult:
        """Convert a Groq chat completion into a ``NodeResult``."""
        usage = TokenUsage()
        if response.usage is not None:
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens or 0,
                completion_tokens=response.usage.completion_tokens or 0,
            )
        # Tokens are billed even when the answer turns out to be empty.
        cost = model.estimate_cost(usage.prompt_tokens, usage.completion_tokens)

        choice = response.choices[0] if response.choices else None
        message = getattr(choice, "message", None)
        text = strip_reasoning(getattr(message, "content", None) or "")
        finish_reason = getattr(choice, "finish_reason", None) if choice else None
        if not isinstance(finish_reason, str):
            finish_reason = None

        if not text:
            reason = finish_reason if choice else "no choices"
            hint = (
                " The model used its whole token allowance on reasoning."
                if reason == "length"
                else ""
            )
            return NodeResult(
                node_id=node_id,
                node_type=node_type,
                status=NodeStatus.FAILED,
                model_id=model.model_id,
                usage=usage,
                cost_usd=cost,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
                error=f"Model returned no text (finish_reason={reason}).{hint}",
                error_kind="empty_response",
            )

        return NodeResult(
            node_id=node_id,
            node_type=node_type,
            status=NodeStatus.SUCCESS,
            output=text,
            model_id=model.model_id,
            usage=usage,
            cost_usd=cost,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            # The model ran out of tokens part-way through its reply.
            incomplete=finish_reason == "length",
        )
