"""Usage limits for a public demo: per browser session and for the whole server.

Why this exists: a public page with a Groq key behind it must not let one
visitor (or many at once) use up the key's quota or money.

* **Every model call counts, not only queries.** One question can call the
  estimator's tie-break, an answer model, a retry, the verifier, a stronger
  model after escalation and the fixed pipeline. ``MeteredLLM`` wraps the
  router's shared LLM client and reports each call and its tokens to
  ``UsageGuard``. The router itself is unchanged.
* **Concurrent requests cannot slip past a limit.** ``UsageGuard.session``
  admits a query under a lock and reserves the most calls and tokens it
  could use (its per-query budget). A daily limit is checked against what
  was used *plus* what running queries have reserved, so two queries that
  start at the same moment cannot both take the last allowance. A session
  runs one live query at a time and the server ``max_concurrent``.
* **Provider limits stop traffic instead of retrying.** A rate limit, a
  used-up daily quota or a rejected key pauses live inference for everyone;
  calls made during the pause are not sent. Recorded results stay readable.

A session limit is checked when a query starts, so the query that crosses it
may finish slightly above it (its own budget bounds by how much). Daily
limits are never exceeded by queries admitted here. Counters live in memory:
a restart (or a new day, UTC) starts them again.
"""

from __future__ import annotations

import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, Optional

from app.config import Settings, get_settings
from app.models.schemas import NodeResult, NodeStatus, NodeType

#: Most sessions remembered (the oldest idle ones are forgotten first).
_MAX_SESSIONS = 5000
#: Errors that mean the request was never sent to the provider.
_NOT_SENT = ("missing_key", "budget", "live_paused")
#: "Groq says to retry in 12 s" (see ``LLMClient._describe_error``).
_RETRY_IN = re.compile(r"retry in\s+([\d.]+)\s*s", re.IGNORECASE)
#: Words Groq uses when a per-day allowance is used up.
_DAILY = re.compile(r"per day|\bTPD\b|\bRPD\b|daily", re.IGNORECASE)


class UsageRefused(Exception):
    """A live query was not started. ``message`` says why, in plain words."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind


@dataclass
class _Totals:
    queries: int = 0
    calls: int = 0
    http_requests: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    errors: int = 0

    def add(self, calls: int, http_requests: int, tokens: int, cost: float, error: bool) -> None:
        self.calls += calls
        self.http_requests += http_requests
        self.tokens += tokens
        self.cost_usd += cost
        self.errors += int(error)


@dataclass
class _Session(_Totals):
    running: bool = False
    last_seen: float = 0.0


@dataclass
class Ticket:
    """One admitted query: what it reserved and what it has used so far."""

    session_id: str
    reserved_calls: int
    reserved_tokens: int
    used: _Totals = field(default_factory=_Totals)

    @property
    def outstanding_calls(self) -> int:
        return max(0, self.reserved_calls - self.used.calls)

    @property
    def outstanding_tokens(self) -> int:
        return max(0, self.reserved_tokens - self.used.tokens)


@dataclass(frozen=True)
class Allowance:
    """What is left, for the dashboard. ``None`` = no limit."""

    #: The provider can be used (key set, not paused, not switched off).
    live: bool
    #: This session may start a live question now.
    can_ask: bool
    #: Why it may not: the provider's state or a used-up limit.
    reason: Optional[str]
    session_queries_left: Optional[int]
    session_calls_left: Optional[int]
    session_tokens_left: Optional[int]
    daily_queries_left: Optional[int]
    daily_calls_left: Optional[int]
    daily_tokens_left: Optional[int]
    running: int
    session: Dict[str, float]
    today: Dict[str, float]


def _left(limit: int, used: int) -> Optional[int]:
    return None if limit <= 0 else max(0, limit - used)


class UsageGuard:
    """Counts live model use and refuses queries beyond the configured limits."""

    def __init__(
        self, settings: Optional[Settings] = None, clock: Callable[[], float] = time.time
    ) -> None:
        self.settings: Settings = settings or get_settings()
        self._clock = clock
        self._lock = threading.Lock()
        self._local = threading.local()
        self._sessions: Dict[str, _Session] = {}
        self._tickets: Dict[int, Ticket] = {}
        self._day = self._today()
        self._daily = _Totals()
        self._paused_until = 0.0
        self._pause_reason: Optional[str] = None
        self._disabled_reason: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Admission
    # ------------------------------------------------------------------ #

    def reservation(self, compare_with_baseline: bool = False) -> tuple[int, int]:
        """Most calls and tokens one query may use: what it reserves when admitted.

        Calls: the estimator's tie-break, then up to ``max_escalations + 1``
        attempts plus one fallback attempt, each with an answer, one bounded
        retry and a verifier; plus the fixed pipeline when it is compared.
        Tokens: the per-query token budget, plus the fixed pipeline's call.
        """
        budget = self.settings.budget
        calls = 1 + 3 * (budget.max_escalations + 2) + int(compare_with_baseline)
        tokens = budget.max_total_tokens
        if compare_with_baseline:
            large = self.settings.get_model(self.settings.baseline.tier)
            tokens += large.output_cap + 4_000  # its answer plus the passages it reads
        return calls, tokens

    @contextmanager
    def session(self, session_id: str, compare_with_baseline: bool = False) -> Iterator[Ticket]:
        """Run one live query for a session, or raise ``UsageRefused``.

        Model calls made inside the ``with`` block (in this thread) are
        counted against the session and the day.
        """
        ticket = self._admit(session_id, compare_with_baseline)
        self._local.ticket = ticket
        try:
            yield ticket
        finally:
            self._local.ticket = None
            with self._lock:
                self._tickets.pop(id(ticket), None)
                state = self._sessions.get(session_id)
                if state is not None:
                    state.running = False

    def _admit(self, session_id: str, compare: bool) -> Ticket:
        usage = self.settings.usage
        calls, tokens = self.reservation(compare)
        with self._lock:
            self._roll_day()
            refusal = self._live_refusal()
            if refusal:
                raise UsageRefused(refusal[0], refusal[1])
            state = self._sessions.get(session_id)
            if state is None:
                self._forget_idle()
                state = self._sessions[session_id] = _Session()
            if state.running:
                raise UsageRefused(
                    "Your previous question is still running. Wait for it to finish.", "busy"
                )
            if usage.max_concurrent and len(self._tickets) >= usage.max_concurrent:
                raise UsageRefused(
                    "The live demo is answering other visitors' questions right now. "
                    "Try again in a few seconds.",
                    "busy",
                )
            refusal = self._limit_refusal(state, calls, tokens)
            if refusal:
                raise UsageRefused(refusal[0], refusal[1])
            ticket = Ticket(session_id, calls, tokens)
            self._tickets[id(ticket)] = ticket
            state.running = True
            state.queries += 1
            state.last_seen = self._clock()
            self._daily.queries += 1
            return ticket

    def _limit_refusal(self, state: _Session, calls: int, tokens: int) -> Optional[tuple[str, str]]:
        """A used-up session or daily limit, as (message, kind). Call with the lock held."""
        usage = self.settings.usage
        for limit, used, what in (
            (usage.session_max_queries, state.queries, "questions"),
            (usage.session_max_model_calls, state.calls, "model calls"),
            (usage.session_max_tokens, state.tokens, "tokens"),
        ):
            if limit and used >= limit:
                return (
                    f"This session has used its live allowance ({limit:,} {what}). "
                    "Recorded benchmark runs and replays are still available.",
                    "session_limit",
                )
        pending_calls = sum(t.outstanding_calls for t in self._tickets.values())
        pending_tokens = sum(t.outstanding_tokens for t in self._tickets.values())
        for limit, used, need, what in (
            (usage.daily_max_queries, self._daily.queries, 1, "questions"),
            (usage.daily_max_model_calls, self._daily.calls + pending_calls, calls, "model calls"),
            (usage.daily_max_tokens, self._daily.tokens + pending_tokens, tokens, "tokens"),
        ):
            if limit and used + need > limit:
                return (
                    f"The demo has reached today's live limit ({limit:,} {what}). "
                    "Recorded benchmark runs and replays are still available.",
                    "daily_limit",
                )
        return None

    # ------------------------------------------------------------------ #
    # Metering (called by MeteredLLM)
    # ------------------------------------------------------------------ #

    def call_refusal(self) -> Optional[str]:
        """Why a model call must not be sent now (``None`` = it may be sent)."""
        with self._lock:
            refusal = self._live_refusal()
        return refusal[0] if refusal else None

    def record(self, result: NodeResult) -> None:
        """Count one model call and react to provider limits it reports."""
        sent = result.error_kind not in _NOT_SENT
        calls = 1 if sent else 0
        http = (result.http_attempts or 1) if sent else 0
        tokens = result.usage.total_tokens
        failed = result.status is NodeStatus.FAILED and sent
        ticket: Optional[Ticket] = getattr(self._local, "ticket", None)
        with self._lock:
            self._roll_day()
            self._daily.add(calls, http, tokens, result.cost_usd, failed)
            if ticket is not None:
                ticket.used.add(calls, http, tokens, result.cost_usd, failed)
                state = self._sessions.get(ticket.session_id)
                if state is not None:
                    state.add(calls, http, tokens, result.cost_usd, failed)
            if failed:
                self._react(result)

    def _react(self, result: NodeResult) -> None:
        """Pause live inference after a provider limit or a rejected key."""
        usage = self.settings.usage
        error = result.error or ""
        now = self._clock()
        if result.error_kind == "auth":
            self._disabled_reason = (
                "The model provider rejected the server's API key, so live inference is off. "
                "Recorded benchmark runs and replays are still available."
            )
        elif result.error_kind == "rate_limit":
            if _DAILY.search(error):
                pause = usage.quota_pause_s
                why = "the provider's daily quota for this demo is used up"
            else:
                match = _RETRY_IN.search(error)
                wait = float(match.group(1)) if match else 0.0
                pause = min(max(usage.rate_limit_pause_s, wait), usage.quota_pause_s)
                why = "the provider reported a rate limit"
            until = now + pause
            if until > self._paused_until:
                self._paused_until = until
                self._pause_reason = why

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #

    def allowance(self, session_id: Optional[str]) -> Allowance:
        usage = self.settings.usage
        with self._lock:
            self._roll_day()
            refusal = self._live_refusal()
            state = self._sessions.get(session_id or "") or _Session()
            calls, tokens = self.reservation()
            blocked = refusal or self._limit_refusal(state, calls, tokens)
            pending_calls = sum(t.outstanding_calls for t in self._tickets.values())
            pending_tokens = sum(t.outstanding_tokens for t in self._tickets.values())
            return Allowance(
                live=refusal is None,
                can_ask=blocked is None,
                reason=blocked[0] if blocked else None,
                session_queries_left=_left(usage.session_max_queries, state.queries),
                session_calls_left=_left(usage.session_max_model_calls, state.calls),
                session_tokens_left=_left(usage.session_max_tokens, state.tokens),
                daily_queries_left=_left(usage.daily_max_queries, self._daily.queries),
                daily_calls_left=_left(usage.daily_max_model_calls, self._daily.calls + pending_calls),
                daily_tokens_left=_left(usage.daily_max_tokens, self._daily.tokens + pending_tokens),
                running=len(self._tickets),
                session=self._as_dict(state),
                today=self._as_dict(self._daily),
            )

    @staticmethod
    def _as_dict(totals: _Totals) -> Dict[str, float]:
        return {
            "queries": totals.queries,
            "model_calls": totals.calls,
            "http_requests": totals.http_requests,
            "tokens": totals.tokens,
            "cost_usd": round(totals.cost_usd, 6),
            "failed_calls": totals.errors,
        }

    # ------------------------------------------------------------------ #
    # Internals (call with the lock held)
    # ------------------------------------------------------------------ #

    def _live_refusal(self) -> Optional[tuple[str, str]]:
        if not self.settings.usage.live_inference:
            return (
                "Live inference is switched off on this server. Recorded benchmark runs, "
                "replays and the simulation are still available.",
                "disabled",
            )
        if not self.settings.has_groq_key:
            return (
                "No model provider key is configured on this server, so live inference is off. "
                "Recorded benchmark runs, replays and the simulation are still available.",
                "no_key",
            )
        if self._disabled_reason:
            return self._disabled_reason, "disabled"
        remaining = self._paused_until - self._clock()
        if remaining > 0:
            minutes = max(1, round(remaining / 60))
            return (
                f"Live inference is paused for about {minutes} min because "
                f"{self._pause_reason}. Recorded benchmark runs and replays are still available.",
                "paused",
            )
        return None

    def _today(self) -> str:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc).date().isoformat()

    def _roll_day(self) -> None:
        today = self._today()
        if today != self._day:
            self._day = today
            self._daily = _Totals()

    def _forget_idle(self) -> None:
        if len(self._sessions) < _MAX_SESSIONS:
            return
        idle = sorted(
            (key for key, state in self._sessions.items() if not state.running),
            key=lambda key: self._sessions[key].last_seen,
        )
        for key in idle[: len(self._sessions) - _MAX_SESSIONS + 1]:
            del self._sessions[key]


class MeteredLLM:
    """Wraps an LLM client: every ``generate`` call is counted by a ``UsageGuard``.

    While live inference is paused, a call is not sent; it returns a failed
    result (``error_kind="live_paused"``) that the router handles like any
    unavailable model. Everything else is passed through to the wrapped client.
    """

    def __init__(self, llm: Any, guard: UsageGuard) -> None:
        self._llm = llm
        self._guard = guard

    @property
    def wrapped(self) -> Any:
        return self._llm

    def generate(self, tier: Any, prompt: str, *args: Any, **kwargs: Any) -> NodeResult:
        refusal = self._guard.call_refusal()
        if refusal is not None:
            model = self._llm.settings.get_model(tier) if hasattr(self._llm, "settings") else None
            return NodeResult(
                node_id=str(kwargs.get("node_id", "model")),
                node_type=kwargs.get("node_type", NodeType.MODEL),
                status=NodeStatus.FAILED,
                model_id=model.model_id if model else None,
                error=f"Not sent: {refusal}",
                error_kind="live_paused",
            )
        result = self._llm.generate(tier, prompt, *args, **kwargs)
        self._guard.record(result)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


def install_meter(router: Any, guard: UsageGuard) -> MeteredLLM:
    """Make every stage of a router call its model through one ``MeteredLLM``.

    The router shares one client between its stages; each reference to it
    is replaced. Calling this twice does not wrap the client twice.
    """
    current = router.llm
    if isinstance(current, MeteredLLM):
        return current
    metered = MeteredLLM(current, guard)
    for owner in (router, getattr(router, "estimator", None), getattr(router, "executor", None)):
        if owner is not None and getattr(owner, "llm", None) is current:
            owner.llm = metered
    return metered
