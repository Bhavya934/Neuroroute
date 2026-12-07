"""Central configuration for NeuroRoute.

Everything the router needs to make a decision lives here:

* the three model tiers (small / medium / large) with price and speed,
* budget limits per query,
* thresholds for complexity and confidence,
* RAG settings,
* the fixed "baseline" pipeline NeuroRoute is benchmarked against.

Secrets (API keys) come from a local ``.env`` file via python-dotenv.
Nothing in this file contains routing logic - it is data only.

Model IDs, prices, limits and reasoning parameters were checked against
https://console.groq.com/docs/models and /docs/reasoning on 3 Dec 2026. Groq changes its lineup
often, so re-check that page (or call ``client.models.list()``) if a model
call fails with "model not found".
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

#: Project root (the folder that contains ``app/``, ``dashboard/`` and ``run.py``).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"


# --------------------------------------------------------------------------- #
# Model tiers
# --------------------------------------------------------------------------- #


class ModelTier(str, Enum):
    """The three model sizes the router can choose between."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


#: Tiers from cheapest to strongest. Escalation moves one step right.
TIER_ORDER: List[ModelTier] = [ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE]


def tier_rank(tier: ModelTier) -> int:
    """Return 0 for small, 1 for medium, 2 for large (for comparing tiers)."""
    return TIER_ORDER.index(tier)


class ModelConfig(BaseModel):
    """Static facts about one model: identity, price and speed."""

    # frozen = values cannot be changed after creation.
    # protected_namespaces=() lets us use field names starting with "model_".
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    tier: ModelTier
    model_id: str = Field(description="ID passed to the provider API.")
    display_name: str
    provider: str = "groq"

    # Price in USD per 1 million tokens.
    input_price_per_m: float = Field(ge=0)
    output_price_per_m: float = Field(ge=0)

    # Speed. Estimated latency = base_latency_ms + output_tokens / tokens_per_second.
    tokens_per_second: float = Field(gt=0, description="Published output speed.")
    base_latency_ms: float = Field(
        ge=0, description="Fixed overhead: network round trip + time to first token."
    )

    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)

    #: All three Groq models are reasoning models. This sets how much hidden
    #: "thinking" they do before answering (thinking tokens are billed as
    #: output tokens). Allowed values differ per model - see
    #: https://console.groq.com/docs/reasoning. ``None`` = provider default.
    reasoning_effort: Optional[str] = None

    #: A lower effort the same model may be asked for, once, after a reply
    #: that held no text because the whole output allowance went on hidden
    #: reasoning. ``None`` = no such retry (the model is already at its
    #: lowest level). Reasoning is lowered, never switched off.
    recovery_reasoning_effort: Optional[str] = None

    #: The ``reasoning_effort`` values the provider documents for this model
    #: (https://console.groq.com/docs/reasoning, read on 5 Dec 2026). Both
    #: efforts above must be in this list, or the configuration is rejected
    #: when it is loaded: a value a model does not accept is found at start-up
    #: and not in the middle of a request. ``python run.py ping`` then checks
    #: each value against the live API.
    supported_reasoning_efforts: Tuple[str, ...] = ()

    #: Extra request parameters that keep the model's thinking out of the
    #: answer text. The parameter differs per model family: GPT-OSS takes
    #: ``include_reasoning`` and rejects ``reasoning_format``; Qwen takes
    #: ``reasoning_format``. The two cannot be sent together.
    hide_reasoning_params: Dict[str, Any] = Field(default_factory=dict)

    #: Output tokens set aside for the model's hidden reasoning when an
    #: answer's allowance is planned. Reasoning tokens are part of the
    #: completion tokens Groq reports and bills, so the allowance must
    #: hold both the reasoning and the visible answer.
    reasoning_token_reserve: int = Field(default=0, ge=0)

    #: Largest ``max_completion_tokens`` this project will request from the
    #: model in one call. ``None`` = the model's own limit. This is for
    #: account rate limits: Groq rejects a request outright when the
    #: output it asks for is larger than the account's output-tokens-per-
    #: minute limit, however long you wait. Override per tier in .env with
    #: OUTPUT_CAP_SMALL / OUTPUT_CAP_MEDIUM / OUTPUT_CAP_LARGE (0 = no cap).
    request_output_cap: Optional[int] = Field(default=None, gt=0)

    description: str = ""

    @model_validator(mode="after")
    def _efforts_are_supported(self) -> "ModelConfig":
        for name in ("reasoning_effort", "recovery_reasoning_effort"):
            effort = getattr(self, name)
            if effort is not None and not self.supports_reasoning_effort(effort):
                raise ValueError(
                    f"{self.model_id}: {name}='{effort}' is not one of the reasoning efforts "
                    f"documented for this model {self.supported_reasoning_efforts}"
                )
        if self.recovery_reasoning_effort == "none":
            raise ValueError(
                f"{self.model_id}: recovery_reasoning_effort may lower reasoning but not "
                "switch it off"
            )
        return self

    def supports_reasoning_effort(self, effort: str) -> bool:
        """Is ``effort`` a value the provider documents for this model?"""
        return effort in self.supported_reasoning_efforts

    @property
    def output_cap(self) -> int:
        """The most output tokens one request may ask for."""
        if self.request_output_cap is None:
            return self.max_output_tokens
        return min(self.max_output_tokens, self.request_output_cap)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Return the USD cost of one call with the given token counts."""
        return (
            prompt_tokens * self.input_price_per_m
            + completion_tokens * self.output_price_per_m
        ) / 1_000_000

    def estimate_latency_ms(self, completion_tokens: int) -> float:
        """Return the expected latency (ms) for a reply of the given length.

        This is a planning estimate. Real latency is measured on every call
        by ``app.tracking.metrics``.
        """
        return self.base_latency_ms + (completion_tokens / self.tokens_per_second) * 1000.0


#: The model behind each tier.
#: Typical latency for a 300-token answer is noted beside each entry.
MODEL_REGISTRY: Dict[ModelTier, ModelConfig] = {
    # ~450 ms for 300 tokens. Cheapest and fastest: easy queries, and the
    # complexity estimator itself if it uses an LLM.
    ModelTier.SMALL: ModelConfig(
        tier=ModelTier.SMALL,
        model_id="openai/gpt-oss-20b",
        display_name="GPT-OSS 20B",
        input_price_per_m=0.17,
        output_price_per_m=0.36,
        tokens_per_second=1000,
        base_latency_ms=150,
        context_window=131_072,
        max_output_tokens=65_536,
        reasoning_effort="low",  # GPT-OSS accepts low / medium / high
        supported_reasoning_efforts=("low", "medium", "high"),
        hide_reasoning_params={"include_reasoning": False},
        reasoning_token_reserve=128,  # live calls used 3-7 reasoning tokens
        description="Fast, cheap model for simple questions and classification.",
    ),
    # ~800 ms for 300 tokens. Default for moderate queries and RAG answers.
    ModelTier.MEDIUM: ModelConfig(
        tier=ModelTier.MEDIUM,
        model_id="openai/gpt-oss-120b",
        display_name="GPT-OSS 120B",
        input_price_per_m=0.33,
        output_price_per_m=0.71,
        tokens_per_second=500,
        base_latency_ms=200,
        context_window=131_072,
        max_output_tokens=65_536,
        reasoning_effort="medium",
        recovery_reasoning_effort="low",
        supported_reasoning_efforts=("low", "medium", "high"),
        hide_reasoning_params={"include_reasoning": False},
        reasoning_token_reserve=384,  # live calls used 33-266 reasoning tokens
        description="Balanced model for moderate reasoning and grounded (RAG) answers.",
    ),
    # ~920 ms for 300 tokens. Most expensive: hard or high-risk queries only.
    # NOTE: listed by Groq as a *preview* model, so it can be withdrawn at
    # short notice. If that happens, change model_id and the prices here.
    ModelTier.LARGE: ModelConfig(
        tier=ModelTier.LARGE,
        model_id="qwen/qwen3.8-27b",
        display_name="Qwen 3.8 27B",
        input_price_per_m=0.80,
        output_price_per_m=4.00,
        tokens_per_second=450,
        base_latency_ms=250,
        context_window=131_072,
        max_output_tokens=16_384,
        # Qwen accepts none / default / low / medium / high. Note that "default"
        # produces no reasoning tokens on Groq, so the level is set explicitly.
        reasoning_effort="medium",
        recovery_reasoning_effort="low",
        supported_reasoning_efforts=("none", "default", "low", "medium", "high"),
        hide_reasoning_params={"reasoning_format": "hidden"},
        reasoning_token_reserve=640,  # live calls used 21-560 reasoning tokens
        # On 4 Dec 2026 Groq rejected a request to this model on our free-plan
        # account with "output tokens per minute: Limit 1000, Requested 1024".
        # Until the account limit is confirmed or raised, never ask for more
        # than that in one call. Change with OUTPUT_CAP_LARGE in .env.
        request_output_cap=1000,
        description="Strongest tier, reserved for complex or high-risk queries.",
    ),
}


# --------------------------------------------------------------------------- #
# Tunable settings (grouped by concern)
# --------------------------------------------------------------------------- #


class BudgetSettings(BaseModel):
    """Default spending limits for one query. A request can override them."""

    max_cost_usd: float = Field(default=0.01, gt=0)
    max_latency_ms: float = Field(default=8_000, gt=0)
    #: Generous, because the models' hidden reasoning also counts as tokens.
    max_total_tokens: int = Field(default=16_000, gt=0)
    #: How many times the router may retry on a stronger route.
    max_escalations: int = Field(default=2, ge=0)


class ComplexityThresholds(BaseModel):
    """Cut-offs that turn a 0-1 complexity score into a level."""

    #: score <= simple_max            -> SIMPLE
    simple_max: float = Field(default=0.35, ge=0, le=1)
    #: simple_max < score <= moderate_max -> MODERATE, above that -> COMPLEX
    moderate_max: float = Field(default=0.70, ge=0, le=1)


class EstimatorSettings(BaseModel):
    """Settings for the complexity estimator."""

    #: When the rule-based score lands close to a complexity cut-off, ask the
    #: small model to classify the query. Only uncertain queries pay for this.
    use_llm_tiebreak: bool = True
    #: Also ask at the simple/moderate cut-off. Off by default: there the
    #: call costs about as much as simply trying the small model, whose weak
    #: answers the confidence check catches anyway. At the moderate/complex
    #: cut-off a wrong level costs a large-model call, so the question is
    #: still asked there.
    tiebreak_at_lower_cutoff: bool = False
    #: "Close" means within this distance of a cut-off.
    uncertainty_margin: float = Field(default=0.07, ge=0, le=0.5)
    #: Look in the knowledge base (local, free) to decide if retrieval helps.
    use_retrieval_probe: bool = True
    #: Besides keyword groups, classify the query's meaning against example
    #: requests (local embedding, no model call). See app/core/risk.py.
    semantic_risk: bool = True
    #: The request is high risk when the classifier gives it at least this
    #: probability of asking for advice to act on, or when it is at least
    #: this much closer (cosine similarity) to a high-risk example than to
    #: any example that is not high risk.
    risk_high_probability: float = Field(default=0.50, ge=0, le=1)
    risk_high_margin: float = Field(default=0.05, ge=-1, le=1)
    #: The probability alone does not make a request high risk when it is
    #: this much closer to an example that is not high risk (a near copy of
    #: a known harmless request). It is then "not sure" instead.
    risk_probability_min_margin: float = Field(default=-0.25, ge=-1, le=1)
    #: Not high by those cut-offs, but at or above one of these: the local
    #: check is not sure. The request is then at least medium risk, and ...
    risk_unclear_probability: float = Field(default=0.35, ge=0, le=1)
    risk_unclear_margin: float = Field(default=0.0, ge=-1, le=1)
    #: ... the small model is asked once whether it is high risk (the same
    #: bounded call as the complexity tie-break, never a second one).
    risk_llm_check: bool = True


class ConfidenceThresholds(BaseModel):
    """How confident an answer must be before the router stops."""

    #: Normal queries: accept the answer at or above this confidence.
    accept: float = Field(default=0.75, ge=0, le=1)
    #: High-risk queries need a higher bar.
    accept_high_risk: float = Field(default=0.85, ge=0, le=1)
    #: A verifier that is not mandatory runs only when the answer does not
    #: already clear the bar, by ``verifier_skip_margin``, on its other
    #: signals. A mandatory verifier (high-risk query, or a retry after an
    #: answer that was not trusted) always runs. False = always verify.
    adaptive_verification: bool = True
    verifier_skip_margin: float = Field(default=0.05, ge=0, le=0.25)
    #: ... and only when the retrieved passages back the answer at least this
    #: strongly (its words and its numbers appear in them). A model's own
    #: confidence is never enough on its own: an answer written from the
    #: model's memory, or one whose figures are not in the passages (a
    #: calculation, for example), is always verified.
    verifier_skip_grounding: float = Field(default=0.8, ge=0, le=1)


class GenerationSettings(BaseModel):
    """Default parameters for LLM calls."""

    #: Groq recommends 0.5-0.7 for its reasoning models.
    temperature: float = Field(default=0.5, ge=0, le=2)
    max_output_tokens: int = Field(default=1024, gt=0)
    #: Longest wait for one API response.
    request_timeout_s: float = Field(default=30.0, gt=0)
    #: How many times the Groq SDK retries a rate limit (HTTP 429), a timeout
    #: or a server error before the call is reported as failed. It waits
    #: between tries (up to 60 s when Groq says how long). Kept small on
    #: purpose: failed tries cost nothing, but they do take time.
    max_retries: int = Field(default=2, ge=0, le=5)
    #: Output allowance for a verifier call (its verdict plus its hidden
    #: reasoning). A live verifier call used 263 tokens, 219 of them
    #: reasoning; a verdict that is cut off has no score. Capped by the
    #: verifier model's own output cap. Override with VERIFIER_MAX_OUTPUT_TOKENS.
    verifier_max_output_tokens: int = Field(default=1024, gt=0)
    #: Smallest output allowance worth sending a request for (on top of the
    #: model's reasoning reserve). Below this the budget cannot pay for a
    #: useful reply, so the call is not made.
    min_output_tokens: int = Field(default=256, gt=0)
    #: When a reply holds no text because the model spent its whole output
    #: allowance on hidden reasoning, send the same request to the same
    #: model once more with that model's ``recovery_reasoning_effort``. One
    #: retry at most, checked against the cost budget first, and recorded on
    #: the result. False = no retry.
    reasoning_recovery: bool = True
    #: When an answer is cut off at an output limit that cannot be raised
    #: (the model's cap, with no stronger model that accepts more), ask the
    #: same model once more for a shorter answer, with its lower reasoning
    #: effort where it has one. One retry at most, checked against the cost
    #: budget first, and recorded on the result. False = no retry.
    truncation_recovery: bool = True


class RAGSettings(BaseModel):
    """Settings for the ChromaDB-backed retriever."""

    docs_dir: Path = DATA_DIR / "sample_docs"
    persist_dir: Path = DATA_DIR / "chroma"
    #: "_v2": chunks are now cut per section. The fixed-size chunks used for
    #: the V1 benchmark stay on disk in the "neuroroute_docs" collection.
    collection_name: str = "neuroroute_docs_v2"
    top_k: int = Field(default=4, gt=0)
    #: Chunk size and overlap, in characters.
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    #: Chunk Markdown files one section (heading) at a time instead of every
    #: ``chunk_size`` characters. Off = the original fixed-size chunks.
    section_chunks: bool = True
    #: Start every section chunk with the document title.
    title_prefix: bool = True
    #: Minimum relevance for a passage to be used. Relevance is the cosine
    #: similarity (0-1, higher = closer) between the question and the passage
    #: embeddings. Passages below it are never put into a prompt, and a
    #: question whose best passage is below it is answered without retrieval.
    #: Measured on the sample documents (4 Dec 2026): questions the documents
    #: answer scored 0.51-0.77 for all of their top 4 passages; unrelated
    #: questions scored 0.24 or less. Override with RAG_MIN_RELEVANCE.
    min_relevance: float = Field(default=0.35, ge=0, le=1)
    #: Hybrid retrieval: rank passages by relevance plus a keyword bonus, so a
    #: passage holding the exact words asked for is not crowded out by
    #: passages that are merely on the same subject. The relevance cut-off
    #: above still applies to every passage. Off = rank by relevance alone.
    hybrid: bool = True
    #: Largest keyword bonus, added to the 0-1 relevance for ranking only
    #: (a passage that contains every query word gets all of it). Chosen on
    #: a development set of questions, see tests/test_retrieval_quality.py.
    keyword_weight: float = Field(default=0.3, ge=0, le=1)
    #: How many of the semantically closest chunks are considered for ranking.
    candidate_pool: int = Field(default=12, gt=0)
    #: How many passages the retry reads after an answer said the documents
    #: do not hold the information (a wider look before giving up).
    wide_top_k: int = Field(default=8, gt=0)
    #: Names the knowledge base is about. A question that mentions one
    #: depends on the documents: if nothing relevant is found, the answer
    #: must say so instead of inventing facts about that subject.
    subject_terms: List[str] = Field(default_factory=lambda: ["acme cloud", "acme"])
    #: Folder for the embedding model file (about 80 MB). ``None`` = ChromaDB's
    #: default, ~/.cache/chroma. A server whose home folder is not kept between
    #: build and run (Render) sets EMBEDDING_MODEL_DIR inside the project.
    embedding_model_dir: Optional[Path] = None


class UploadSettings(BaseModel):
    """Limits for documents a user uploads (the "custom" knowledge base).

    The limits keep one session's indexing short on a small server: every
    passage is embedded on the CPU when the file is added.
    """

    #: File types accepted, by extension.
    extensions: Tuple[str, ...] = (".pdf", ".txt", ".md")
    #: Largest file, in megabytes. Override with UPLOAD_MAX_FILE_MB.
    max_file_mb: float = Field(default=5.0, gt=0)
    #: Most documents one session may hold. Override with UPLOAD_MAX_DOCUMENTS.
    max_documents: int = Field(default=5, gt=0)
    #: Most pages read from one PDF.
    max_pages: int = Field(default=200, gt=0)
    #: Most passages one document may be cut into.
    max_chunks_per_document: int = Field(default=400, gt=0)
    #: A session's uploads are deleted when it has been idle this long.
    session_ttl_hours: float = Field(default=24.0, gt=0)
    #: Each session's uploads are kept in their own collection, named with
    #: this prefix and a hash of the session ID.
    collection_prefix: str = "nr_upload_"

    @property
    def max_file_bytes(self) -> int:
        return int(self.max_file_mb * 1024 * 1024)


class FeedbackSettings(BaseModel):
    """Feedback-driven optimization: learning from what earlier queries cost.

    Off by default, so that a benchmark run is reproducible: with it off, no
    observation is recorded and no routing decision is touched. With it on,
    the router records how each route performed (numbers only, never text)
    and makes small, bounded changes to later decisions. See
    ``app/tracking/feedback.py``.
    """

    #: Master switch. A request can override it (``feedback_optimization``).
    enabled: bool = False

    # --- Evidence ---
    #: Recent observations of a starting model needed before it is compared.
    min_samples: int = Field(default=8, ge=1)
    #: Most recent observations used per kind of query and starting model.
    #: Short on purpose: a long window is slow to notice that a model changed.
    window: int = Field(default=12, ge=1)
    #: Observations older than this are ignored (seconds). An adjustment
    #: therefore expires when its evidence is no longer fresh.
    max_age_s: float = Field(default=1800.0, gt=0)

    # --- Choosing the starting model ---
    #: A weaker starting model needs at least this acceptance rate on its
    #: *first attempts* (an answer accepted only after an escalation came from
    #: a stronger model). The conservative end of the estimate is used, so a
    #: few lucky answers are not enough.
    min_accept_rate: float = Field(default=0.7, ge=0, le=1)
    #: Start one model higher when at least this share of recent first
    #: attempts was escalated (conservative end of the estimate; with the
    #: default window that means 7 of the last 12, or 5 of the first 8).
    escalation_trigger: float = Field(default=0.4, ge=0, le=1)
    #: A starting model whose queries end with no answer more often than this
    #: is never preferred.
    max_failure_rate: float = Field(default=0.1, ge=0, le=1)
    #: A different starting model must be at least this much better on the
    #: combined cost and latency score before it replaces the rule-based one...
    min_improvement: float = Field(default=0.15, ge=0, lt=1)
    #: ...and stays preferred while it is at least this much better.
    keep_improvement: float = Field(default=0.05, ge=0, lt=1)
    #: Weight of cost in the score; latency gets the rest.
    cost_weight: float = Field(default=0.5, ge=0, le=1)
    #: While a preference is active, every n-th query of that kind still takes
    #: the rule-based route, so its record stays current. 0 = never.
    recheck_every: int = Field(default=5, ge=0)
    #: Once this many re-checks exist since a preference began, the rule-based
    #: route is judged on them alone. If they no longer support the
    #: preference it ends, and the older record of the rule-based route is
    #: retired. Leaving the rule-based route takes ``min_samples``
    #: observations; returning to it takes only this many.
    recheck_min_samples: int = Field(default=3, ge=1)
    #: Only the most recent re-checks are used to judge a running preference
    #: (never fewer than ``recheck_min_samples``). Re-checks made while the
    #: condition that created the preference still held would otherwise keep
    #: it alive long after the rule-based model recovered. With 4, one
    #: dissenting re-check does not end a preference; two recent ones can.
    recheck_window: int = Field(default=4, ge=1)
    #: Opt-in exploration: every n-th low-risk query of a kind tries the next
    #: cheaper model once the rule-based one has a good record. 0 = never,
    #: which keeps the rule-based route whenever evidence is missing.
    explore_every: int = Field(default=0, ge=0)
    #: Verified answers (marked correct or wrong by a person) can veto a
    #: weaker starting model once this many exist for it...
    min_verified_samples: int = Field(default=3, ge=1)
    #: ...and fewer than this share of them were correct.
    min_verified_accuracy: float = Field(default=0.8, ge=0, le=1)

    # --- Model health ---
    #: Recoverable failures in a row that put a model aside for a while.
    failure_threshold: int = Field(default=3, ge=1)
    #: Failures count towards the threshold for this long (seconds).
    failure_window_s: float = Field(default=120.0, gt=0)
    #: How long a failing model is put aside (seconds). Doubles each time a
    #: model fails again straight after its pause, up to ``max_cooldown_s``.
    cooldown_s: float = Field(default=60.0, gt=0)
    max_cooldown_s: float = Field(default=600.0, gt=0)
    #: Successful calls needed before a model's measured speed corrects the
    #: planner's latency estimate.
    latency_min_samples: int = Field(default=5, ge=1)
    latency_window: int = Field(default=20, ge=1)
    #: Speed measurements older than this are dropped (seconds). Shorter than
    #: ``max_age_s`` so that a model which is no longer called (because it
    #: was slow) is tried again soon and measured afresh.
    latency_max_age_s: float = Field(default=300.0, gt=0)
    #: Measured speed within this share of the estimate changes nothing.
    latency_deadband: float = Field(default=0.25, ge=0)
    #: The correction is limited to between 1/x and x times the estimate.
    latency_scale_max: float = Field(default=4.0, ge=1)

    # --- Housekeeping ---
    #: Sessions whose own history is kept (oldest dropped first).
    max_sessions: int = Field(default=200, ge=1)
    #: Policy-change events kept for display (oldest dropped first).
    event_log_size: int = Field(default=200, ge=1)
    #: Optional file the shared history is saved to. ``None`` = memory only.
    state_file: Optional[Path] = None


class UsageSettings(BaseModel):
    """Limits on live model use, for a public demo (see ``app/components/usage.py``).

    Every model call the router makes for a query is counted, not only the
    query: the estimator's tie-break, each answer, a retry, the verifier and
    the fixed-pipeline comparison, with the tokens they used. 0 = no limit.
    Daily totals restart at midnight UTC and when the server restarts.
    """

    #: False = no live model calls at all; recorded results stay available.
    live_inference: bool = True
    session_max_queries: int = Field(default=15, ge=0)
    session_max_model_calls: int = Field(default=60, ge=0)
    session_max_tokens: int = Field(default=60_000, ge=0)
    daily_max_queries: int = Field(default=300, ge=0)
    daily_max_model_calls: int = Field(default=900, ge=0)
    daily_max_tokens: int = Field(default=400_000, ge=0)
    #: Live queries allowed to run at the same time, across all sessions.
    max_concurrent: int = Field(default=2, ge=0)
    #: Pause after the provider reports a rate limit (at least this long).
    rate_limit_pause_s: float = Field(default=60.0, gt=0)
    #: Pause after the provider reports a used-up daily quota.
    quota_pause_s: float = Field(default=3600.0, gt=0)
    #: Show controls that affect every visitor (reset the shared optimization
    #: history, run the live quick-check benchmark). Off unless ADMIN_CONTROLS=1.
    admin_controls: bool = False


class BaselineSettings(BaseModel):
    """The fixed pipeline NeuroRoute must beat.

    The baseline sends *every* query down the same expensive path:
    retrieval + the large model. NeuroRoute's "measurable improvement" is
    reported against this.
    """

    name: str = "fixed-rag-large"
    tier: ModelTier = ModelTier.LARGE
    use_retrieval: bool = True
    use_verifier: bool = False


class ServerSettings(BaseModel):
    """Where the API and dashboard listen."""

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    dashboard_port: int = 8501

    @property
    def api_url(self) -> str:
        return f"http://{self.api_host}:{self.api_port}"


class Settings(BaseModel):
    """All configuration in one object. Get it with :func:`get_settings`."""

    # --- Secrets (from .env) ---
    # SecretStr prints as '**********', so a key cannot leak through a log line,
    # an error message or a printed Settings object.
    groq_api_key: Optional[SecretStr] = None
    openai_api_key: Optional[SecretStr] = None  # optional fallback provider

    # --- Model tiers ---
    models: Dict[ModelTier, ModelConfig] = Field(default_factory=lambda: dict(MODEL_REGISTRY))

    # --- Tunables ---
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    complexity: ComplexityThresholds = Field(default_factory=ComplexityThresholds)
    estimator: EstimatorSettings = Field(default_factory=EstimatorSettings)
    confidence: ConfidenceThresholds = Field(default_factory=ConfidenceThresholds)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    uploads: UploadSettings = Field(default_factory=UploadSettings)
    feedback: FeedbackSettings = Field(default_factory=FeedbackSettings)
    usage: UsageSettings = Field(default_factory=UsageSettings)
    baseline: BaselineSettings = Field(default_factory=BaselineSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    def get_model(self, tier: ModelTier) -> ModelConfig:
        """Return the model configured for a tier."""
        return self.models[tier]

    def output_cap(self, tier: ModelTier) -> int:
        """The most output tokens one request to this tier may ask for."""
        return self.models[tier].output_cap

    def previous_tier(self, tier: ModelTier) -> Optional[ModelTier]:
        """Return the next cheaper tier, or ``None`` if already at the bottom."""
        index = TIER_ORDER.index(tier)
        return TIER_ORDER[index - 1] if index > 0 else None

    def next_tier(self, tier: ModelTier) -> Optional[ModelTier]:
        """Return the next stronger tier, or ``None`` if already at the top."""
        index = TIER_ORDER.index(tier)
        if index + 1 < len(TIER_ORDER):
            return TIER_ORDER[index + 1]
        return None

    @property
    def has_groq_key(self) -> bool:
        return self.groq_api_key is not None and bool(self.groq_api_key.get_secret_value())


def _clean(value: Optional[str]) -> Optional[SecretStr]:
    """Wrap a key from the environment. Empty or blank values mean "not set"."""
    if value is None:
        return None
    value = value.strip().strip('"').strip("'")
    return SecretStr(value) if value else None


def _env_int(name: str) -> Optional[int]:
    """Read a whole number of zero or more from the environment, or ``None``."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _env_float(name: str) -> Optional[float]:
    """Read a number from the environment, or ``None``."""
    raw = (os.getenv(name) or "").strip()
    try:
        return float(raw)
    except ValueError:
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once and reuse them everywhere.

    Reads ``.env`` from the project root, then builds the Settings object.
    Call ``get_settings.cache_clear()`` in tests to force a reload.
    """
    load_dotenv(PROJECT_ROOT / ".env")

    server = ServerSettings(
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8000")),
        dashboard_port=int(os.getenv("DASHBOARD_PORT", "8501")),
    )
    # Optional tuning from .env. A missing or unreadable value keeps the default.
    models = dict(MODEL_REGISTRY)
    for tier in TIER_ORDER:
        cap = _env_int(f"OUTPUT_CAP_{tier.value.upper()}")
        if cap is not None:
            # 0 removes the cap; any other value replaces it.
            models[tier] = models[tier].model_copy(
                update={"request_output_cap": cap if cap > 0 else None}
            )
    generation = GenerationSettings()
    verifier_tokens = _env_int("VERIFIER_MAX_OUTPUT_TOKENS")
    if verifier_tokens:
        generation = generation.model_copy(update={"verifier_max_output_tokens": verifier_tokens})
    rag = RAGSettings()
    min_relevance = _env_float("RAG_MIN_RELEVANCE")
    if min_relevance is not None and 0.0 <= min_relevance <= 1.0:
        rag = rag.model_copy(update={"min_relevance": min_relevance})
    model_dir = (os.getenv("EMBEDDING_MODEL_DIR") or "").strip()
    if model_dir:
        path = Path(model_dir)
        rag = rag.model_copy(
            update={"embedding_model_dir": path if path.is_absolute() else PROJECT_ROOT / path}
        )
    uploads = UploadSettings()
    max_file_mb = _env_float("UPLOAD_MAX_FILE_MB")
    if max_file_mb is not None and max_file_mb > 0:
        uploads = uploads.model_copy(update={"max_file_mb": max_file_mb})
    max_documents = _env_int("UPLOAD_MAX_DOCUMENTS")
    if max_documents:
        uploads = uploads.model_copy(update={"max_documents": max_documents})

    feedback = FeedbackSettings()
    if (os.getenv("FEEDBACK_OPTIMIZATION") or "").strip().lower() in ("1", "true", "yes", "on"):
        feedback = feedback.model_copy(update={"enabled": True})
    explore_every = _env_int("FEEDBACK_EXPLORE_EVERY")
    if explore_every is not None:
        feedback = feedback.model_copy(update={"explore_every": explore_every})
    state_file = (os.getenv("FEEDBACK_STATE_FILE") or "").strip()
    if state_file:
        path = Path(state_file)
        feedback = feedback.model_copy(
            update={"state_file": path if path.is_absolute() else PROJECT_ROOT / path}
        )

    usage = UsageSettings()
    for field, name in _USAGE_ENV.items():
        value = _env_int(name)
        if value is not None:
            usage = usage.model_copy(update={field: value})
    if _env_flag("LIVE_INFERENCE") is False:
        usage = usage.model_copy(update={"live_inference": False})
    if _env_flag("ADMIN_CONTROLS"):
        usage = usage.model_copy(update={"admin_controls": True})

    return Settings(
        groq_api_key=_clean(os.getenv("GROQ_API_KEY")),
        openai_api_key=_clean(os.getenv("OPENAI_API_KEY")),
        models=models,
        generation=generation,
        rag=rag,
        uploads=uploads,
        feedback=feedback,
        usage=usage,
        server=server,
    )


#: UsageSettings field -> environment variable (whole numbers, 0 = no limit).
_USAGE_ENV: Dict[str, str] = {
    "session_max_queries": "LIVE_SESSION_MAX_QUERIES",
    "session_max_model_calls": "LIVE_SESSION_MAX_MODEL_CALLS",
    "session_max_tokens": "LIVE_SESSION_MAX_TOKENS",
    "daily_max_queries": "LIVE_DAILY_MAX_QUERIES",
    "daily_max_model_calls": "LIVE_DAILY_MAX_MODEL_CALLS",
    "daily_max_tokens": "LIVE_DAILY_MAX_TOKENS",
    "max_concurrent": "LIVE_MAX_CONCURRENT",
}


def _env_flag(name: str) -> Optional[bool]:
    """Read an on/off value from the environment; ``None`` when unset or unreadable."""
    raw = (os.getenv(name) or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None
