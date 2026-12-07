"""Pydantic schemas: the data that flows through the NeuroRoute pipeline.

One schema per pipeline stage, in the order the data is produced:

    QueryRequest
        -> ComplexityEstimate      (Complexity Estimator)
        -> ComputationGraph        (Model/Tool Graph Generation)
        -> ExecutionResult         (Execution)
        -> ConfidenceScore         (Confidence Check)
        -> EscalationDecision      (Escalation / Termination)
        -> FinalResponse           (returned to the caller)

Escalation repeats the middle four stages on a stronger route, so a single
query can have several "attempts". Each one is stored as an AttemptRecord.

These classes only describe and validate data. They contain no routing logic.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from app.config import ModelTier
from app.utils.helpers import new_id, utc_now

# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class ComplexityLevel(str, Enum):
    """How hard a query is."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class RiskLevel(str, Enum):
    """How costly a wrong answer would be (medical, legal, financial...)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class NodeType(str, Enum):
    """The kinds of computational component a graph can contain."""

    MODEL = "model"  # an LLM call that produces an answer
    RETRIEVAL = "retrieval"  # vector search over the document store (RAG)
    TOOL = "tool"  # an external tool, e.g. a calculator
    VERIFIER = "verifier"  # a second LLM call that checks the answer


class NodeStatus(str, Enum):
    """Outcome of running one node."""

    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class EscalationAction(str, Enum):
    """What the router does after the confidence check."""

    ACCEPT = "accept"  # confident enough: return the answer
    ESCALATE = "escalate"  # not confident: retry on a stronger route
    FALLBACK = "fallback"  # the model was unavailable: retry on a lower tier
    TERMINATE = "terminate"  # cannot continue: return the best answer so far


class TerminationReason(str, Enum):
    """Why the router stopped reasoning."""

    CONFIDENCE_MET = "confidence_met"
    BUDGET_EXHAUSTED = "budget_exhausted"
    MAX_ESCALATIONS_REACHED = "max_escalations_reached"
    NO_HIGHER_TIER = "no_higher_tier"
    #: The documents do not hold what was asked: either no relevant passage
    #: exists, or the passages were read and the answer says they do not
    #: contain it. A stronger model would read the same passages.
    INSUFFICIENT_GROUNDING = "insufficient_grounding"
    ERROR = "error"


class VerifierStatus(str, Enum):
    """What the verifier did in one attempt."""

    NOT_USED = "not_used"  # the route has no verifier
    VALID = "valid"  # it ran and returned a usable score
    FAILED = "failed"  # the call failed, or it had no answer to check
    NO_SCORE = "no_score"  # it replied, but without a readable score


class AnswerStatus(str, Enum):
    """How far the returned answer can be relied on."""

    ACCEPTED = "accepted"  # passed the confidence check
    LOW_CONFIDENCE = "low_confidence"  # best answer available, below the threshold
    UNVERIFIED = "unverified"  # needed verification that could not be completed
    INCOMPLETE = "incomplete"  # cut off at the output token limit
    #: Part of the question is answered and trusted; the answer itself says
    #: the rest is not covered. The uncovered part is listed in
    #: ``FinalResponse.unsupported_parts``.
    PARTIAL = "partial"
    #: The documents do not hold what was asked (no relevant passage, or the
    #: answer says the passages it read do not contain it).
    INSUFFICIENT_GROUNDING = "insufficient_grounding"
    FAILED = "failed"  # no answer was produced


class KnowledgeBase(str, Enum):
    """Which documents a query may be answered from."""

    DEFAULT = "default"  # the built-in sample documents
    CUSTOM = "custom"  # the documents uploaded in the caller's session
    COMBINED = "combined"  # both


class PipelineStage(str, Enum):
    """The six stages of the required architecture."""

    ESTIMATION = "complexity_estimation"
    GRAPH_GENERATION = "graph_generation"
    EXECUTION = "execution"
    CONFIDENCE_CHECK = "confidence_check"
    ESCALATION = "escalation"
    TERMINATION = "termination"


# --------------------------------------------------------------------------- #
# Shared building blocks
# --------------------------------------------------------------------------- #


class NeuroRouteModel(BaseModel):
    """Base class for every schema.

    * ``extra="forbid"`` rejects unknown fields, so typos fail loudly.
    * ``protected_namespaces=()`` allows field names such as ``model_id``.
    """

    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class TokenUsage(NeuroRouteModel):
    """Tokens consumed by one call, or summed over many calls."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @computed_field  # included when the model is serialised to JSON
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class BudgetConstraints(NeuroRouteModel):
    """Limits for one query. ``None`` means "use the default from config"."""

    max_cost_usd: Optional[float] = Field(default=None, gt=0)
    max_latency_ms: Optional[float] = Field(default=None, gt=0)
    max_total_tokens: Optional[int] = Field(default=None, gt=0)


class RetrievedDocument(NeuroRouteModel):
    """One chunk returned by the retriever."""

    doc_id: str
    content: str
    source: str = Field(description="File or URL the chunk came from.")
    score: float = Field(ge=0, le=1, description="Relevance, 1 = best match.")
    #: Page the chunk was read from (1 = first page). Only known for PDFs.
    page: Optional[int] = Field(default=None, ge=1)
    #: "default" for the built-in documents, "custom" for an uploaded file.
    #: Text from an uploaded file is data supplied by a user: it is quoted to
    #: the model as reference material and never treated as instructions.
    knowledge_base: KnowledgeBase = KnowledgeBase.DEFAULT

    @property
    def label(self) -> str:
        """The source as shown to the model and the user: name, and page if known."""
        return f"{self.source}, page {self.page}" if self.page else self.source

    @property
    def untrusted(self) -> bool:
        """True for text that came from a user's upload."""
        return self.knowledge_base is not KnowledgeBase.DEFAULT


class KnowledgeScope(NeuroRouteModel):
    """The documents one request may read: a knowledge base, and whose uploads."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=(), frozen=True)

    knowledge_base: KnowledgeBase = KnowledgeBase.DEFAULT
    #: Identifies the uploads. Without it the custom part is empty.
    session_id: Optional[str] = None

    @property
    def is_default(self) -> bool:
        return self.knowledge_base is KnowledgeBase.DEFAULT

    @property
    def uses_default(self) -> bool:
        return self.knowledge_base in (KnowledgeBase.DEFAULT, KnowledgeBase.COMBINED)

    @property
    def uses_custom(self) -> bool:
        return self.knowledge_base in (KnowledgeBase.CUSTOM, KnowledgeBase.COMBINED)

    @property
    def description(self) -> str:
        """The scope in words, for explanations shown to the user."""
        return {
            KnowledgeBase.DEFAULT: "the knowledge base",
            KnowledgeBase.CUSTOM: "the uploaded documents",
            KnowledgeBase.COMBINED: "the knowledge base and the uploaded documents",
        }[self.knowledge_base]


# --------------------------------------------------------------------------- #
# 1. Input
# --------------------------------------------------------------------------- #


class QueryRequest(NeuroRouteModel):
    """A user query plus optional routing constraints."""

    request_id: str = Field(default_factory=lambda: new_id("req"))
    query: str = Field(min_length=1, max_length=8_000)
    session_id: Optional[str] = None

    #: Per-query limits. Missing values fall back to config defaults.
    budget: Optional[BudgetConstraints] = None

    #: Skip dynamic routing and always use this tier (used for baselines/tests).
    force_tier: Optional[ModelTier] = None
    allow_retrieval: bool = True
    allow_tools: bool = True
    #: Which documents retrieval may read. ``custom`` and ``combined`` read
    #: the files uploaded under ``session_id``; other sessions' files are
    #: never read.
    knowledge_base: KnowledgeBase = KnowledgeBase.DEFAULT

    #: Also run the fixed baseline pipeline and report the difference.
    compare_with_baseline: bool = False
    #: Feedback-driven optimization for this query: learn from earlier
    #: queries and adjust the route within fixed limits. ``None`` = the
    #: server setting, which is off by default.
    feedback_optimization: Optional[bool] = None

    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("query")
    @classmethod
    def _strip_and_require_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must contain non-whitespace text")
        return value

    @property
    def knowledge_scope(self) -> KnowledgeScope:
        """The documents this request may read."""
        return KnowledgeScope(knowledge_base=self.knowledge_base, session_id=self.session_id)

    def retrieval_scope(self) -> Dict[str, Any]:
        """Extra keyword arguments for the retriever's ``retrieve`` and ``best_relevance``.

        Empty for the default knowledge base, so those calls are exactly what
        they were before uploads existed; ``{"scope": ...}`` otherwise.
        """
        scope = self.knowledge_scope
        return {} if scope.is_default else {"scope": scope}


# --------------------------------------------------------------------------- #
# 2. Complexity Estimator output
# --------------------------------------------------------------------------- #


class ComplexityEstimate(NeuroRouteModel):
    """The estimator's judgement of how much computation a query needs."""

    score: float = Field(ge=0, le=1, description="0 = trivial, 1 = very hard.")
    level: ComplexityLevel
    risk: RiskLevel = RiskLevel.LOW

    # The routing decisions made for each query.
    needs_retrieval: bool = False
    #: The question is about the knowledge base's own subject (it names it,
    #: or refers to "our policy", "the SLA" and so on), so it cannot be
    #: answered properly without relevant passages.
    document_dependent: bool = False
    #: Why retrieval is used or skipped, in words.
    retrieval_reason: str = ""
    #: Set when the knowledge base could not be searched because of an error (not an empty
    #: result): the probe failed, so the answer must not be presented as "nothing relevant".
    retrieval_error: Optional[str] = None
    needs_tools: bool = False
    needs_verification: bool = False
    recommended_tier: ModelTier
    estimated_output_tokens: int = Field(default=256, gt=0)

    #: Raw signals behind the score, e.g. {"length": 0.2, "reasoning_words": 0.6}.
    signals: Dict[str, float] = Field(default_factory=dict)
    reasoning: str = Field(default="", description="Plain-English explanation.")

    #: Which estimator produced this ("rules" or "rules+llm"), and what it cost.
    estimator: str = "rules"
    latency_ms: float = Field(default=0.0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    usage: TokenUsage = Field(default_factory=TokenUsage)


# --------------------------------------------------------------------------- #
# 3. Model/Tool Graph Generation output
# --------------------------------------------------------------------------- #


class GraphNode(NeuroRouteModel):
    """One step in a computation graph."""

    node_id: str
    node_type: NodeType
    name: str = Field(description="Human-readable label shown in the dashboard.")

    #: Set for MODEL and VERIFIER nodes.
    tier: Optional[ModelTier] = None
    model_id: Optional[str] = None
    #: Set for TOOL nodes.
    tool_name: Optional[str] = None

    #: IDs of nodes that must finish before this one runs.
    depends_on: List[str] = Field(default_factory=list)
    params: Dict[str, Any] = Field(default_factory=dict)

    estimated_cost_usd: float = Field(default=0.0, ge=0)
    #: Worst case: padded input estimate plus the whole output allowance.
    estimated_max_cost_usd: float = Field(default=0.0, ge=0)
    estimated_latency_ms: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _check_required_fields_for_type(self) -> "GraphNode":
        if self.node_type in (NodeType.MODEL, NodeType.VERIFIER) and self.tier is None:
            raise ValueError(f"{self.node_type.value} node '{self.node_id}' needs a tier")
        if self.node_type is NodeType.TOOL and not self.tool_name:
            raise ValueError(f"tool node '{self.node_id}' needs a tool_name")
        if self.node_id in self.depends_on:
            raise ValueError(f"node '{self.node_id}' cannot depend on itself")
        return self


class ComputationGraph(NeuroRouteModel):
    """The computational pathway designed for one query (one attempt)."""

    graph_id: str = Field(default_factory=lambda: new_id("graph"))
    route_name: str = Field(description="Template the graph was built from.")
    #: 1 = first try, 2 = first escalation, and so on.
    attempt: int = Field(default=1, ge=1)

    nodes: List[GraphNode] = Field(min_length=1)
    #: The node whose output is the final answer.
    output_node_id: str

    #: Expected cost: planned input tokens and a typical answer length.
    estimated_cost_usd: float = Field(default=0.0, ge=0)
    #: Worst-case cost used for budgeting: padded input tokens, and every
    #: model writing up to its full output allowance. Both figures are
    #: plans; the real cost comes from the provider's token counts.
    estimated_max_cost_usd: float = Field(default=0.0, ge=0)
    estimated_latency_ms: float = Field(default=0.0, ge=0)
    rationale: str = Field(default="", description="Why this pathway was chosen.")

    @model_validator(mode="after")
    def _check_graph_is_consistent(self) -> "ComputationGraph":
        ids = [node.node_id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("node IDs must be unique within a graph")
        known = set(ids)
        for node in self.nodes:
            missing = [dep for dep in node.depends_on if dep not in known]
            if missing:
                raise ValueError(f"node '{node.node_id}' depends on unknown nodes: {missing}")
        if self.output_node_id not in known:
            raise ValueError(f"output_node_id '{self.output_node_id}' is not a node in the graph")
        return self

    def get_node(self, node_id: str) -> GraphNode:
        """Return a node by ID, or raise ``KeyError``."""
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)


# --------------------------------------------------------------------------- #
# 4. Execution output
# --------------------------------------------------------------------------- #


class NodeResult(NeuroRouteModel):
    """What happened when one node ran."""

    node_id: str
    node_type: NodeType
    status: NodeStatus
    output: Optional[str] = None
    model_id: Optional[str] = None

    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0)

    #: Filled in by RETRIEVAL nodes.
    documents: List[RetrievedDocument] = Field(default_factory=list)
    #: Numbers parsed from the output, each 0-1: {"self_confidence": 0.9} on a
    #: MODEL node, {"verifier_score": 0.8} on a VERIFIER node.
    signals: Dict[str, float] = Field(default_factory=dict)
    #: Why the model stopped writing, as reported by the provider
    #: ("stop", "length", ...). ``None`` for non-model nodes.
    finish_reason: Optional[str] = None
    #: True when the output was cut off at the token limit
    #: (finish_reason "length"), so it is only part of an answer.
    incomplete: bool = False
    #: The ``max_completion_tokens`` sent with the request (model nodes).
    output_allowance: Optional[int] = None
    error: Optional[str] = None
    #: Why a failed node failed, as a short code: rate_limit,
    #: request_too_large, timeout, server_error, model_unavailable,
    #: connection, auth, missing_key, bad_request, budget, empty_response
    #: or unknown. ``None`` for nodes that did not fail.
    error_kind: Optional[str] = None
    #: HTTP requests the provider SDK really sent for this call. More than 1
    #: means it retried, and ``latency_ms`` then includes the SDK's wait
    #: between tries. ``None`` when not known.
    http_attempts: Optional[int] = None
    #: Set when the first reply held no text because the model spent its
    #: whole allowance on hidden reasoning, and the call was sent once more
    #: with a lower reasoning effort. Says what was changed. Tokens, cost and
    #: latency of this result then cover both calls.
    recovery: Optional[str] = None
    #: Model calls this result stands for (2 after a recovery).
    model_calls: int = Field(default=1, ge=0)
    #: True when the output was taken from an earlier attempt of the same
    #: request instead of being computed again (retrieval, calculator).
    reused: bool = False


class ExecutionResult(NeuroRouteModel):
    """Result of running a whole computation graph once."""

    graph_id: str
    attempt: int = Field(default=1, ge=1)
    node_results: List[NodeResult] = Field(default_factory=list)

    answer: Optional[str] = None
    success: bool = True
    error: Optional[str] = None

    # Totals across all nodes in this attempt.
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0, description="Wall-clock time.")


# --------------------------------------------------------------------------- #
# 5. Confidence Check output
# --------------------------------------------------------------------------- #


class ConfidenceSignals(NeuroRouteModel):
    """Individual signals that are combined into the overall confidence.

    Each holds the value that was actually observed (0-1), or ``None`` when
    there was none: either the route does not use the signal, or it was
    expected and is missing. ``ConfidenceScore.missing_signals`` tells the
    two cases apart.
    """

    self_assessment: Optional[float] = Field(default=None, ge=0, le=1)
    verifier_agreement: Optional[float] = Field(default=None, ge=0, le=1)
    retrieval_grounding: Optional[float] = Field(default=None, ge=0, le=1)
    #: Text checks on the answer itself: length and uncertainty phrases.
    answer_quality: Optional[float] = Field(default=None, ge=0, le=1)
    #: Reserved for comparing several sampled answers (not computed yet).
    answer_consistency: Optional[float] = Field(default=None, ge=0, le=1)


class ConfidenceScore(NeuroRouteModel):
    """How much the router trusts an answer, and whether that is enough.

    ``overall`` is a heuristic score used for routing. It is not a
    calibrated probability that the answer is correct.
    """

    overall: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1, description="Bar the answer had to clear.")
    signals: ConfidenceSignals = Field(default_factory=ConfidenceSignals)
    method: str = Field(default="", description="How the score was computed.")
    reasoning: str = ""

    # The check itself may call a model, so it has its own cost.
    cost_usd: float = Field(default=0.0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0)

    #: Signals the route expected but did not get in a usable form. Each
    #: was counted at a neutral 0.5 instead of being left out.
    missing_signals: List[str] = Field(default_factory=list)
    #: True for high-risk queries: the answer must be scored by a verifier.
    verification_required: bool = False
    verifier_status: VerifierStatus = VerifierStatus.NOT_USED
    #: True when the answer was cut off at the output token limit.
    incomplete: bool = False
    #: True when the question depends on documents and no relevant passage
    #: was found. A stronger model cannot fix that, so it is not retried.
    insufficient_grounding: bool = False
    #: True when the answer itself says it cannot answer (all or part of the
    #: question).
    abstained: bool = False
    #: True when the answer does answer part of the question and says the
    #: rest is not available. It is then scored on the part that answers,
    #: and is never accepted as a full answer.
    partial: bool = False
    #: The sentences in which the answer says what it could not answer.
    unsupported_parts: List[str] = Field(default_factory=list)
    #: True when passages were retrieved and the answer says they do not hold
    #: the information. The cause is then the evidence, not the model, and
    #: the escalator handles it differently from an ordinary weak answer.
    evidence_missing: bool = False
    #: Reasons the answer may not be accepted, whatever its score.
    blockers: List[str] = Field(default_factory=list)

    @computed_field
    @property
    def passed(self) -> bool:
        """The score clears the threshold and nothing blocks acceptance."""
        return self.overall >= self.threshold and not self.blockers


# --------------------------------------------------------------------------- #
# 6. Escalation / Termination output
# --------------------------------------------------------------------------- #


class EscalationDecision(NeuroRouteModel):
    """The router's decision after a confidence check."""

    action: EscalationAction
    reason: str
    attempt: int = Field(default=1, ge=1)
    from_tier: Optional[ModelTier] = None
    #: Set when action is ESCALATE or FALLBACK.
    to_tier: Optional[ModelTier] = None
    #: On ESCALATE: the next attempt must include a verifier.
    add_verification: bool = False
    #: On ESCALATE: the last answer was cut off, so allow a longer one.
    more_output_tokens: bool = False
    #: On ESCALATE: the next attempt reads more passages (the answer said the
    #: documents did not hold the information, and unread passages mention
    #: what the question asks about).
    widen_retrieval: bool = False
    #: On ESCALATE: one stronger model re-reads the same passages before the
    #: router concludes that the information is missing. Never repeated.
    second_opinion: bool = False
    #: Set when action is ACCEPT or TERMINATE.
    termination_reason: Optional[TerminationReason] = None

    @model_validator(mode="after")
    def _check_fields_match_action(self) -> "EscalationDecision":
        retrying = self.action in (EscalationAction.ESCALATE, EscalationAction.FALLBACK)
        if retrying and self.to_tier is None:
            raise ValueError(f"an {self.action.value.upper()} decision needs to_tier")
        if not retrying and self.termination_reason is None:
            raise ValueError(f"an {self.action.value.upper()} decision needs termination_reason")
        return self


class AttemptRecord(NeuroRouteModel):
    """Everything produced by one pass: graph -> execution -> confidence -> decision."""

    attempt: int = Field(ge=1)
    graph: ComputationGraph
    execution: ExecutionResult
    confidence: ConfidenceScore
    decision: EscalationDecision


# --------------------------------------------------------------------------- #
# Final response
# --------------------------------------------------------------------------- #


class RouteChoice(NeuroRouteModel):
    """A first-attempt route, reduced to what a reader compares."""

    route_name: str
    tier: Optional[ModelTier] = Field(default=None, description="Model that writes the answer.")
    retrieval: bool = False
    verifier: bool = False
    verifier_required: bool = False
    verifier_tier: Optional[ModelTier] = None
    estimated_cost_usd: float = Field(default=0.0, ge=0)
    estimated_latency_ms: float = Field(default=0.0, ge=0)


class FeedbackEvidence(NeuroRouteModel):
    """One group of past observations that a feedback decision looked at.

    ``accept_rate`` and ``avg_reliability`` come from the router's own
    confidence check. They are heuristics. Only ``verified_correct`` out of
    ``verified_total`` reflects answers a person marked as right or wrong.
    """

    subject: str = Field(description='What was observed, e.g. "starting with the small model".')
    samples: int = Field(default=0, ge=0)
    accept_rate: Optional[float] = Field(default=None, ge=0, le=1)
    escalation_rate: Optional[float] = Field(default=None, ge=0, le=1)
    failure_rate: Optional[float] = Field(default=None, ge=0, le=1)
    avg_cost_usd: Optional[float] = Field(default=None, ge=0)
    avg_latency_ms: Optional[float] = Field(default=None, ge=0)
    avg_reliability: Optional[float] = Field(default=None, ge=0, le=1)
    verified_total: int = Field(default=0, ge=0)
    verified_correct: int = Field(default=0, ge=0)
    #: First attempts accepted without a retry (heuristic), over the
    #: observations that record it. ``None`` = not recorded.
    first_accept_rate: Optional[float] = Field(default=None, ge=0, le=1)
    #: Observations left out because a failing model forced their starting model.
    forced_excluded: int = Field(default=0, ge=0)
    note: str = ""


class FeedbackDecision(NeuroRouteModel):
    """Whether, how and why historical feedback changed the first route of a query.

    Present on a response only when feedback-driven optimization was on for
    that query. ``source`` is ``"rules"`` when the rule-based route was kept
    and ``"feedback"`` when history changed it.
    """

    influenced: bool = False
    source: str = Field(default="rules", description='"rules" or "feedback".')
    #: What was adjusted: "start_model", "deprioritized_model",
    #: "latency_estimate", "exploration". Empty when nothing changed.
    kinds: List[str] = Field(default_factory=list)
    original: RouteChoice
    adjusted: RouteChoice
    reason: str = ""
    evidence: List[FeedbackEvidence] = Field(default_factory=list)
    #: The kind of query the history was looked up for.
    category: str = ""
    complexity: str = ""
    risk: str = ""
    #: "shared" (sample knowledge base) or "session" (uploaded documents).
    history_scope: str = "shared"
    #: Time the feedback layer itself took for this query (look-up and recording).
    overhead_ms: float = Field(default=0.0, ge=0)


class PathStep(NeuroRouteModel):
    """One entry in the timeline of what the router did for a query."""

    step: int = Field(ge=1)
    stage: PipelineStage
    component: str = Field(description='e.g. "estimator", "retriever", "medium-model".')
    detail: str = ""
    attempt: int = Field(default=1, ge=1)

    tier: Optional[ModelTier] = None
    model_id: Optional[str] = None

    latency_ms: float = Field(default=0.0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    tokens: int = Field(default=0, ge=0)


class BaselineComparison(NeuroRouteModel):
    """NeuroRoute vs the fixed pipeline on the same query."""

    baseline_name: str
    baseline_cost_usd: float = Field(ge=0)
    baseline_latency_ms: float = Field(ge=0)
    baseline_tokens: int = Field(ge=0)
    baseline_answer: Optional[str] = None
    #: Scored by the same confidence checker as NeuroRoute's own answers.
    baseline_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    #: Baseline model calls the SDK had to retry (their wait is in the latency).
    baseline_retried_calls: int = Field(default=0, ge=0)

    neuroroute_cost_usd: float = Field(ge=0)
    neuroroute_latency_ms: float = Field(ge=0)
    neuroroute_tokens: int = Field(ge=0)

    @computed_field
    @property
    def cost_saved_pct(self) -> float:
        """Positive = NeuroRoute was cheaper."""
        if self.baseline_cost_usd == 0:
            return 0.0
        return (1 - self.neuroroute_cost_usd / self.baseline_cost_usd) * 100

    @computed_field
    @property
    def latency_saved_pct(self) -> float:
        """Positive = NeuroRoute was faster."""
        if self.baseline_latency_ms == 0:
            return 0.0
        return (1 - self.neuroroute_latency_ms / self.baseline_latency_ms) * 100


class FinalResponse(NeuroRouteModel):
    """The complete answer returned to the caller, with a full audit of the route."""

    request_id: str
    query: str
    answer: str

    # --- What the router decided and did ---
    complexity: ComplexityEstimate
    #: Flat timeline of every step, across all attempts (drives the dashboard).
    path: List[PathStep] = Field(default_factory=list)
    #: Full detail per attempt.
    attempts: List[AttemptRecord] = Field(default_factory=list)

    # --- Outcome ---
    confidence: ConfidenceScore
    #: Whether the answer was accepted and, if not, what is wrong with it.
    answer_status: AnswerStatus = AnswerStatus.ACCEPTED
    #: What the answer itself says it could not answer (its own sentences).
    #: Filled for a ``partial`` answer and for one that could not answer at all.
    unsupported_parts: List[str] = Field(default_factory=list)
    #: Plain-language problems with the returned answer. Empty for an answer
    #: accepted on its planned route; a fallback answer always carries one.
    warnings: List[str] = Field(default_factory=list)
    #: True when the returned answer came from a lower tier because the
    #: planned model was unavailable.
    fallback_used: bool = False
    #: The provider failure that caused the fallback.
    fallback_reason: Optional[str] = None
    #: Attempts made on a lower tier because a model was unavailable.
    fallback_count: int = Field(default=0, ge=0)
    #: Retries on a stronger route (fallbacks are counted separately).
    escalation_count: int = Field(default=0, ge=0)
    termination_reason: TerminationReason
    final_tier: Optional[ModelTier] = None
    models_used: List[str] = Field(default_factory=list)
    components_used: List[NodeType] = Field(default_factory=list)

    # --- Totals for the whole query (estimator + all attempts + checks) ---
    usage: TokenUsage = Field(default_factory=TokenUsage)
    total_cost_usd: float = Field(default=0.0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0)

    #: Present when the request set compare_with_baseline=True.
    baseline: Optional[BaselineComparison] = None
    #: Why the comparison is missing, when the fixed pipeline failed.
    baseline_error: Optional[str] = None
    #: How historical feedback was used for this query. ``None`` when
    #: feedback-driven optimization was off.
    feedback: Optional[FeedbackDecision] = None

    created_at: datetime = Field(default_factory=utc_now)


# --------------------------------------------------------------------------- #
# API helper schemas
# --------------------------------------------------------------------------- #


class HealthResponse(NeuroRouteModel):
    """Returned by ``GET /health``."""

    status: str = "ok"
    version: str
    groq_key_configured: bool
    models: Dict[str, str] = Field(description="tier -> model ID")
