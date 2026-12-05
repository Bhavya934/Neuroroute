"""Stage 2 - Model/Tool Graph Generation.

Designs the computational pathway for one attempt at a query. The steps:

1. **Start from a template.** Each complexity level has a default route:
   simple -> small model; moderate -> retrieval + medium model;
   complex -> retrieval + large model + verifier.
2. **Adapt it to the query.** Drop retrieval when the knowledge base has
   nothing relevant (or add it when it does), add a tool when one applies,
   raise the model for high-risk queries.
3. **Apply escalation.** On a retry, the graph is at least as strong as the
   tier the escalator asked for, and includes a verifier.
4. **Avoid unavailable models.** A tier that failed earlier in this request
   (rate limit, outage) is not planned again.
5. **Fit the budget.** The *worst-case* cost of the plan (padded input plus
   every output allowance, see ``budgeting.py``) must fit the cost budget
   that is left. If it does not: shorten the answer allowance, then remove an
   optional verifier, then step the model down. A verifier that is mandatory
   (high risk, or requested by the escalator) is never removed to save money.
   Latency and token budgets are *soft*: they are planned against expected
   values and can be exceeded by a slow or wordy reply.
6. **Build the graph.** Nodes with dependencies, each carrying an estimated
   cost and latency.

Optionally, **historical feedback** (``FeedbackHints``, produced by
``app.tracking.feedback``) adjusts the first attempt: a different starting
model, models to avoid because they have been failing, and latency estimates
corrected by measured speed. The hints are applied before steps 4 and 5, so
the budget rules and the mandatory verifier apply to an adjusted plan exactly
as they do to a rule-based one. Every note a hint adds starts with
"feedback-driven:". Without hints the generator is purely rule-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.config import TIER_ORDER, ModelTier, Settings, get_settings, tier_rank
from app.core.budgeting import (
    INPUT_TOKEN_MARGIN,
    VERIFIER_MIN_OUTPUT_TOKENS,
    affordable_output_tokens,
    max_call_cost,
)
from app.models.routes import DEFAULT_ROUTE_BY_LEVEL, ROUTE_TEMPLATES, RouteTemplate
from app.models.schemas import (
    BudgetConstraints,
    ComplexityEstimate,
    ComputationGraph,
    GraphNode,
    NodeType,
    QueryRequest,
    RiskLevel,
)
from app.utils.helpers import estimate_tokens

#: Node IDs. One graph has at most one node of each kind.
RETRIEVE_NODE = "retrieve"
TOOL_NODE = "tool"
ANSWER_NODE = "answer"
VERIFY_NODE = "verify"

#: Planning estimates (real values are measured when the graph runs).
_RETRIEVAL_LATENCY_MS = 200.0  # local embedding + vector search
_PROMPT_OVERHEAD_TOKENS = 150  # instructions wrapped around the question
_VERIFIER_OUTPUT_TOKENS = 300  # typical verdict plus the verifier's own reasoning
_DEFAULT_OUTPUT_TOKENS = 400  # used when no estimate is available (baseline)
#: Room for hidden reasoning tokens on top of the visible answer.
_OUTPUT_HEADROOM = 3
_MIN_OUTPUT_TOKENS = 1024


@dataclass
class FeedbackHints:
    """Adjustments suggested by historical feedback for one query.

    Produced by ``app.tracking.feedback.FeedbackOptimizer``; this module only
    applies them. An empty object changes nothing.
    """

    #: Start the first attempt with this model instead of the rule-based one.
    start_tier: Optional[ModelTier] = None
    start_reason: str = ""
    #: Models set aside because they have been failing, with the reason.
    deprioritized: Dict[ModelTier, str] = field(default_factory=dict)
    #: Measured speed against the planning estimate (2.0 = twice as slow).
    latency_scale: Dict[ModelTier, float] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return self.start_tier is None and not self.deprioritized and not self.latency_scale


@dataclass
class _Plan:
    """The generator's working decision before it becomes a graph."""

    tier: ModelTier
    use_retrieval: bool = False
    use_tool: bool = False
    tool_name: Optional[str] = None
    use_verifier: bool = False
    #: The verifier is mandatory (high risk or escalation): never removed for budget.
    verifier_required: bool = False
    #: The answer must come from the documents (see the estimator).
    document_dependent: bool = False
    #: Output-token allowance of the answer call (hidden reasoning included).
    allowance: int = 0
    #: Output-token allowance of the verifier call. 0 = the configured default.
    verifier_allowance: int = 0
    #: Tiers that failed earlier in this request and must not be planned.
    unavailable: Set[ModelTier] = field(default_factory=set)
    #: How many passages retrieval returns. ``None`` = the configured default.
    top_k: Optional[int] = None
    #: Complexity level of the query ("simple" ...). Set for adaptive routes;
    #: a verifier that is not mandatory then runs only when it is needed.
    level: Optional[str] = None
    #: From historical feedback: why a model is set aside, and measured speed.
    deprioritized: Dict[ModelTier, str] = field(default_factory=dict)
    latency_scale: Dict[ModelTier, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def nearest_available_tier(
    tier: ModelTier, unavailable: Iterable[ModelTier]
) -> Optional[ModelTier]:
    """Return ``tier`` if usable, else the next stronger tier, else the next weaker one."""
    blocked = set(unavailable)
    if tier not in blocked:
        return tier
    rank = tier_rank(tier)
    for candidate in TIER_ORDER[rank + 1 :]:
        if candidate not in blocked:
            return candidate
    for candidate in reversed(TIER_ORDER[:rank]):
        if candidate not in blocked:
            return candidate
    return None


class GraphGenerator:
    """Designs the computational pathway for one attempt at a query."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings: Settings = settings or get_settings()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate(
        self,
        request: QueryRequest,
        estimate: ComplexityEstimate,
        attempt: int = 1,
        min_tier: Optional[ModelTier] = None,
        force_verification: bool = False,
        budget: Optional[BudgetConstraints] = None,
        output_token_scale: float = 1.0,
        unavailable_tiers: Iterable[ModelTier] = (),
        fallback_tier: Optional[ModelTier] = None,
        retrieval_top_k: Optional[int] = None,
        feedback: Optional[FeedbackHints] = None,
    ) -> ComputationGraph:
        """Build the graph for this attempt.

        Args:
            request: The query and its options.
            estimate: Output of the complexity estimator.
            attempt: 1 for the first try, 2+ after escalation.
            min_tier: Set on escalation - the model must be at least this strong.
            force_verification: Set on escalation - the graph must have a verifier.
            budget: What is still available to spend. ``None`` = no limit.
            output_token_scale: Multiplies the answer's output allowance. Raised
                on escalation after an answer was cut off at the token limit.
            unavailable_tiers: Tiers whose model failed earlier in this request.
            fallback_tier: Set when the escalator falls back to a weaker model
                because a stronger one was unavailable.
            retrieval_top_k: Read this many passages instead of the default.
                Set after an answer said the documents lacked the information.
            feedback: Adjustments from historical feedback. ``None`` = purely
                rule-based. The starting model applies to the first attempt
                only; a model fixed by the request is never changed.
        """
        template = ROUTE_TEMPLATES[DEFAULT_ROUTE_BY_LEVEL[estimate.level]]
        plan = self._plan_from_template(template)
        plan.unavailable = set(unavailable_tiers)
        plan.level = estimate.level.value
        plan.top_k = retrieval_top_k
        plan.notes.append(f"{estimate.level.value} query, so start from '{template.name.value}'")

        self._adapt_to_query(plan, request, estimate)
        tier_is_fixed = self._apply_request_overrides(plan, request)
        if feedback is not None and not tier_is_fixed:
            plan.deprioritized = dict(feedback.deprioritized)
            plan.latency_scale = dict(feedback.latency_scale)
            if (
                attempt == 1
                and feedback.start_tier is not None
                and feedback.start_tier is not plan.tier
            ):
                plan.notes.append(
                    f"feedback-driven: start with the {feedback.start_tier.value} model instead "
                    f"of the {plan.tier.value} model ({feedback.start_reason or 'history'})"
                )
                plan.tier = feedback.start_tier
        if not tier_is_fixed:
            self._apply_escalation(plan, min_tier, force_verification)
            if fallback_tier is not None:
                if fallback_tier is not plan.tier:
                    plan.notes.append(
                        f"fallback: the {plan.tier.value} model was unavailable, "
                        f"so the {fallback_tier.value} model is used"
                    )
                plan.tier = fallback_tier
                min_tier = None
            self._avoid_unavailable(plan)
        if plan.use_verifier and (force_verification or estimate.risk is RiskLevel.HIGH):
            plan.verifier_required = True
        if plan.use_retrieval and plan.top_k:
            plan.notes.append(f"retrieval widened to {plan.top_k} passages")
        if plan.use_verifier and not plan.verifier_required:
            plan.notes.append(
                "the verifier is optional: it is left out only if the retrieved passages "
                "already back the answer"
            )
        self._fit_budget(
            plan,
            request,
            estimate.estimated_output_tokens,
            budget,
            floor_tier=plan.tier if tier_is_fixed else (min_tier or ModelTier.SMALL),
            output_token_scale=output_token_scale,
        )
        return self._build_graph(plan, request, estimate.estimated_output_tokens, attempt)

    def baseline(self, request: QueryRequest) -> ComputationGraph:
        """Build the fixed pipeline NeuroRoute is compared against.

        It ignores the query entirely: every request gets the same route.
        """
        baseline = self.settings.baseline
        return self.fixed_route(
            request,
            baseline.tier,
            use_retrieval=baseline.use_retrieval,
            use_verifier=baseline.use_verifier,
            name=baseline.name,
        )

    def fixed_route(
        self,
        request: QueryRequest,
        tier: ModelTier,
        use_retrieval: bool = False,
        use_verifier: bool = False,
        name: Optional[str] = None,
    ) -> ComputationGraph:
        """Build a route that is the same for every query (benchmark baselines).

        Nothing about the query is looked at: no estimate, no budget, no tool.
        The answering model gets the same prompt and the same default output
        allowance NeuroRoute's own answer step would get.
        """
        plan = _Plan(
            tier=tier,
            use_retrieval=use_retrieval,
            use_verifier=use_verifier,
            notes=["fixed baseline pipeline: the same route for every query"],
        )
        plan.allowance = self._full_allowance(plan.tier, _DEFAULT_OUTPUT_TOKENS, 1.0)
        return self._build_graph(
            plan, request, _DEFAULT_OUTPUT_TOKENS, attempt=1, route_name=name or f"fixed-{tier.value}"
        )

    # ------------------------------------------------------------------ #
    # Planning steps
    # ------------------------------------------------------------------ #

    @staticmethod
    def _plan_from_template(template: RouteTemplate) -> _Plan:
        """Read a route template into a working plan."""
        plan = _Plan(tier=ModelTier.SMALL)
        for step in template.steps:
            if step.node_type is NodeType.MODEL and step.tier is not None:
                plan.tier = step.tier
            elif step.node_type is NodeType.RETRIEVAL:
                plan.use_retrieval = True
            elif step.node_type is NodeType.TOOL:
                plan.use_tool, plan.tool_name = True, step.tool_name
            elif step.node_type is NodeType.VERIFIER:
                plan.use_verifier = True
        return plan

    @staticmethod
    def _adapt_to_query(plan: _Plan, request: QueryRequest, estimate: ComplexityEstimate) -> None:
        """Adjust the template using what the estimator found."""
        # Model: never weaker than the estimator recommends (high risk raises it).
        if tier_rank(estimate.recommended_tier) > tier_rank(plan.tier):
            plan.tier = estimate.recommended_tier
            plan.notes.append(
                f"{estimate.risk.value} risk raises the model to {plan.tier.value}"
            )

        # Retrieval: only when a passage is relevant enough to be worth reading.
        wants_retrieval = estimate.needs_retrieval and request.allow_retrieval
        plan.document_dependent = estimate.document_dependent
        if not wants_retrieval and (plan.use_retrieval or plan.document_dependent):
            if not request.allow_retrieval:
                reason = "retrieval is disabled for this request"
            else:
                reason = estimate.retrieval_reason or "the knowledge base has nothing relevant"
            plan.notes.append(f"retrieval skipped: {reason}")
        elif wants_retrieval and not plan.use_retrieval:
            plan.notes.append(
                "retrieval added: "
                + (estimate.retrieval_reason or "the knowledge base has relevant documents")
            )
        plan.use_retrieval = wants_retrieval
        if plan.document_dependent and not plan.use_retrieval:
            plan.notes.append(
                "the question depends on the documents and no relevant passage exists, "
                "so the answer must say that instead of guessing"
            )

        # Tool: when one can handle part of the query.
        if estimate.needs_tools and request.allow_tools:
            plan.use_tool, plan.tool_name = True, "calculator"
            plan.notes.append("calculator added: the query contains arithmetic")
        else:
            plan.use_tool, plan.tool_name = False, None

        # Verifier: for complex or high-risk queries.
        if estimate.needs_verification and not plan.use_verifier:
            plan.use_verifier = True
            plan.notes.append("verifier added: the query is complex or high risk")

    @staticmethod
    def _apply_request_overrides(plan: _Plan, request: QueryRequest) -> bool:
        """Honour ``force_tier``. Returns True if the tier is now fixed."""
        if request.force_tier is None:
            return False
        plan.tier = request.force_tier
        plan.notes.append(f"model fixed to {plan.tier.value} by the request")
        return True

    @staticmethod
    def _apply_escalation(
        plan: _Plan, min_tier: Optional[ModelTier], force_verification: bool
    ) -> None:
        """Make the plan at least as strong as the escalator asked for."""
        if min_tier is not None and tier_rank(plan.tier) < tier_rank(min_tier):
            plan.tier = min_tier
            plan.notes.append(f"escalated to the {min_tier.value} model")
        if force_verification and not plan.use_verifier:
            plan.use_verifier = True
            plan.notes.append("verifier added: the previous answer was not trusted")

    def _avoid_unavailable(self, plan: _Plan) -> None:
        """Move the plan off a tier whose model failed earlier in this request."""
        if plan.tier not in plan.unavailable:
            return
        replacement = nearest_available_tier(plan.tier, plan.unavailable)
        if replacement is None:
            plan.notes.append("every model tier failed earlier in this request")
            return
        if plan.tier in plan.deprioritized:
            plan.notes.append(
                f"feedback-driven: {plan.deprioritized[plan.tier]}, so the "
                f"{replacement.value} model is used"
            )
        else:
            plan.notes.append(
                f"the {plan.tier.value} model was unavailable, so the {replacement.value} "
                "model is used"
            )
        plan.tier = replacement

    def _full_allowance(self, tier: ModelTier, output_tokens: int, scale: float) -> int:
        """Output allowance the answer would get with no budget pressure.

        Three times the expected answer leaves room for hidden reasoning, but
        never more than the model (or this account) accepts in one request.
        """
        wanted = int(max(_MIN_OUTPUT_TOKENS, output_tokens * _OUTPUT_HEADROOM) * max(1.0, scale))
        return min(wanted, self.settings.output_cap(tier))

    def _allowance_floor(self, tier: ModelTier, output_tokens: int) -> int:
        """Smallest allowance worth sending: the expected answer plus its reasoning."""
        model = self.settings.get_model(tier)
        needed = max(self.settings.generation.min_output_tokens, output_tokens)
        return min(needed + model.reasoning_token_reserve, model.output_cap)

    def _verifier_allowance(self, tier: ModelTier) -> int:
        return min(
            self.settings.generation.verifier_max_output_tokens, self.settings.output_cap(tier)
        )

    def _fit_budget(
        self,
        plan: _Plan,
        request: QueryRequest,
        output_tokens: int,
        budget: Optional[BudgetConstraints],
        floor_tier: ModelTier,
        output_token_scale: float = 1.0,
    ) -> None:
        """Weaken the plan step by step until it fits the budget.

        Order: shorten the answer allowance, then the verifier allowance
        (cost only), remove an optional verifier, step the model down. A
        mandatory verifier stays.
        """
        plan.allowance = self._full_allowance(plan.tier, output_tokens, output_token_scale)
        plan.verifier_allowance = 0
        if budget is None:
            return
        shortened = False
        while True:
            over = self._over_budget(plan, request, output_tokens, budget)
            if not over:
                return
            if over == "cost" and not shortened:
                shortened = True
                if self._shorten_allowance(plan, request, output_tokens, budget):
                    continue
            if plan.use_verifier and not plan.verifier_required:
                plan.use_verifier = False
                plan.notes.append(f"verifier removed to stay within the {over} budget")
            else:
                lower = self._lower_tier(plan.tier, floor_tier, plan.unavailable)
                if lower is None:
                    plan.notes.append(f"cheapest allowed route still exceeds the {over} budget")
                    return
                plan.tier = lower
                plan.notes.append(f"stepped down to the {lower.value} model for the {over} budget")
            plan.allowance = self._full_allowance(plan.tier, output_tokens, output_token_scale)
            plan.verifier_allowance = 0
            shortened = False

    @staticmethod
    def _lower_tier(
        tier: ModelTier, floor_tier: ModelTier, unavailable: Set[ModelTier]
    ) -> Optional[ModelTier]:
        """Next weaker usable tier that is not below the floor."""
        for candidate in reversed(TIER_ORDER[: tier_rank(tier)]):
            if tier_rank(candidate) < tier_rank(floor_tier):
                return None
            if candidate not in unavailable:
                return candidate
        return None

    def _shorten_allowance(
        self, plan: _Plan, request: QueryRequest, output_tokens: int, budget: BudgetConstraints
    ) -> bool:
        """Lower the output allowances so the worst-case cost fits. False if it cannot.

        The answer is shortened first, down to the room it needs for the
        expected answer and its reasoning. If that is not enough, the verifier
        is cut to a minimal verdict and the answer gets what is left.
        """
        limit = budget.max_cost_usd
        if limit is None:
            return False
        model = self.settings.get_model(plan.tier)
        prompt_tokens = self._prompt_tokens(plan, request)
        full = plan.allowance
        floor = self._allowance_floor(plan.tier, output_tokens)

        if not plan.use_verifier:
            affordable = affordable_output_tokens(model, prompt_tokens, limit) - 2
            if affordable < floor:
                return False
            plan.allowance = min(full, affordable)
        else:
            verifier_tier = self._verifier_tier(plan.tier, plan.unavailable)
            verifier = self.settings.get_model(verifier_tier)
            verifier_full = self._verifier_allowance(verifier_tier)
            verifier_floor = min(
                verifier_full, VERIFIER_MIN_OUTPUT_TOKENS + verifier.reasoning_token_reserve
            )
            # Every answer token is read by the verifier, at its padded input price.
            per_token_after = INPUT_TOKEN_MARGIN * verifier.input_price_per_m / 1_000_000
            for verifier_allowance in (verifier_full, verifier_floor):
                affordable = (
                    affordable_output_tokens(
                        model,
                        prompt_tokens,
                        limit,
                        max_call_cost(verifier, prompt_tokens, verifier_allowance),
                        per_token_after,
                    )
                    - 2
                )
                if affordable >= floor:
                    break
            else:
                return False
            plan.allowance = min(full, affordable)
            if verifier_allowance < verifier_full:
                # Give the verifier whatever the answer does not need.
                spare = (
                    limit
                    - max_call_cost(model, prompt_tokens, plan.allowance)
                    - max_call_cost(verifier, prompt_tokens + plan.allowance, verifier_allowance)
                )
                price = verifier.output_price_per_m / 1_000_000
                extra = int(spare / price) - 2 if price > 0 else verifier_full
                verifier_allowance = min(verifier_full, verifier_allowance + max(0, extra))
                plan.notes.append(
                    f"verifier limited to {verifier_allowance} output tokens for the cost budget"
                )
            plan.verifier_allowance = verifier_allowance

        if plan.allowance < full:
            plan.notes.append(
                f"answer limited to {plan.allowance} output tokens so the worst case fits "
                "the cost budget"
            )
        return True

    def _over_budget(
        self, plan: _Plan, request: QueryRequest, output_tokens: int, budget: BudgetConstraints
    ) -> Optional[str]:
        """Return which limit the plan breaks ("cost", "latency", "token"), or None.

        Cost is checked against the worst case; latency and tokens against
        expected values (they are soft budgets).
        """
        estimates = self._estimate_nodes(plan, request, output_tokens)
        cost = sum(item["max_cost"] for item in estimates.values())
        latency = sum(item["latency"] for item in estimates.values())
        tokens = sum(item["tokens"] for item in estimates.values())
        if budget.max_cost_usd is not None and cost > budget.max_cost_usd:
            return "cost"
        if budget.max_latency_ms is not None and latency > budget.max_latency_ms:
            return "latency"
        if budget.max_total_tokens is not None and tokens > budget.max_total_tokens:
            return "token"
        return None

    # ------------------------------------------------------------------ #
    # Estimates and graph construction
    # ------------------------------------------------------------------ #

    def _verifier_tier(
        self, answer_tier: ModelTier, unavailable: Iterable[ModelTier] = ()
    ) -> ModelTier:
        """The verifier is one tier below the answering model (small at minimum).

        Checking an answer against the question and context is easier than
        writing it, so a cheaper model keeps the second opinion affordable.
        A tier that failed earlier in this request is skipped.
        """
        blocked = set(unavailable)
        preferred = self.settings.previous_tier(answer_tier) or ModelTier.SMALL
        if preferred not in blocked:
            return preferred
        for candidate in reversed(TIER_ORDER[: tier_rank(preferred)]):
            if candidate not in blocked:
                return candidate
        for candidate in TIER_ORDER[tier_rank(preferred) + 1 :]:
            if candidate not in blocked:
                return candidate
        return preferred

    def _prompt_tokens(self, plan: _Plan, request: QueryRequest) -> int:
        """Estimate the size of the answer prompt (question, instructions, passages)."""
        rag = self.settings.rag
        tokens = estimate_tokens(request.query) + _PROMPT_OVERHEAD_TOKENS
        if plan.use_retrieval:
            tokens += (plan.top_k or rag.top_k) * rag.chunk_size // 4  # ~4 characters per token
        return tokens

    def _estimate_nodes(
        self, plan: _Plan, request: QueryRequest, output_tokens: int
    ) -> Dict[str, Dict[str, float]]:
        """Estimate each planned node: expected cost, worst-case cost, latency, tokens.

        ``cost`` assumes the expected answer length. ``max_cost`` assumes the
        model uses its whole output allowance (which already includes hidden
        reasoning tokens) and pads the input estimate.
        """
        estimates: Dict[str, Dict[str, float]] = {}
        free = {"cost": 0.0, "max_cost": 0.0, "tokens": 0}
        prompt_tokens = self._prompt_tokens(plan, request)
        if plan.use_retrieval:
            estimates[RETRIEVE_NODE] = {**free, "latency": _RETRIEVAL_LATENCY_MS}
        if plan.use_tool:
            estimates[TOOL_NODE] = {**free, "latency": 1.0}

        model = self.settings.get_model(plan.tier)
        allowance = plan.allowance or self._full_allowance(plan.tier, output_tokens, 1.0)
        expected_output = min(output_tokens, allowance)
        estimates[ANSWER_NODE] = {
            "cost": model.estimate_cost(prompt_tokens, expected_output),
            "max_cost": max_call_cost(model, prompt_tokens, allowance),
            "latency": model.estimate_latency_ms(expected_output)
            * plan.latency_scale.get(plan.tier, 1.0),
            "tokens": prompt_tokens + expected_output,
        }
        if plan.use_verifier:
            verifier_tier = self._verifier_tier(plan.tier, plan.unavailable)
            verifier = self.settings.get_model(verifier_tier)
            verifier_allowance = plan.verifier_allowance or self._verifier_allowance(
                verifier_tier
            )
            verifier_output = min(_VERIFIER_OUTPUT_TOKENS, verifier_allowance)
            # It reads the question, the passages and the visible answer.
            verifier_prompt = prompt_tokens + expected_output
            estimates[VERIFY_NODE] = {
                "cost": verifier.estimate_cost(verifier_prompt, verifier_output),
                "max_cost": max_call_cost(verifier, prompt_tokens + allowance, verifier_allowance),
                "latency": verifier.estimate_latency_ms(verifier_output)
                * plan.latency_scale.get(verifier_tier, 1.0),
                "tokens": verifier_prompt + verifier_output,
            }
        return estimates

    def _build_graph(
        self,
        plan: _Plan,
        request: QueryRequest,
        output_tokens: int,
        attempt: int,
        route_name: Optional[str] = None,
    ) -> ComputationGraph:
        """Turn a finished plan into a ``ComputationGraph``."""
        if not plan.allowance:
            plan.allowance = self._full_allowance(plan.tier, output_tokens, 1.0)
        estimates = self._estimate_nodes(plan, request, output_tokens)
        nodes: List[GraphNode] = []
        answer_inputs: List[str] = []

        def add(node_id: str, node_type: NodeType, name: str, **extra: Any) -> None:
            nodes.append(
                GraphNode(
                    node_id=node_id,
                    node_type=node_type,
                    name=name,
                    estimated_cost_usd=estimates[node_id]["cost"],
                    estimated_max_cost_usd=estimates[node_id]["max_cost"],
                    estimated_latency_ms=estimates[node_id]["latency"],
                    **extra,
                )
            )

        if plan.use_retrieval:
            add(
                RETRIEVE_NODE,
                NodeType.RETRIEVAL,
                "Document retrieval",
                params={
                    "top_k": plan.top_k or self.settings.rag.top_k,
                    "min_relevance": self.settings.rag.min_relevance,
                },
            )
            answer_inputs.append(RETRIEVE_NODE)
        if plan.use_tool:
            add(TOOL_NODE, NodeType.TOOL, f"Tool: {plan.tool_name}", tool_name=plan.tool_name)
            answer_inputs.append(TOOL_NODE)

        model = self.settings.get_model(plan.tier)
        add(
            ANSWER_NODE,
            NodeType.MODEL,
            f"{plan.tier.value.capitalize()} model ({model.display_name})",
            tier=plan.tier,
            model_id=model.model_id,
            depends_on=list(answer_inputs),
            params={
                # Hidden reasoning tokens count against this allowance.
                "max_output_tokens": plan.allowance,
                "expected_output_tokens": output_tokens,
                "document_dependent": plan.document_dependent,
            },
        )
        if plan.use_verifier:
            verifier_tier = self._verifier_tier(plan.tier, plan.unavailable)
            verifier = self.settings.get_model(verifier_tier)
            add(
                VERIFY_NODE,
                NodeType.VERIFIER,
                f"Verifier ({verifier.display_name})",
                tier=verifier_tier,
                model_id=verifier.model_id,
                # Reads the answer, plus the retrieved context if there is any.
                depends_on=[ANSWER_NODE] + ([RETRIEVE_NODE] if plan.use_retrieval else []),
                params={
                    "max_output_tokens": plan.verifier_allowance
                    or self._verifier_allowance(verifier_tier),
                    "required": plan.verifier_required,
                    "document_dependent": plan.document_dependent,
                    # Optional verifier on an adaptive route: the executor
                    # leaves it out when it could not change the decision.
                    "adaptive": plan.level is not None and not plan.verifier_required,
                    "level": plan.level,
                    "accept_threshold": self.settings.confidence.accept,
                },
            )

        return ComputationGraph(
            route_name=route_name or self._route_name(nodes),
            attempt=attempt,
            nodes=nodes,
            output_node_id=ANSWER_NODE,
            estimated_cost_usd=sum(item["cost"] for item in estimates.values()),
            estimated_max_cost_usd=sum(item["max_cost"] for item in estimates.values()),
            estimated_latency_ms=sum(item["latency"] for item in estimates.values()),
            rationale="; ".join(plan.notes).capitalize() + ".",
        )

    @staticmethod
    def _route_name(nodes: List[GraphNode]) -> str:
        """Name the graph after the template it matches, or describe its parts."""

        def signature(node_type: NodeType, tier: Optional[ModelTier]) -> Tuple[str, str]:
            return node_type.value, tier.value if tier else ""

        built = [signature(node.node_type, node.tier) for node in nodes]
        for template in ROUTE_TEMPLATES.values():
            if built == [signature(step.node_type, step.tier) for step in template.steps]:
                return template.name.value
        # No template matches (for example after escalation): describe it.
        parts = [node.tier.value if node.node_type is NodeType.MODEL and node.tier else node.node_type.value for node in nodes]
        return "+".join(parts)
