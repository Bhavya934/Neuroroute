"""The NeuroRoute pipeline: runs the five stages in order for one query.

    Input
      -> Complexity Estimator          (once)
      -> Graph Generation   \\
      -> Execution           |  one "attempt"; repeated on a stronger
      -> Confidence Check    |  route each time the escalator says ESCALATE
      -> Escalation         /
      -> Termination: return the answer with the full record of what happened

``NeuroRouter`` owns one instance of each stage and shares a single LLM
client and retriever between them.

Optionally (off by default), a feedback layer sits beside the graph
generation stage: it records how routes performed and makes bounded
adjustments to the first route of later queries. It adds no stage. See
``app/tracking/feedback.py``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Hashable, List, Optional, Set

from app.components.models import LLMClient
from app.config import ModelTier, Settings, get_settings, tier_rank
from app.core.confidence import ConfidenceChecker
from app.core.escalator import TIER_UNAVAILABLE_ERRORS, Escalator
from app.core.estimator import ComplexityEstimator
from app.core.executor import GraphExecutor
from app.core.graph import GraphGenerator
from app.core.graph import FeedbackHints
from app.models.schemas import (
    AnswerStatus,
    AttemptRecord,
    BaselineComparison,
    BudgetConstraints,
    ComplexityEstimate,
    ComputationGraph,
    ConfidenceScore,
    EscalationAction,
    EscalationDecision,
    ExecutionResult,
    FeedbackDecision,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    PathStep,
    PipelineStage,
    QueryRequest,
    TerminationReason,
    TokenUsage,
    VerifierStatus,
)
from app.tracking.feedback import FeedbackOptimizer
from app.utils.helpers import monotonic_s

#: Smallest value used when a budget has run out (limits must stay positive).
_EPSILON = 1e-9
#: How much more output room an attempt gets after a cut-off answer.
_OUTPUT_GROWTH = 2.0
#: Why no further attempt was made, in plain words.
_STOP_REASONS = {
    TerminationReason.MAX_ESCALATIONS_REACHED: "the escalation limit was reached",
    TerminationReason.BUDGET_EXHAUSTED: "the budget did not allow another attempt",
    TerminationReason.NO_HIGHER_TIER: "no stronger route was available",
    TerminationReason.INSUFFICIENT_GROUNDING: (
        "the knowledge base does not hold the information, so a stronger model "
        "would not change the answer"
    ),
    TerminationReason.ERROR: "a later attempt failed",
}


class NeuroRouter:
    """Routes a query through estimate -> graph -> execute -> confidence -> escalate."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[Any] = None,
        retriever: Optional[Any] = None,
        feedback: Optional[FeedbackOptimizer] = None,
    ) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            llm: ``LLMClient`` shared by all stages. Created if omitted.
            retriever: ``Retriever`` shared by all stages. Created if omitted.
            feedback: Performance history and feedback-driven adjustments.
                Created if omitted. It does nothing unless it is switched on
                in the settings or by the request.
        """
        self.settings: Settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)
        if retriever is None:
            from app.components.retriever import Retriever  # slow import, so done late

            retriever = Retriever(self.settings)
        self.retriever = retriever

        self.estimator = ComplexityEstimator(self.settings, llm=self.llm, retriever=self.retriever)
        self.generator = GraphGenerator(self.settings)
        self.executor = GraphExecutor(self.settings, llm=self.llm, retriever=self.retriever)
        self.checker = ConfidenceChecker(self.settings)
        self.escalator = Escalator(self.settings, retriever=self.retriever)
        self.feedback = feedback or FeedbackOptimizer(self.settings)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def route(self, request: QueryRequest) -> FinalResponse:
        """Answer one query and return the answer with a full audit of the route."""
        started = monotonic_s()

        def elapsed_ms() -> float:
            return (monotonic_s() - started) * 1000.0

        budget = self._resolve_budget(request)
        path: List[PathStep] = []
        attempts: List[AttemptRecord] = []

        # ---- Stage 1: complexity estimation (once per query) ------------
        estimate = self.estimator.estimate(request)
        spent_cost = estimate.cost_usd
        spent_usage = estimate.usage
        self._add_step(
            path,
            PipelineStage.ESTIMATION,
            "estimator",
            estimate.reasoning,
            latency_ms=estimate.latency_ms,
            cost_usd=estimate.cost_usd,
            tokens=estimate.usage.total_tokens,
        )

        # ---- Stages 2-5: one pass per attempt ---------------------------
        min_tier: Optional[ModelTier] = None
        fallback_tier: Optional[ModelTier] = None
        force_verification = False
        output_token_scale = 1.0
        #: Tiers whose model failed in this request. They are not called again.
        unavailable: Set[ModelTier] = set()
        #: Passages to read. Raised once if an answer says the documents lack
        #: the information while unread passages mention what was asked.
        retrieval_top_k: Optional[int] = None
        #: Retrieval and calculator results, shared by every attempt.
        reusable: Dict[Hashable, NodeResult] = {}
        #: Historical feedback: off unless the settings or the request turn it on.
        use_feedback = self.feedback.active_for(request)
        hints: Optional[FeedbackHints] = None
        feedback_decision: Optional[FeedbackDecision] = None
        feedback_ms = 0.0
        attempt = 1
        while True:
            # Stage 2: design the pathway with whatever budget is left.
            remaining = self._remaining(budget, spent_cost, elapsed_ms(), spent_usage.total_tokens)
            if use_feedback and attempt == 1:
                # The rule-based route is always built first. History may then
                # suggest an adjusted one, which is checked before it is used.
                graph = self.generator.generate(request, estimate, 1, budget=remaining)
                timer = time.perf_counter()
                advice = self.feedback.advise(request, estimate, graph)
                adjusted = graph
                if not advice.hints.empty:
                    adjusted = self.generator.generate(
                        request,
                        estimate,
                        1,
                        budget=remaining,
                        unavailable_tiers=set(advice.hints.deprioritized),
                        feedback=advice.hints,
                    )
                graph, feedback_decision = self.feedback.decide(advice, graph, adjusted, remaining)
                if not advice.hints.empty:
                    # Accepted: the same hints apply to any later attempt.
                    hints = advice.hints
                    unavailable |= set(hints.deprioritized)
                feedback_ms += (time.perf_counter() - timer) * 1000.0
            else:
                graph = self.generator.generate(
                    request,
                    estimate,
                    attempt,
                    min_tier,
                    force_verification,
                    remaining,
                    output_token_scale=output_token_scale,
                    unavailable_tiers=unavailable,
                    fallback_tier=fallback_tier,
                    retrieval_top_k=retrieval_top_k,
                    feedback=hints,
                )
            self._add_step(
                path,
                PipelineStage.GRAPH_GENERATION,
                "graph generator",
                f"Route '{graph.route_name}': {graph.rationale}",
                attempt=attempt,
            )
            if feedback_decision is not None and attempt == 1:
                self._add_step(
                    path,
                    PipelineStage.GRAPH_GENERATION,
                    "feedback optimizer",
                    ("Feedback-driven decision. " if feedback_decision.influenced else "Rule-based decision. ")
                    + feedback_decision.reason,
                    attempt=attempt,
                )

            # Stage 3: run it. The executor checks the cost left before every model call.
            execution = self.executor.execute(graph, request, remaining, cache=reusable)
            spent_cost += execution.cost_usd
            spent_usage = self._add_usage(spent_usage, execution.usage)
            self._add_execution_steps(path, graph, execution, attempt)
            unavailable |= self._failed_tiers(graph, execution)

            # Stage 4: how much do we trust the answer?
            confidence = self.checker.check(request, estimate, graph, execution)
            self._add_step(
                path,
                PipelineStage.CONFIDENCE_CHECK,
                "confidence checker",
                confidence.reasoning,
                attempt=attempt,
            )

            # Stage 5: accept, escalate or stop.
            decision = self.escalator.decide(
                request,
                estimate,
                graph,
                execution,
                confidence,
                attempt,
                spent_cost,
                elapsed_ms(),
                spent_usage.total_tokens,
                budget,
                unavailable_tiers=unavailable,
                history=attempts,
            )
            retrying = decision.action in (EscalationAction.ESCALATE, EscalationAction.FALLBACK)
            self._add_step(
                path,
                PipelineStage.ESCALATION if retrying else PipelineStage.TERMINATION,
                "escalator",
                f"{decision.action.value.upper()}: {decision.reason}",
                attempt=attempt,
            )
            attempts.append(
                AttemptRecord(
                    attempt=attempt,
                    graph=graph,
                    execution=execution,
                    confidence=confidence,
                    decision=decision,
                )
            )

            if not retrying:
                break
            if decision.action is EscalationAction.FALLBACK:
                # A weaker model takes over, so the "at least this strong" floor is dropped.
                fallback_tier, min_tier = decision.to_tier, None
            else:
                min_tier = decision.to_tier
                if fallback_tier is not None:
                    fallback_tier = decision.to_tier
            force_verification = decision.add_verification
            if decision.widen_retrieval:
                retrieval_top_k = self.settings.rag.wide_top_k
            if decision.more_output_tokens:
                # The answer was cut off: give the next attempt twice the room.
                output_token_scale *= _OUTPUT_GROWTH
            attempt += 1

        total_latency_ms = elapsed_ms()  # measured before the optional baseline run
        best = self._best_attempt(attempts)
        response = self._build_response(
            request, estimate, path, attempts, best, spent_cost, spent_usage, total_latency_ms
        )
        if feedback_decision is not None:
            timer = time.perf_counter()
            response.feedback = feedback_decision
            self._flag_weaker_start(response, feedback_decision)
            self.feedback.observe(request, response)
            feedback_decision.overhead_ms = feedback_ms + (time.perf_counter() - timer) * 1000.0
        if request.compare_with_baseline:
            response.baseline = self._run_baseline(request, response)
        return response

    @staticmethod
    def _flag_weaker_start(response: FinalResponse, decision: FeedbackDecision) -> None:
        """Say so, in the warnings, when history started a query on a weaker model."""
        before, after = decision.original.tier, decision.adjusted.tier
        if decision.influenced and before and after and tier_rank(after) < tier_rank(before):
            response.warnings.insert(
                0,
                f"Historical feedback started this query with the {after.value} model instead "
                f"of the {before.value} model. {decision.reason}",
            )

    # ------------------------------------------------------------------ #
    # Budget helpers
    # ------------------------------------------------------------------ #

    def _resolve_budget(self, request: QueryRequest) -> BudgetConstraints:
        """Fill any limit the request did not set from the config defaults."""
        defaults = self.settings.budget
        asked = request.budget or BudgetConstraints()
        return BudgetConstraints(
            max_cost_usd=asked.max_cost_usd or defaults.max_cost_usd,
            max_latency_ms=asked.max_latency_ms or defaults.max_latency_ms,
            max_total_tokens=asked.max_total_tokens or defaults.max_total_tokens,
        )

    @staticmethod
    def _remaining(
        budget: BudgetConstraints, spent_cost: float, spent_latency_ms: float, spent_tokens: int
    ) -> BudgetConstraints:
        """Return what is left of the budget (never below a tiny positive value)."""
        assert budget.max_cost_usd and budget.max_latency_ms and budget.max_total_tokens
        return BudgetConstraints(
            max_cost_usd=max(_EPSILON, budget.max_cost_usd - spent_cost),
            max_latency_ms=max(_EPSILON, budget.max_latency_ms - spent_latency_ms),
            max_total_tokens=max(1, budget.max_total_tokens - spent_tokens),
        )

    @staticmethod
    def _failed_tiers(graph: ComputationGraph, execution: ExecutionResult) -> Set[ModelTier]:
        """Tiers whose model call failed in a way that will repeat within this request."""
        failed: Set[ModelTier] = set()
        for result in execution.node_results:
            if result.status is NodeStatus.FAILED and result.error_kind in TIER_UNAVAILABLE_ERRORS:
                tier = graph.get_node(result.node_id).tier
                if tier is not None:
                    failed.add(tier)
        return failed

    @staticmethod
    def _add_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=first.prompt_tokens + second.prompt_tokens,
            completion_tokens=first.completion_tokens + second.completion_tokens,
        )

    # ------------------------------------------------------------------ #
    # Path (timeline) helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _add_step(
        path: List[PathStep],
        stage: PipelineStage,
        component: str,
        detail: str,
        attempt: int = 1,
        **extra: Any,
    ) -> None:
        path.append(
            PathStep(
                step=len(path) + 1,
                stage=stage,
                component=component,
                detail=detail,
                attempt=attempt,
                **extra,
            )
        )

    def _add_execution_steps(
        self,
        path: List[PathStep],
        graph: ComputationGraph,
        execution: ExecutionResult,
        attempt: int,
    ) -> None:
        """Add one timeline entry per executed node."""
        for result in execution.node_results:
            node = graph.get_node(result.node_id)
            if result.status is NodeStatus.SUCCESS:
                if result.node_type in (NodeType.RETRIEVAL, NodeType.TOOL):
                    detail = result.output or ""
                elif result.node_type is NodeType.VERIFIER:
                    score = result.signals.get("verifier_score")
                    detail = "Verifier score: " + (f"{score:.2f}" if score is not None else "not given")
                else:
                    reported = result.signals.get("self_confidence")
                    detail = "Answer written" + (
                        f", self-reported confidence {reported:.2f}"
                        if reported is not None
                        else ", no usable self-reported confidence"
                    )
                    if result.incomplete:
                        detail += " (cut off at the output token limit)"
            elif result.status is NodeStatus.SKIPPED:
                detail = result.error or "Skipped."
            else:
                detail = f"{result.status.value}: {result.error or 'no details'}"
            if result.recovery and result.status is NodeStatus.SUCCESS:
                detail += f". {result.recovery}"
            self._add_step(
                path,
                PipelineStage.EXECUTION,
                node.name,
                detail,
                attempt=attempt,
                tier=node.tier,
                model_id=result.model_id,
                latency_ms=result.latency_ms,
                cost_usd=result.cost_usd,
                tokens=result.usage.total_tokens,
            )

    # ------------------------------------------------------------------ #
    # Result assembly
    # ------------------------------------------------------------------ #

    @staticmethod
    def _best_attempt(attempts: List[AttemptRecord]) -> Optional[AttemptRecord]:
        """Pick the attempt whose answer is returned.

        If the last attempt was accepted, that is the one. Otherwise return
        the best of the successful attempts: one with nothing blocking it
        (verified where required, not cut off) beats one that is blocked,
        then the higher confidence wins, then the later attempt.
        """
        successful = [record for record in attempts if record.execution.success]
        if not successful:
            return None
        if attempts[-1].decision.action is EscalationAction.ACCEPT:
            return attempts[-1]
        return max(
            successful,
            key=lambda record: (
                not record.confidence.blockers,
                record.confidence.overall,
                record.attempt,
            ),
        )

    @staticmethod
    def _answer_status(confidence: ConfidenceScore) -> AnswerStatus:
        """Say how far the returned answer can be relied on."""
        if confidence.passed:
            return AnswerStatus.ACCEPTED
        if (
            confidence.partial
            and confidence.overall >= confidence.threshold
            and len(confidence.blockers) == 1
        ):
            # The part that answers is trusted and nothing else blocks it.
            return AnswerStatus.PARTIAL
        if confidence.insufficient_grounding or confidence.evidence_missing:
            return AnswerStatus.INSUFFICIENT_GROUNDING
        if confidence.incomplete:
            return AnswerStatus.INCOMPLETE
        if confidence.verification_required and confidence.verifier_status is not VerifierStatus.VALID:
            return AnswerStatus.UNVERIFIED
        return AnswerStatus.LOW_CONFIDENCE

    @staticmethod
    def _warnings(confidence: ConfidenceScore, decision: EscalationDecision) -> List[str]:
        """List, in plain words, what is wrong with an answer that was not accepted."""
        if confidence.passed:
            return []
        warnings = [blocker[0].upper() + blocker[1:] + "." for blocker in confidence.blockers]
        if confidence.evidence_missing and not confidence.partial:
            warnings.append(
                "The answer says the passages retrieved from the knowledge base do not "
                "contain the information asked for."
            )
        if confidence.overall < confidence.threshold:
            warnings.append(
                f"Confidence {confidence.overall:.2f} is below the "
                f"{confidence.threshold:.2f} threshold."
            )
        if confidence.missing_signals:
            names = ", ".join(name.replace("_", " ") for name in confidence.missing_signals)
            warnings.append(f"Missing confidence signals, counted as neutral: {names}.")
        stop = _STOP_REASONS.get(decision.termination_reason)  # type: ignore[arg-type]
        if stop:
            warnings.append(f"This is the best answer available: {stop}.")
        return warnings

    def _build_response(
        self,
        request: QueryRequest,
        estimate: ComplexityEstimate,
        path: List[PathStep],
        attempts: List[AttemptRecord],
        best: Optional[AttemptRecord],
        total_cost: float,
        usage: TokenUsage,
        total_latency_ms: float,
    ) -> FinalResponse:
        last = attempts[-1]
        models_used: List[str] = []
        components_used: List[NodeType] = []
        for record in attempts:
            for result in record.execution.node_results:
                if result.status is NodeStatus.SKIPPED:
                    continue
                if result.node_type not in components_used:
                    components_used.append(result.node_type)
                if result.model_id and result.model_id not in models_used:
                    models_used.append(result.model_id)

        # A fallback answer comes from a weaker model than the one that should
        # have answered. It is marked even when it passes the confidence check.
        fallbacks = [
            record
            for record in attempts
            if record.decision.action is EscalationAction.FALLBACK
            and (best is None or record.attempt < best.attempt)
        ]
        fallback_count = sum(
            1 for record in attempts if record.decision.action is EscalationAction.FALLBACK
        )

        if best is None:
            # Every attempt failed (for example: no API key, or the provider is down).
            answer = ""
            confidence: ConfidenceScore = last.confidence
            termination = (
                TerminationReason.BUDGET_EXHAUSTED
                if last.decision.termination_reason is TerminationReason.BUDGET_EXHAUSTED
                else TerminationReason.ERROR
            )
            final_tier = None
            answer_status = AnswerStatus.FAILED
            warnings = [confidence.reasoning]
        else:
            answer = best.execution.answer or ""
            confidence = best.confidence
            decision: EscalationDecision = last.decision
            termination = decision.termination_reason or TerminationReason.ERROR
            final_tier = best.graph.get_node(best.graph.output_node_id).tier
            answer_status = self._answer_status(confidence)
            warnings = self._warnings(confidence, decision)
            if fallbacks:
                warnings.insert(0, f"Fallback answer. {fallbacks[-1].decision.reason}")

        return FinalResponse(
            request_id=request.request_id,
            query=request.query,
            answer=answer,
            complexity=estimate,
            path=path,
            attempts=attempts,
            confidence=confidence,
            answer_status=answer_status,
            unsupported_parts=list(confidence.unsupported_parts) if best is not None else [],
            warnings=warnings,
            fallback_used=bool(fallbacks) and best is not None,
            fallback_reason=fallbacks[-1].decision.reason if fallbacks and best else None,
            fallback_count=fallback_count,
            escalation_count=len(attempts) - 1 - fallback_count,
            termination_reason=termination,
            final_tier=final_tier,
            models_used=models_used,
            components_used=components_used,
            usage=usage,
            total_cost_usd=total_cost,
            total_latency_ms=total_latency_ms,
        )

    def _run_baseline(
        self, request: QueryRequest, response: FinalResponse
    ) -> Optional[BaselineComparison]:
        """Run the fixed pipeline on the same query and compare the totals."""
        graph = self.generator.baseline(request)
        execution = self.executor.execute(graph, request)
        if not execution.success:
            # Keep the reason: a missing comparison must never be unexplained.
            response.baseline_error = execution.error or "The fixed pipeline gave no answer."
            return None
        # Score the baseline answer with the same checker, so the two
        # pipelines can be compared on quality as well as on cost.
        confidence = self.checker.check(request, response.complexity, graph, execution)
        return BaselineComparison(
            baseline_name=self.settings.baseline.name,
            baseline_cost_usd=execution.cost_usd,
            baseline_latency_ms=execution.latency_ms,
            baseline_tokens=execution.usage.total_tokens,
            baseline_answer=execution.answer,
            baseline_confidence=confidence.overall,
            baseline_retried_calls=sum(
                1 for result in execution.node_results if (result.http_attempts or 0) > 1
            ),
            neuroroute_cost_usd=response.total_cost_usd,
            neuroroute_latency_ms=response.total_latency_ms,
            neuroroute_tokens=response.usage.total_tokens,
        )
