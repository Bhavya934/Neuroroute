"""Stage 5 - Escalation / Termination.

After each confidence check, decides one of four things:

* **ACCEPT**    - the confidence check passed: return the answer. Passing
  means the score cleared the threshold *and* nothing blocks acceptance
  (a high-risk answer that was not verified, or an answer that was cut off,
  is blocked whatever its score).
* **ESCALATE**  - retry on a stronger route. The next attempt uses the next
  available model tier up and always includes a verifier. If the top tier was
  already used without a verifier, the retry keeps the tier and adds one. If
  the top tier with a verifier was used but the answer is blocked (the
  verifier failed, or the answer was cut off below the model's output limit),
  the same route is tried once more. An answer that was cut off is retried
  where it can actually get more room: on the same model if a stronger one
  accepts no more output than was already allowed.
* **FALLBACK**  - the answering model itself was unavailable (rate limit,
  request larger than the account allows, timeout, outage) and nothing
  stronger is available: retry on the next *weaker* model, with a verifier.
  The response is marked as a fallback answer, and a high-risk answer still
  has to be verified before it can be accepted.
* **TERMINATE** - stop and return the best answer so far, because the
  escalation limit is reached, the budget is spent, the next attempt would
  not fit the budget, nothing else is left to try, the failure would repeat
  on any model (bad key, no network), or the question depends on documents
  that do not exist. The caller marks such an answer accordingly.

**Missing evidence is not a weak model.** When passages were read and the
answer says they do not hold the information, a stronger model would read the
same passages and say the same thing. Climbing the tiers then only costs
money. So that case has its own rule (``_evidence_decision``), tried in this
order, each at most once per request:

1. *Wider look* - if passages that were not read mention something the
   question asks about and the passages read did not, read more passages with
   the same model.
2. *Second opinion* - if the question needs reasoning (not a simple look-up)
   and the passages read do cover what it asks about, the next model up reads
   the same passages once, in case the smaller model failed to combine them.
3. Otherwise stop: the information is not in the knowledge base.

The checks run in a fixed order, so "when to stop reasoning" is always
decided by an explicit, logged rule. A tier that failed is never called again
in the same request, and every retry (escalation or fallback) counts against
the same attempt limit and the same budget, so retries cannot run away.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Optional, Sequence, Set

from app.components.text import keyword_terms, term_coverage
from app.core.budgeting import max_call_cost
from app.config import TIER_ORDER, ModelTier, Settings, get_settings, tier_rank
from app.models.schemas import (
    AttemptRecord,
    BudgetConstraints,
    ComplexityEstimate,
    ComplexityLevel,
    ComputationGraph,
    ConfidenceScore,
    EscalationAction,
    EscalationDecision,
    ExecutionResult,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RetrievedDocument,
    TerminationReason,
)

#: A cut-off answer is only retried when the budget can pay for an output
#: allowance at least this much larger than the one that was cut off.
_MIN_OUTPUT_GROWTH = 1.25

#: A second opinion is only worth asking for when the passages that were read
#: mention at least this share of what the question asks about.
_SECOND_OPINION_COVERAGE = 0.6

#: Provider failures where another model tier may still work.
RECOVERABLE_ERRORS = frozenset(
    {
        "rate_limit",
        "request_too_large",
        "timeout",
        "server_error",
        "model_unavailable",
        "empty_response",
        "bad_response",
        "unknown",
    }
)
#: A tier that fails in one of these ways is not called again in the same
#: request, whether it was answering or verifying. That is what stops the
#: router from repeating a call that has just failed.
TIER_UNAVAILABLE_ERRORS = RECOVERABLE_ERRORS


class Escalator:
    """Decides whether to accept an answer, escalate, fall back, or stop."""

    def __init__(self, settings: Optional[Settings] = None, retriever: Optional[Any] = None) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            retriever: Used to look for passages that were not read when an
                answer says the documents lack the information. Without one,
                that wider look is skipped.
        """
        self.settings: Settings = settings or get_settings()
        self.retriever = retriever

    def decide(
        self,
        request: QueryRequest,
        estimate: ComplexityEstimate,
        graph: ComputationGraph,
        execution: ExecutionResult,
        confidence: ConfidenceScore,
        attempt: int,
        spent_cost_usd: float,
        spent_latency_ms: float,
        spent_tokens: int,
        budget: Optional[BudgetConstraints] = None,
        unavailable_tiers: Iterable[ModelTier] = (),
        history: Sequence[AttemptRecord] = (),
    ) -> EscalationDecision:
        """Return the next action.

        Args:
            request: The original request (for ``force_tier``).
            estimate: The complexity estimate (kept for logging and future rules).
            graph: The graph that was just executed.
            execution: Its result (token counts are used to price the next attempt).
            confidence: The confidence check on that result.
            attempt: Which attempt just finished (1 = first).
            spent_cost_usd / spent_latency_ms / spent_tokens: Totals so far
                for the whole query, including earlier attempts.
            budget: Limits for the whole query. ``None`` fields mean no limit.
            unavailable_tiers: Tiers whose model failed earlier in this request.
            history: The earlier attempts of this request, oldest first.
        """
        current_tier = graph.get_node(graph.output_node_id).tier or ModelTier.SMALL
        has_verifier = any(node.node_type is NodeType.VERIFIER for node in graph.nodes)
        unavailable: Set[ModelTier] = set(unavailable_tiers)
        answer = next(
            (node for node in execution.node_results if node.node_id == graph.output_node_id),
            None,
        )

        def stop(action: EscalationAction, why: TerminationReason, reason: str) -> EscalationDecision:
            return EscalationDecision(
                action=action,
                reason=reason,
                attempt=attempt,
                from_tier=current_tier,
                termination_reason=why,
            )

        # 1. Confident enough, and nothing blocks acceptance: done.
        if confidence.passed:
            return stop(
                EscalationAction.ACCEPT,
                TerminationReason.CONFIDENCE_MET,
                f"Confidence {confidence.overall:.2f} meets the {confidence.threshold:.2f} threshold.",
            )

        # 2. The question needs documents that do not exist. No model can fix that.
        if confidence.insufficient_grounding:
            return stop(
                EscalationAction.TERMINATE,
                TerminationReason.INSUFFICIENT_GROUNDING,
                "The question depends on the knowledge base and no relevant passage was found. "
                "A stronger model would not change that.",
            )

        failed = not execution.success

        # 2b. Passages were read and the answer says they do not hold the
        # information. That is missing evidence, not a weak model.
        if confidence.evidence_missing and not failed:
            return self._evidence_decision(
                request,
                estimate,
                execution,
                confidence,
                attempt,
                current_tier,
                self._higher_tier(current_tier, unavailable),
                history,
                budget,
                spent_cost_usd,
                spent_latency_ms,
                spent_tokens,
            )

        kind = (answer.error_kind if answer is not None else None) or "unknown"
        if failed:
            problem = f"The {current_tier.value} model gave no answer ({self._error_of(answer, execution)})"
            # 3. The call was refused by the budget guard: nothing cheaper was planned.
            if kind == "budget":
                return stop(EscalationAction.TERMINATE, TerminationReason.BUDGET_EXHAUSTED, problem + ".")
            # 4. A failure that every model would repeat (bad key, no network, bad request).
            if kind not in RECOVERABLE_ERRORS:
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.ERROR,
                    f"{problem}. Another model would fail the same way, so nothing was retried.",
                )
            unavailable.add(current_tier)
        else:
            problem = self._describe_problem(confidence)

        # 5. The caller fixed the model, so there is nothing to move to.
        if request.force_tier is not None:
            return stop(
                EscalationAction.TERMINATE,
                TerminationReason.ERROR if failed else TerminationReason.NO_HIGHER_TIER,
                f"{problem}, but the model is fixed by the request.",
            )

        # 6. Attempt limit (escalations and fallbacks share it).
        max_escalations = self.settings.budget.max_escalations
        if attempt - 1 >= max_escalations:
            return stop(
                EscalationAction.TERMINATE,
                TerminationReason.MAX_ESCALATIONS_REACHED,
                f"{problem}, but the limit of {max_escalations} further attempts is reached.",
            )

        # 7. Budget already spent.
        exhausted = self._exhausted(budget, spent_cost_usd, spent_latency_ms, spent_tokens)
        if exhausted:
            return stop(
                EscalationAction.TERMINATE,
                TerminationReason.BUDGET_EXHAUSTED,
                f"{problem}, but the {exhausted} budget is used up.",
            )

        higher = self._higher_tier(current_tier, unavailable)
        allowed = (answer.output_allowance if answer is not None else None) or 0

        # 8. The model was unavailable: move up if possible, otherwise fall back.
        if failed:
            if (
                kind == "empty_response"
                and higher is not None
                and allowed
                and self.settings.output_cap(higher) < allowed
            ):
                # The reply was all hidden reasoning. A stronger model that
                # accepts fewer output tokens would run out the same way.
                problem += (
                    f"; the {higher.value} model accepts fewer output tokens "
                    f"({self.settings.output_cap(higher)}) than were already allowed ({allowed})"
                )
                higher = None
            if higher is not None:
                return self._retry(
                    EscalationAction.ESCALATE,
                    f"{problem}: move to the {higher.value} model with a verifier.",
                    attempt,
                    current_tier,
                    higher,
                )
            lower = self._lower_tier(current_tier, unavailable)
            if lower is None:
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.ERROR,
                    f"{problem}, and no other model is available.",
                )
            return self._retry(
                EscalationAction.FALLBACK,
                f"{problem}: fall back to the {lower.value} model with a verifier.",
                attempt,
                current_tier,
                lower,
            )

        # 9. What would a stronger attempt look like?
        cap = self.settings.output_cap(current_tier)
        at_output_limit = (
            answer is not None
            and answer.output_allowance is not None
            and answer.output_allowance >= cap
        )
        more_output = confidence.incomplete
        next_tier = higher
        add_verification = True
        if (
            confidence.incomplete
            and higher is not None
            and allowed
            and self.settings.output_cap(higher) <= allowed
        ):
            # The answer ran out of room. The stronger model accepts no more
            # output than this one was given, so moving up cannot finish it.
            if allowed < cap:
                next_tier = current_tier
                add_verification = has_verifier
                plan = (
                    f"keep the {current_tier.value} model and give it a larger output allowance "
                    f"(the {higher.value} model accepts at most "
                    f"{self.settings.output_cap(higher)} output tokens, no more than the "
                    f"{allowed} already allowed)"
                )
            else:
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.NO_HIGHER_TIER,
                    f"{problem}. The {current_tier.value} model already had its largest output "
                    f"allowance ({cap} tokens) and the {higher.value} model accepts no more "
                    f"({self.settings.output_cap(higher)}), so another attempt would be cut off "
                    "as well.",
                )
        elif next_tier is None:
            next_tier = current_tier
            if confidence.incomplete and at_output_limit:
                # Asking again cannot produce a longer answer.
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.NO_HIGHER_TIER,
                    f"{problem}. The {current_tier.value} model already had its largest output "
                    f"allowance ({cap} tokens), so another attempt would be cut off as well.",
                )
            if not has_verifier:
                plan = f"keep the {current_tier.value} model and add a verifier"
            elif confidence.blockers:
                # The strongest route was used, but its answer could not be
                # accepted (verifier failed, or the answer was cut off). That
                # can be recovered by running the same route again.
                plan = f"run the {current_tier.value} model and its verifier again"
            else:
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.NO_HIGHER_TIER,
                    f"{problem}, and the strongest available model with a verifier has "
                    "already been tried.",
                )
        else:
            plan = f"move from the {current_tier.value} to the {next_tier.value} model with a verifier"
        if more_output and "larger output allowance" not in plan:
            plan += ", with a larger output allowance where the model permits it"

        # 10. Can the budget pay for it? A cut-off answer needs a longer one:
        #     if what is left cannot pay for more room than was already
        #     given, the retry would be cut off at the same place.
        if (
            more_output
            and allowed
            and answer is not None
            and budget is not None
            and budget.max_cost_usd is not None
        ):
            longer = max_call_cost(
                self.settings.get_model(next_tier),
                answer.usage.prompt_tokens,
                math.ceil(allowed * _MIN_OUTPUT_GROWTH),
            )
            if spent_cost_usd + longer > budget.max_cost_usd:
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.BUDGET_EXHAUSTED,
                    f"{problem}. What is left of the ${budget.max_cost_usd:.5f} cost budget "
                    f"cannot pay for an answer longer than the {allowed} output tokens that "
                    f"were cut off (that needs about ${longer:.5f}), so another attempt would "
                    "be cut off as well.",
                )

        #     Otherwise price the same number of tokens on the next tier.
        if budget is not None and budget.max_cost_usd is not None:
            next_cost = self.settings.get_model(next_tier).estimate_cost(
                execution.usage.prompt_tokens, execution.usage.completion_tokens
            )
            if spent_cost_usd + next_cost > budget.max_cost_usd:
                return stop(
                    EscalationAction.TERMINATE,
                    TerminationReason.BUDGET_EXHAUSTED,
                    f"{problem}, but another attempt (about ${next_cost:.5f}) would exceed the "
                    f"${budget.max_cost_usd:.5f} cost budget.",
                )

        return self._retry(
            EscalationAction.ESCALATE,
            f"{problem}: {plan}.",
            attempt,
            current_tier,
            next_tier,
            more_output_tokens=more_output,
            add_verification=add_verification,
        )

    # ------------------------------------------------------------------ #
    # Missing evidence
    # ------------------------------------------------------------------ #

    def _evidence_decision(
        self,
        request: QueryRequest,
        estimate: ComplexityEstimate,
        execution: ExecutionResult,
        confidence: ConfidenceScore,
        attempt: int,
        current_tier: ModelTier,
        higher: Optional[ModelTier],
        history: Sequence[AttemptRecord],
        budget: Optional[BudgetConstraints],
        spent_cost_usd: float,
        spent_latency_ms: float,
        spent_tokens: int,
    ) -> EscalationDecision:
        """Decide what to do with an answer that says the passages lack the information."""
        documents = [
            document
            for result in execution.node_results
            if result.node_type is NodeType.RETRIEVAL
            for document in result.documents
        ]
        coverage = term_coverage(
            request.query,
            [document.content for document in documents],
            self.settings.rag.subject_terms,
        )
        said = (
            "The answer covers part of the question and says the passages it read do not "
            "hold the rest"
            if confidence.partial
            else "The answer says the passages it read do not hold the information"
        )
        if coverage.missing:
            said += f" (not mentioned in them: {', '.join(coverage.missing)})"

        def stop(why: str) -> EscalationDecision:
            return EscalationDecision(
                action=EscalationAction.TERMINATE,
                reason=f"{said}. {why}",
                attempt=attempt,
                from_tier=current_tier,
                termination_reason=TerminationReason.INSUFFICIENT_GROUNDING,
            )

        # Both extra steps happen at most once per request, and never both.
        if any(r.decision.widen_retrieval or r.decision.second_opinion for r in history):
            earlier = "more passages" if any(r.decision.widen_retrieval for r in history) else (
                "a stronger model"
            )
            return stop(
                f"That is the second reading with the same result (the retry used {earlier}), "
                "so the information is treated as missing from the knowledge base."
            )
        if attempt - 1 >= self.settings.budget.max_escalations:
            return stop("The limit on further attempts is reached.")
        exhausted = self._exhausted(budget, spent_cost_usd, spent_latency_ms, spent_tokens)
        if exhausted:
            return stop(f"The {exhausted} budget is used up.")

        def affordable(tier: ModelTier) -> bool:
            if budget is None or budget.max_cost_usd is None:
                return True
            next_cost = self.settings.get_model(tier).estimate_cost(
                execution.usage.prompt_tokens, execution.usage.completion_tokens
            )
            return spent_cost_usd + next_cost <= budget.max_cost_usd

        # 1. A wider look: unread passages mention what the read ones did not.
        unread = self._unread_passages(request, documents, coverage.missing)
        if unread and affordable(current_tier):
            return EscalationDecision(
                action=EscalationAction.ESCALATE,
                reason=(
                    f"{said}, but {len(unread)} passage(s) that were not read do mention "
                    "what the question asks about: the same model reads more passages once."
                ),
                attempt=attempt,
                from_tier=current_tier,
                to_tier=current_tier,
                widen_retrieval=True,
            )

        # 2. A second opinion: the passages cover the question, and it needs
        #    reasoning, so the smaller model may have failed to combine them.
        if (
            higher is not None
            and request.force_tier is None
            and estimate.level is not ComplexityLevel.SIMPLE
            and coverage.share >= _SECOND_OPINION_COVERAGE
            and affordable(higher)
        ):
            return EscalationDecision(
                action=EscalationAction.ESCALATE,
                reason=(
                    f"{said}, yet they mention {len(coverage.covered)} of the "
                    f"{len(coverage.terms)} things the question asks about and the question "
                    f"needs reasoning: the {higher.value} model reads the same passages once."
                ),
                attempt=attempt,
                from_tier=current_tier,
                to_tier=higher,
                second_opinion=True,
            )

        # 3. Missing evidence. A stronger model would read the same passages.
        if not documents or coverage.share < _SECOND_OPINION_COVERAGE:
            why = "No passage that was not read mentions the missing terms either"
        elif estimate.level is ComplexityLevel.SIMPLE:
            why = "It is a simple look-up and no unread passage adds anything"
        else:
            why = "No stronger model or unread passage is available to check it again"
        return stop(f"{why}, so a stronger model would only repeat this answer at a higher cost.")

    def _unread_passages(
        self,
        request: QueryRequest,
        read: Sequence[RetrievedDocument],
        missing_terms: Sequence[str],
    ) -> List[RetrievedDocument]:
        """Relevant passages that were not read and mention a term the read ones lack."""
        if self.retriever is None or not missing_terms or not request.allow_retrieval:
            return []
        try:
            wide = self.retriever.retrieve(
                request.query, top_k=self.settings.rag.wide_top_k, **request.retrieval_scope()
            )
        except Exception:  # noqa: BLE001 - a broken index must not stop routing
            return []
        seen = {document.doc_id for document in read}
        wanted = set(missing_terms)
        return [
            document
            for document in wide
            if document.doc_id not in seen and wanted & set(keyword_terms(document.content))
        ]

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _retry(
        action: EscalationAction,
        reason: str,
        attempt: int,
        from_tier: ModelTier,
        to_tier: ModelTier,
        more_output_tokens: bool = False,
        add_verification: bool = True,
    ) -> EscalationDecision:
        return EscalationDecision(
            action=action,
            reason=reason,
            attempt=attempt,
            from_tier=from_tier,
            to_tier=to_tier,
            add_verification=add_verification,
            more_output_tokens=more_output_tokens,
        )

    @staticmethod
    def _higher_tier(tier: ModelTier, unavailable: Set[ModelTier]) -> Optional[ModelTier]:
        """Next stronger tier that has not failed in this request."""
        for candidate in TIER_ORDER[tier_rank(tier) + 1 :]:
            if candidate not in unavailable:
                return candidate
        return None

    @staticmethod
    def _lower_tier(tier: ModelTier, unavailable: Set[ModelTier]) -> Optional[ModelTier]:
        """Next weaker tier that has not failed in this request."""
        for candidate in reversed(TIER_ORDER[: tier_rank(tier)]):
            if candidate not in unavailable:
                return candidate
        return None

    @staticmethod
    def _error_of(answer: Optional[NodeResult], execution: ExecutionResult) -> str:
        """The provider's (already redacted) error message, without a trailing full stop."""
        message = None
        if answer is not None and answer.status is not NodeStatus.SUCCESS:
            message = answer.error
        return (message or execution.error or "no details").rstrip(". ")

    @staticmethod
    def _describe_problem(confidence: ConfidenceScore) -> str:
        """Say why the answer was not accepted: a low score, a blocker, or both."""
        score = f"Confidence {confidence.overall:.2f}"
        bar = f"{confidence.threshold:.2f}"
        if not confidence.blockers:
            return f"{score} is below {bar}"
        blockers = "; ".join(confidence.blockers)
        if confidence.overall >= confidence.threshold:
            return f"{score} meets {bar}, but the answer cannot be accepted ({blockers})"
        return f"{score} is below {bar} and the answer cannot be accepted ({blockers})"

    @staticmethod
    def _exhausted(
        budget: Optional[BudgetConstraints],
        spent_cost_usd: float,
        spent_latency_ms: float,
        spent_tokens: int,
    ) -> Optional[str]:
        """Return the name of the limit that has been reached, or ``None``."""
        if budget is None:
            return None
        if budget.max_cost_usd is not None and spent_cost_usd >= budget.max_cost_usd:
            return "cost"
        if budget.max_latency_ms is not None and spent_latency_ms >= budget.max_latency_ms:
            return "latency"
        if budget.max_total_tokens is not None and spent_tokens >= budget.max_total_tokens:
            return "token"
        return None
