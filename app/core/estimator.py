"""Stage 1 - Complexity Estimator.

Decides how much computation a query deserves *before* any expensive model
runs. It is a hybrid:

1. **Rules (always, about 1 ms).** Text signals - length, reasoning words
   such as "compare" or "step by step", code words, multi-part questions -
   are added up into a 0-1 complexity score. The risk level comes from
   ``app/core/risk.py``: keyword groups per domain, plus a local classifier
   of the query's meaning (advice to act on, or a general explanation?)
   trained on example requests (no model call).
2. **Knowledge-base probe (local, free).** The retriever reports how similar
   the best indexed passage is to the query (cosine similarity, 0-1).
   Retrieval is used only when that score reaches ``rag.min_relevance``, so
   an unrelated passage is never pasted into a prompt.
   The estimator also notes whether the question *depends* on the documents
   (it names the documented subject, or says "according to our docs"). Such
   a question cannot be answered from general knowledge alone.
3. **Small-model tie-break (only where it pays).** If the rule score lands
   close to the moderate/complex cut-off, the small model classifies the
   query and its verdict is blended in: a wrong level there costs a
   large-model call. It is not asked at the simple/moderate cut-off (the call
   costs about as much as trying the small model, and the confidence check
   catches a weak answer), nor for a high-risk query (that route is already
   the strongest). Near the lower cut-off a medium-risk query is simply
   treated as moderate, at no cost.
   The same call is made when the local risk check is not sure whether a
   request asks for advice to act on. One call answers both questions, so a
   query never pays for two; its verdict can raise the risk, never lower it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.components.tools import TOOL_REGISTRY
from app.config import ModelTier, Settings, get_settings, tier_rank
from app.core.budgeting import max_call_cost
from app.core.risk import RiskDetector
from app.models.schemas import (
    ComplexityEstimate,
    ComplexityLevel,
    KnowledgeScope,
    NodeStatus,
    QueryRequest,
    RiskLevel,
    TokenUsage,
)
from app.utils.helpers import Timer, estimate_tokens

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Rule tables
# --------------------------------------------------------------------------- #

#: Each pattern that matches adds to the "reasoning" signal.
_REASONING_PATTERNS: List[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bcompar(e|es|ing|ison)\b",
        r"\bcontrast\b",
        r"\banaly[sz](e|es|ing|is)\b",
        r"\bevaluat(e|es|ing|ion)\b",
        r"\bassess(ment)?\b",
        r"\bcritique\b",
        r"\bjustify\b",
        r"\bexplain\b",
        r"\bwhy\b",
        r"\btrade-?offs?\b",
        r"\bpros and cons\b",
        r"\bstep[- ]by[- ]step\b",
        r"\bdesign\b",
        r"\barchitect(ure)?\b",
        r"\bstrateg(y|ies)\b",
        r"\boptimi[sz](e|ation)\b",
        r"\bprove\b",
        r"\bderive\b",
        r"\bimplications?\b",
        r"\brecommend(ation)?\b",
        r"\bwhich (is|one is|would be) (better|best)\b",
        r"\bshould (i|we)\b",
        r"\b(versus|vs)\b",
        r"\bdifferences? between\b",
        r"\broot cause\b",
        r"\bin detail\b",
        r"\bcomprehensive\b",
    )
]

_CODE_PATTERN = re.compile(
    r"\b(code|function|python|javascript|typescript|java|sql|regex|algorithm|implement"
    r"|script|class|bug|debug|refactor|unit tests?|stack trace|compile)\b|```",
    re.IGNORECASE,
)

#: Signs that the query asks for several things.
_MULTI_PART_PATTERN = re.compile(
    r"\b(and then|also|additionally|furthermore|as well as|after that|finally)\b|;|\n\s*(?:[-*]|\d+[.)])",
    re.IGNORECASE,
)

#: Time-sensitive wording. The models' knowledge has a cut-off date.
_FRESHNESS_PATTERN = re.compile(
    r"\b(latest|newest|current|currently|today|this (week|month|year)|recent|recently|right now|up[- ]to[- ]date)\b",
    re.IGNORECASE,
)

_SMALLTALK_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|bye|goodbye)\b[\s!.,]*$",
    re.IGNORECASE,
)

#: Wording that says the answer must come from the user's own documents.
_DOCUMENT_REFERENCE_PATTERN = re.compile(
    r"\b(according to|based on|as per|per|in|from) (the|our|my|your|this|these|company) "
    r"(docs?|documents?|documentation|knowledge base|polic(y|ies)|handbook|manual|guide"
    r"|contract|agreement|files?|sla)\b"
    r"|\b(our|my|the company'?s) (plans?|pricing|polic(y|ies)|sla|contract|account"
    r"|subscription|documentation|docs?)\b",
    re.IGNORECASE,
)

#: Wording that points at a file the user uploaded. Only used when the
#: request reads uploaded documents.
_UPLOAD_REFERENCE_PATTERN = re.compile(
    r"\b(the|my|this|these|those|our|your) "
    r"((uploaded|attached|provided|above|given|custom) )?"
    r"(docs?|documents?|files?|pdfs?|uploads?|reports?|papers?|attachments?|notes|texts?)\b"
    r"|\b(uploaded|attached) (docs?|documents?|files?|pdfs?|reports?|papers?)\b",
    re.IGNORECASE,
)

#: How much each signal contributes to the complexity score.
_LENGTH_WEIGHT = 0.25  # long queries
_REASONING_STEP = 0.15  # per reasoning pattern matched ...
_REASONING_CAP = 0.75  # ... up to this much
_CODE_WEIGHT = 0.25  # asks for code
_MULTI_PART_STEP = 0.10  # per extra part ...
_MULTI_PART_CAP = 0.30  # ... up to this much

#: Query length (in words) where the length signal starts and where it maxes out.
_SHORT_QUERY_WORDS = 8
_LONG_QUERY_WORDS = 60

#: Rough answer length per level, used to estimate cost before running.
_OUTPUT_TOKENS = {
    ComplexityLevel.SIMPLE: 150,
    ComplexityLevel.MODERATE: 400,
    ComplexityLevel.COMPLEX: 900,
}
_CODE_EXTRA_OUTPUT_TOKENS = 250

_TIER_FOR_LEVEL = {
    ComplexityLevel.SIMPLE: ModelTier.SMALL,
    ComplexityLevel.MODERATE: ModelTier.MEDIUM,
    ComplexityLevel.COMPLEX: ModelTier.LARGE,
}

_RISK_ORDER = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]

#: Output allowance of the tie-break call, and the share of the cost budget
#: it may use at most. With less budget than that, the rules decide alone.
_TIEBREAK_MAX_TOKENS = 256
_TIEBREAK_BUDGET_SHARE = 0.10

_TIEBREAK_PROMPT = """Classify the user request below. Reply with JSON only, in this form:
{{"complexity": "simple" | "moderate" | "complex", "risk": "low" | "medium" | "high"}}

- simple: a fact, definition, greeting or one-step task.
- moderate: needs some reasoning, a comparison or a short explanation.
- complex: multi-step reasoning, design, deep analysis or substantial code.
- risk is "high" only when the person may act on the answer in a real situation and a wrong
  answer could harm health, money, legal standing or safety. A general explanation of such a
  subject (how something works, its history, a definition) is not "high".

Request: \"\"\"{query}\"\"\""""


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


class ComplexityEstimator:
    """Estimates the complexity of a query before any expensive model runs."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[Any] = None,
        retriever: Optional[Any] = None,
    ) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            llm: An ``LLMClient`` for the tie-break call. Without one the
                estimator is purely rule-based.
            retriever: A ``Retriever`` for the knowledge-base probe. Without
                one, retrieval is assumed useful for non-simple queries.
        """
        self.settings: Settings = settings or get_settings()
        self.llm = llm
        self.retriever = retriever
        #: Uses the retriever's embedding model when it has one.
        self.risk = RiskDetector(self.settings, embedder=retriever)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def estimate(self, request: QueryRequest) -> ComplexityEstimate:
        """Return a complexity estimate for the request."""
        query = request.query
        cost_usd = 0.0
        usage = TokenUsage()
        method = "rules"
        notes: List[str] = []

        with Timer() as timer:
            # 1. Rules.
            signals = self.rule_signals(query)
            score = self.rule_score(signals)
            smalltalk = bool(_SMALLTALK_PATTERN.match(query))
            assessment = (
                RiskDetector(self.settings).assess(query) if smalltalk else self.risk.assess(query)
            )
            risk = assessment.level
            if assessment.reason:
                notes.append(f"{risk.value} risk: {assessment.reason}")

            # 2. One small-model call, at most, and only when it can change
            #    the route enough to pay for itself: the score is near a
            #    cut-off, or the local risk check could not tell whether the
            #    request asks for advice to act on.
            near_cutoff = self._is_uncertain(score, risk)
            unclear_risk = (
                assessment.unclear
                and self.llm is not None
                and self.settings.estimator.risk_llm_check
            )
            level_judged = False
            if (
                (near_cutoff or unclear_risk)
                and not smalltalk
                and self._can_afford_tiebreak(request)
            ):
                verdict = self._llm_tiebreak(query)
                if verdict is not None:
                    llm_level, llm_risk, llm_cost, llm_usage = verdict
                    if near_cutoff:
                        score = (score + self._band_midpoint(llm_level)) / 2
                        level_judged = True
                        notes.append(
                            f"score was near a cut-off, small model said '{llm_level.value}'"
                        )
                    # Keep the more cautious of the two risk levels: the
                    # model can raise the risk, never lower it.
                    risk = max(risk, llm_risk, key=_RISK_ORDER.index)
                    if unclear_risk:
                        notes.append(
                            f"the local risk check was not sure, small model said "
                            f"'{llm_risk.value}' risk"
                        )
                    cost_usd, usage, method = llm_cost, llm_usage, "rules+llm"

            level = self._level_for(score)
            if self._cautious_step_up(score, level, risk, "rules+llm" if level_judged else "rules"):
                level = ComplexityLevel.MODERATE
                notes.append(
                    "score was just under the simple/moderate cut-off and the risk is medium, "
                    "so the query is treated as moderate"
                )

            # 3. Knowledge-base probe: is there anything relevant to retrieve?
            kb_relevance, retrieval_error = (None, None) if smalltalk else self._probe(request)
            if kb_relevance is not None:
                signals["kb_relevance"] = kb_relevance

            needs_retrieval, retrieval_reason = self._needs_retrieval(
                request, level, kb_relevance, smalltalk
            )
            if retrieval_error:
                retrieval_reason = (
                    "the knowledge base could not be searched because of an error; "
                    + retrieval_reason
                )
                notes.append("the knowledge base could not be searched (retrieval error)")
            document_dependent = not smalltalk and self.is_document_dependent(
                query, request.knowledge_scope
            )
            if document_dependent and not needs_retrieval:
                notes.append(
                    "the question depends on the documents, but none is relevant enough"
                )
            needs_tools = request.allow_tools and any(
                tool.can_handle(query) for tool in TOOL_REGISTRY.values()
            )

            # Time-sensitive question with nothing in the knowledge base: the
            # model can only answer from memory, which may be out of date.
            if signals["freshness"] and not needs_retrieval and risk is RiskLevel.LOW:
                risk = RiskLevel.MEDIUM
                notes.append("asks for current information that is not in the knowledge base")

            # 4. Turn the judgement into routing decisions.
            recommended_tier = _TIER_FOR_LEVEL[level]
            if risk is RiskLevel.HIGH and tier_rank(recommended_tier) < tier_rank(ModelTier.LARGE):
                recommended_tier = ModelTier.LARGE
                notes.append("high risk, so the strongest model is used")
            needs_verification = level is ComplexityLevel.COMPLEX or risk is RiskLevel.HIGH

            output_tokens = _OUTPUT_TOKENS[level]
            if signals["code"]:
                output_tokens += _CODE_EXTRA_OUTPUT_TOKENS

        return ComplexityEstimate(
            score=round(score, 3),
            level=level,
            risk=risk,
            needs_retrieval=needs_retrieval,
            document_dependent=document_dependent,
            retrieval_reason=retrieval_reason,
            retrieval_error=retrieval_error,
            needs_tools=needs_tools,
            needs_verification=needs_verification,
            recommended_tier=recommended_tier,
            estimated_output_tokens=output_tokens,
            signals={name: round(value, 3) for name, value in signals.items()},
            reasoning=self._explain(
                signals, score, level, risk, notes, self.settings.rag.min_relevance
            ),
            estimator=method,
            latency_ms=timer.elapsed_ms,
            cost_usd=cost_usd,
            usage=usage,
        )

    # ------------------------------------------------------------------ #
    # Rules
    # ------------------------------------------------------------------ #

    @staticmethod
    def rule_signals(query: str) -> Dict[str, float]:
        """Measure the text signals, each scaled to 0-1."""
        word_count = len(re.findall(r"[A-Za-z0-9']+", query))
        length = _clamp(
            (word_count - _SHORT_QUERY_WORDS) / (_LONG_QUERY_WORDS - _SHORT_QUERY_WORDS)
        )
        reasoning_hits = sum(1 for pattern in _REASONING_PATTERNS if pattern.search(query))
        extra_questions = max(0, query.count("?") - 1)
        parts = extra_questions + len(_MULTI_PART_PATTERN.findall(query))
        return {
            "length": length,
            "reasoning": _clamp(reasoning_hits * _REASONING_STEP / _REASONING_CAP),
            "code": 1.0 if _CODE_PATTERN.search(query) else 0.0,
            "multi_part": _clamp(parts * _MULTI_PART_STEP / _MULTI_PART_CAP),
            "freshness": 1.0 if _FRESHNESS_PATTERN.search(query) else 0.0,
        }

    @staticmethod
    def rule_score(signals: Dict[str, float]) -> float:
        """Combine the signals into one 0-1 complexity score."""
        return _clamp(
            _LENGTH_WEIGHT * signals["length"]
            + _REASONING_CAP * signals["reasoning"]
            + _CODE_WEIGHT * signals["code"]
            + _MULTI_PART_CAP * signals["multi_part"]
        )

    @staticmethod
    def rule_risk(query: str) -> RiskLevel:
        """Classify risk from the keyword groups alone (no embedding)."""
        return RiskDetector().assess(query).level

    def is_document_dependent(self, query: str, scope: Optional[KnowledgeScope] = None) -> bool:
        """True when the answer must come from the indexed documents.

        Either the query names a subject the knowledge base covers
        (``rag.subject_terms``) or it refers to "our docs", "the policy" and
        so on. General-knowledge questions return False.

        ``scope`` is the knowledge base the request reads. With uploaded
        documents in it, the subjects are those of the selected documents,
        and "the uploaded file", "this document" and the like also count.
        """
        text = query.lower()
        custom = scope is not None and not scope.is_default
        if any(
            re.search(rf"\b{re.escape(term.lower())}\b", text)
            for term in (self._subject_terms(scope) if custom else self.settings.rag.subject_terms)
        ):
            return True
        if _DOCUMENT_REFERENCE_PATTERN.search(query):
            return True
        return custom and bool(_UPLOAD_REFERENCE_PATTERN.search(query))

    def _subject_terms(self, scope: KnowledgeScope) -> List[str]:
        """Subject names of the selected knowledge base, from the retriever when it knows."""
        terms = getattr(self.retriever, "subject_terms", None)
        if callable(terms):
            try:
                return list(terms(scope))
            except Exception:  # noqa: BLE001 - a broken index must not stop routing
                pass
        return list(self.settings.rag.subject_terms)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _level_for(self, score: float) -> ComplexityLevel:
        thresholds = self.settings.complexity
        if score <= thresholds.simple_max:
            return ComplexityLevel.SIMPLE
        if score <= thresholds.moderate_max:
            return ComplexityLevel.MODERATE
        return ComplexityLevel.COMPLEX

    def _band_midpoint(self, level: ComplexityLevel) -> float:
        """Return the middle of a level's score range."""
        thresholds = self.settings.complexity
        if level is ComplexityLevel.SIMPLE:
            return thresholds.simple_max / 2
        if level is ComplexityLevel.MODERATE:
            return (thresholds.simple_max + thresholds.moderate_max) / 2
        return (thresholds.moderate_max + 1.0) / 2

    def _is_uncertain(self, score: float, risk: RiskLevel = RiskLevel.LOW) -> bool:
        """True when a tie-break call is worth making for this score.

        The score must be within the margin of a cut-off the tie-break is
        used at (see ``EstimatorSettings``). A high-risk query never needs
        it: it gets the strongest model and a verifier whatever its level.
        """
        settings = self.settings
        if not settings.estimator.use_llm_tiebreak or self.llm is None:
            return False
        if risk is RiskLevel.HIGH:
            return False
        margin = settings.estimator.uncertainty_margin
        cutoffs = [settings.complexity.moderate_max]
        if settings.estimator.tiebreak_at_lower_cutoff:
            cutoffs.append(settings.complexity.simple_max)
        return any(abs(score - cutoff) <= margin for cutoff in cutoffs)

    def _cautious_step_up(
        self, score: float, level: ComplexityLevel, risk: RiskLevel, method: str
    ) -> bool:
        """Treat a borderline-simple, medium-risk query as moderate (no model call)."""
        settings = self.settings
        return (
            level is ComplexityLevel.SIMPLE
            and risk is RiskLevel.MEDIUM
            and method == "rules"
            and not settings.estimator.tiebreak_at_lower_cutoff
            and settings.complexity.simple_max - score <= settings.estimator.uncertainty_margin
        )

    def _can_afford_tiebreak(self, request: QueryRequest) -> bool:
        """The tie-break call may use at most a tenth of the query's cost budget."""
        limit = (
            request.budget.max_cost_usd if request.budget else None
        ) or self.settings.budget.max_cost_usd
        prompt_tokens = estimate_tokens(_TIEBREAK_PROMPT.format(query=request.query))
        worst = max_call_cost(
            self.settings.get_model(ModelTier.SMALL), prompt_tokens, _TIEBREAK_MAX_TOKENS
        )
        return worst <= limit * _TIEBREAK_BUDGET_SHARE

    def _llm_tiebreak(
        self, query: str
    ) -> Optional[Tuple[ComplexityLevel, RiskLevel, float, TokenUsage]]:
        """Ask the small model to classify the query. ``None`` if that fails."""
        result = self.llm.generate(
            ModelTier.SMALL,
            _TIEBREAK_PROMPT.format(query=query),
            max_output_tokens=_TIEBREAK_MAX_TOKENS,
            node_id="estimator",
            json_mode=True,
        )
        if result.status is not NodeStatus.SUCCESS or not result.output:
            return None
        try:
            data = json.loads(result.output)
            level = ComplexityLevel(str(data["complexity"]).lower())
            risk = RiskLevel(str(data.get("risk", "low")).lower())
        except (ValueError, KeyError, TypeError):
            return None  # unreadable reply: fall back to the rules
        return level, risk, result.cost_usd, result.usage

    def _probe_knowledge_base(self, request: QueryRequest) -> Optional[float]:
        """Return the relevance (0-1) of the best matching passage (see ``_probe``)."""
        return self._probe(request)[0]

    def _probe(self, request: QueryRequest) -> Tuple[Optional[float], Optional[str]]:
        """Return the relevance (0-1) of the best matching passage, and any retrieval error.

        The score is cosine similarity between the query and the passage. It
        is read without a cut-off so the real best score can be reported even
        when it is too low to use. ``None`` means the probe could not run.
        The retriever caches the query embedding, so the later retrieval step
        does not repeat the work.
        """
        if (
            self.retriever is None
            or not request.allow_retrieval
            or not self.settings.estimator.use_retrieval_probe
        ):
            return None, None
        try:
            # Which documents to look in. Empty for the default knowledge
            # base, so the calls below are then unchanged.
            scope = request.retrieval_scope()
            best = getattr(self.retriever, "best_relevance", None)
            if callable(best):
                # Hybrid ranking can put a keyword match first; the probe
                # wants the closest passage by meaning.
                return float(best(request.query, **scope)), None
            documents = self.retriever.retrieve(
                request.query, top_k=1, min_relevance=0.0, **scope
            )
        except Exception as exc:  # noqa: BLE001 - a broken index must not stop routing
            # Routing goes on, but the failure is logged and reported, never treated as
            # "nothing relevant" (see ComplexityEstimate.retrieval_error).
            logger.error("Knowledge-base probe failed: %s: %s", type(exc).__name__, exc)
            return None, f"{type(exc).__name__}: {exc}"[:300]
        return (documents[0].score if documents else 0.0), None

    def _needs_retrieval(
        self,
        request: QueryRequest,
        level: ComplexityLevel,
        kb_relevance: Optional[float],
        smalltalk: bool = False,
    ) -> Tuple[bool, str]:
        """Decide whether to retrieve, and say why in plain words."""
        if not request.allow_retrieval:
            return False, "retrieval is disabled for this request"
        if smalltalk:
            return False, "small talk needs no documents"
        if kb_relevance is not None:
            minimum = self.settings.rag.min_relevance
            scope = request.knowledge_scope
            if not scope.is_default:
                # Same decision, worded for the knowledge base that was selected.
                where = scope.description
                if kb_relevance >= minimum:
                    return True, (
                        f"best match in {where} {kb_relevance:.2f} meets the minimum {minimum:.2f}"
                    )
                if not scope.uses_default and self._scope_is_empty(scope):
                    return False, "no documents are uploaded in this session"
                return False, (
                    f"best match in {where} {kb_relevance:.2f} is below the minimum {minimum:.2f}"
                )
            if kb_relevance >= minimum:
                return True, (
                    f"best knowledge-base match {kb_relevance:.2f} meets the minimum {minimum:.2f}"
                )
            return False, (
                f"best knowledge-base match {kb_relevance:.2f} is below the minimum {minimum:.2f}"
            )
        # No probe available: follow the default templates, which retrieve
        # for everything except simple queries.
        if level is ComplexityLevel.SIMPLE:
            return False, "simple query and the knowledge base could not be checked"
        return True, "the knowledge base could not be checked, so retrieval is tried"

    def _scope_is_empty(self, scope: KnowledgeScope) -> bool:
        """True when the selected knowledge base is known to hold nothing."""
        count = getattr(self.retriever, "count_in", None)
        if not callable(count):
            return False
        try:
            return int(count(scope)) == 0
        except Exception:  # noqa: BLE001 - a broken index must not stop routing
            return False

    @staticmethod
    def _explain(
        signals: Dict[str, float],
        score: float,
        level: ComplexityLevel,
        risk: RiskLevel,
        notes: List[str],
        min_relevance: float = 0.0,
    ) -> str:
        """Write a one-line, human-readable explanation of the estimate."""
        active = [
            f"{name.replace('_', ' ')} {value:.2f}"
            for name, value in signals.items()
            if value > 0 and name != "kb_relevance"
        ]
        text = f"Score {score:.2f} -> {level.value}, {risk.value} risk."
        text += f" Signals: {', '.join(active)}." if active else " No complexity signals found."
        if "kb_relevance" in signals:
            text += (
                f" Best knowledge-base match: {signals['kb_relevance']:.2f}"
                f" (minimum to use it: {min_relevance:.2f})."
            )
        if notes:
            text += " " + "; ".join(note.capitalize() for note in notes) + "."
        return text
