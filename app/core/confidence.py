"""Stage 4 - Confidence Check.

Scores how much an answer can be trusted (0-1) and decides whether it may be
accepted. Up to four signals are combined, depending on what the route
produced:

* **Verifier agreement** - a second model's score for the answer.
* **Self-assessment** - the confidence the answering model reported.
* **Retrieval grounding** - how relevant the retrieved passages were, and
  how much of the answer (its words and its numbers) appears in them.
* **Answer quality** - plain text checks: is the answer empty, very short,
  cut off, or full of phrases such as "I'm not sure"?

The overall score is a weighted average. It is a heuristic for routing
decisions, not a calibrated probability that the answer is correct.

Three cases are kept apart for every signal:

* **Available** - it is used with its weight.
* **Intentionally unused** - the route never asked for it (a simple route
  has no verifier). It is left out, and the other weights are re-scaled.
* **Expected but missing** - the route asked for it and did not get a usable
  value (the model wrote no confidence line, the verifier call failed). It
  is counted at a neutral 0.5 and listed in ``missing_signals``, so a missing
  signal can never raise the score.

A high score is not always enough. An answer is **blocked** from normal
acceptance, whatever its score, when a high-risk query was not actually
verified or when the answer was cut off at the token limit.

This stage calls no model, so it adds no cost. The verifier's cost belongs
to the execution stage.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.components.text import keyword_terms

from app.config import Settings, get_settings
from app.models.schemas import (
    ComplexityEstimate,
    ComplexityLevel,
    ComputationGraph,
    ConfidenceScore,
    ConfidenceSignals,
    ExecutionResult,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RetrievedDocument,
    RiskLevel,
    VerifierStatus,
)

#: How much each signal counts. Unused signals are left out and the rest
#: are re-scaled, so the weights always sum to 1 over what is in play.
#: A second model's opinion counts most; a model's opinion of itself is
#: known to run high, so it counts less.
_WEIGHTS: Dict[str, float] = {
    "verifier_agreement": 0.40,
    "self_assessment": 0.25,
    "retrieval_grounding": 0.20,
    "answer_quality": 0.15,
}

#: ``error_kind`` of a verifier node that was left out because it was not
#: needed (see ``passes_without_verifier``). Not a failure.
NOT_NEEDED = "not_needed"

#: Value used for a signal that was expected but is missing or unreadable.
#: Neutral on purpose: not knowing is neither good news nor bad news.
MISSING_SIGNAL_VALUE = 0.5

#: A top passage scoring this much or more counts as fully relevant.
_STRONG_RELEVANCE = 0.60
#: Default for the lowest relevance at which passages say anything about the
#: answer. ``check`` passes ``rag.min_relevance`` instead, so retrieval and
#: grounding always use the same cut-off.
_MIN_RELEVANCE_FOR_GROUNDING = 0.35
#: Blocker text for a document-dependent question with no relevant passage.
_NO_GROUNDING = "the question depends on the knowledge base, but no relevant passage was found"
#: Start of the blocker for an answer that covers only part of the question.
PARTIAL_ANSWER = "part of the question is not answered"

#: Where an answer is cut into pieces to tell the part that answers from the
#: part that says it cannot: sentence ends, line breaks, and "but"/"however".
_PIECE_SPLIT = re.compile(
    r"(?<=[.!?;])\s+|\n+|,?\s+\b(?:but|however|although|though)\b,?\s+", re.IGNORECASE
)
_LIST_MARKER = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
#: The answering part must hold at least this many content words to count.
#: "Please contact support." after a refusal is not an answer.
_MIN_SUPPORTED_TERMS = 5
_MAX_QUOTED_CHARS = 200

#: An answer that says it does not know cannot score above this overall.
_NO_ANSWER_CAP = 0.40
_NO_ANSWER_QUALITY = 0.20
#: An answer that was cut off cannot score above this on quality.
_INCOMPLETE_QUALITY_CAP = 0.50

#: The answer admits it could not answer. The second and third lines only
#: match when the *context* is the thing lacking ("the context does not
#: mention ..."), so a normal sentence such as "the Starter plan does not
#: include backups" is not mistaken for a non-answer.
_NO_ANSWER_PATTERN = re.compile(
    r"\b(i (do not|don't) know|i (cannot|can't|am unable to) (answer|determine|find|say)"
    r"|(context|passages?|documents?|sources?|provided (information|text))\b[^.]{0,40}"
    r"\b(does not|doesn't|do not|don't)\b[^.]{0,20}\b(contain|include|mention|provide|specify|say|cover|state)"
    r"|not (enough|sufficient) information|no (relevant )?information|unable to determine"
    r"|cannot be determined|not (mentioned|specified|stated|provided) in)\b",
    re.IGNORECASE,
)
#: Softer hedging. Each distinct phrase lowers the quality score a little.
_HEDGE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bi('m| am) not (sure|certain)\b",
        r"\bi (think|believe|guess|assume)\b",
        r"\b(probably|possibly|perhaps|presumably)\b",
        r"\b(might|may|could) be\b",
        r"\bit('s| is) unclear\b",
        r"\bas far as i know\b",
        r"\bnot (entirely|completely|fully) (sure|certain|clear)\b",
        r"\bhard to say\b",
    )
]
_HEDGE_PENALTY = 0.15
_MAX_HEDGE_PENALTY = 0.45

#: Answers shorter than this (characters) are suspicious for non-simple queries.
_MIN_ANSWER_CHARS = {ComplexityLevel.MODERATE: 40, ComplexityLevel.COMPLEX: 120}
_SHORT_ANSWER_PENALTY = 0.30

_WORD = re.compile(r"[a-z]{4,}")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_STOPWORDS = frozenset(
    "that this with from have will your they their there which would about what when where "
    "been were than then them into only also more most some such each other does must "
    "should could answer question context according based".split()
)

#: Why a required verification did not happen, in words.
_VERIFIER_PROBLEMS: Dict[VerifierStatus, str] = {
    VerifierStatus.NOT_USED: "no verifier ran",
    VerifierStatus.FAILED: "the verifier call failed",
    VerifierStatus.NO_SCORE: "the verifier gave no readable score",
}


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def valid_signal(value: object) -> Optional[float]:
    """Return ``value`` if it is a finite number from 0 to 1, otherwise ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


@dataclass(frozen=True)
class AnswerParts:
    """An answer split into what it answers and what it says it cannot answer."""

    #: The pieces that answer, joined. The whole answer when nothing is refused.
    supported: str
    #: The pieces that say something could not be answered, as written.
    unsupported: List[str]
    #: True when both exist: part is answered, part is declared unanswerable.
    partial: bool


class ConfidenceChecker:
    """Estimates confidence in the answer produced by one attempt."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings: Settings = settings or get_settings()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def check(
        self,
        request: QueryRequest,
        estimate: ComplexityEstimate,
        graph: ComputationGraph,
        result: ExecutionResult,
    ) -> ConfidenceScore:
        """Return a confidence score for the attempt's answer."""
        threshold = self.threshold_for(estimate.risk)
        verification_required = self.verification_required(estimate)
        if not result.success or not result.answer:
            return ConfidenceScore(
                overall=0.0,
                threshold=threshold,
                method="none",
                reasoning=f"No answer was produced: {result.error or 'unknown error'}",
                verification_required=verification_required,
            )

        by_type: Dict[NodeType, NodeResult] = {node.node_type: node for node in result.node_results}
        answer_node = next(
            node for node in result.node_results if node.node_id == graph.output_node_id
        )
        verifier_node = by_type.get(NodeType.VERIFIER)
        retrieval_node = by_type.get(NodeType.RETRIEVAL)
        incomplete = answer_node.incomplete

        #: What goes into the average, and which of those are stand-in values.
        used: Dict[str, float] = {}
        missing: List[str] = []

        # --- Self-assessment: every answering model is asked for it. ----
        self_assessment = valid_signal(answer_node.signals.get("self_confidence"))
        if self_assessment is None:
            missing.append("self_assessment")
        used["self_assessment"] = (
            MISSING_SIGNAL_VALUE if self_assessment is None else self_assessment
        )

        # --- Verifier: unused, valid, failed, or replied without a score. ----
        verifier_status = self.verifier_status(verifier_node)
        verifier_agreement = (
            valid_signal(verifier_node.signals.get("verifier_score"))
            if verifier_node is not None and verifier_status is VerifierStatus.VALID
            else None
        )
        if verifier_agreement is not None:
            used["verifier_agreement"] = verifier_agreement
        elif verifier_status is not VerifierStatus.NOT_USED or verification_required:
            # A verifier was part of the route (or had to be) and gave nothing usable.
            missing.append("verifier_agreement")
            used["verifier_agreement"] = MISSING_SIGNAL_VALUE
        # Otherwise the route has no verifier by design: leave the signal out.

        # --- Does the answer say it cannot answer, in whole or in part? ----
        parts = self.split_abstention(result.answer)
        abstained = bool(parts.unsupported)
        # A partial answer is scored on the part that answers: the sentence
        # that honestly names the gap must not drag the rest down.
        scored_text = parts.supported if parts.partial else result.answer

        # --- Retrieval grounding: only when passages were retrieved. ----
        grounding = (
            self.retrieval_grounding(scored_text, retrieval_node, self.settings.rag.min_relevance)
            if retrieval_node
            else None
        )
        # A question about the documents, answered without any relevant passage.
        has_passages = (
            retrieval_node is not None
            and retrieval_node.status is NodeStatus.SUCCESS
            and bool(retrieval_node.documents)
        )
        insufficient_grounding = estimate.document_dependent and not has_passages
        if grounding is not None:
            used["retrieval_grounding"] = grounding

        # --- Answer quality: always available. ----
        quality = self.answer_quality(scored_text, estimate.level)
        if incomplete:
            quality = min(quality, _INCOMPLETE_QUALITY_CAP)
        used["answer_quality"] = quality

        total_weight = sum(_WEIGHTS[name] for name in used)
        overall = sum(_WEIGHTS[name] * value for name, value in used.items()) / total_weight

        notes: List[str] = []
        if quality <= _NO_ANSWER_QUALITY:
            overall = min(overall, _NO_ANSWER_CAP)
            notes.append("capped because the answer says it could not answer the question")
        if parts.partial:
            notes.append(
                "scored on the part that answers; the answer says the rest is not available"
            )
        overall = round(_clamp(overall), 3)

        # --- Reasons the answer may not be accepted whatever its score. ----
        blockers: List[str] = []
        if verification_required and verifier_status is not VerifierStatus.VALID:
            blockers.append(
                "this high-risk query must be verified, but "
                + _VERIFIER_PROBLEMS[verifier_status]
            )
        if incomplete:
            blockers.append("the answer was cut off at the output token limit")
        if insufficient_grounding:
            blockers.append(_NO_GROUNDING)
        if parts.partial:
            quoted = " ".join(parts.unsupported)
            if len(quoted) > _MAX_QUOTED_CHARS:
                quoted = quoted[: _MAX_QUOTED_CHARS - 3].rstrip() + "..."
            blockers.append(f'{PARTIAL_ANSWER}: the answer itself says "{quoted}"')

        return ConfidenceScore(
            overall=overall,
            threshold=threshold,
            signals=ConfidenceSignals(
                self_assessment=self_assessment,
                verifier_agreement=verifier_agreement,
                retrieval_grounding=grounding,
                answer_quality=quality,
            ),
            method=(
                "weighted average of "
                + ", ".join(name.replace("_", " ") for name in _WEIGHTS if name in used)
                + (
                    f"; missing signals counted as {MISSING_SIGNAL_VALUE:.2f}"
                    if missing
                    else ""
                )
            ),
            reasoning=self._explain(used, missing, overall, threshold, notes, blockers),
            missing_signals=missing,
            verification_required=verification_required,
            verifier_status=verifier_status,
            incomplete=incomplete,
            insufficient_grounding=insufficient_grounding,
            abstained=abstained,
            partial=parts.partial,
            unsupported_parts=list(parts.unsupported),
            # Passages were read and the answer says they do not hold it
            # (all of it, or the part it could not answer).
            evidence_missing=abstained and has_passages,
            blockers=blockers,
        )

    def passes_without_verifier(
        self,
        answer_node: NodeResult,
        retrieval_node: Optional[NodeResult],
        level: ComplexityLevel,
        threshold: float,
    ) -> Tuple[bool, str]:
        """Would this answer be accepted on its own signals, with room to spare?

        Used for verifiers that are not mandatory: a second model call is
        only worth its cost when it can change the decision. Two conditions,
        both required:

        * the retrieved passages back the answer (grounding at or above
          ``confidence.verifier_skip_grounding``). This is evidence that
          does not come from the answering model. An answer from the model's
          own knowledge, or one with figures the passages do not contain,
          never qualifies;
        * the score on the remaining signals, with the same weights as
          ``check``, clears the acceptance bar with a margin.

        Returns ``(True, why)`` when the verifier may be left out and
        ``(False, why)`` when it should run.
        """
        answer = answer_node.output or ""
        limits = self.settings.confidence
        self_assessment = valid_signal(answer_node.signals.get("self_confidence"))
        if self_assessment is None:
            return False, "the answer reported no usable confidence"
        grounding = (
            self.retrieval_grounding(answer, retrieval_node, self.settings.rag.min_relevance)
            if retrieval_node is not None
            else None
        )
        if grounding is None:
            return False, "no retrieved passage backs the answer, only the model's own confidence"
        if grounding < limits.verifier_skip_grounding:
            return False, (
                f"the passages back the answer only {grounding:.2f} "
                f"(needed {limits.verifier_skip_grounding:.2f})"
            )
        used: Dict[str, float] = {
            "self_assessment": self_assessment,
            "retrieval_grounding": grounding,
            "answer_quality": self.answer_quality(answer, level),
        }
        score = sum(_WEIGHTS[name] * value for name, value in used.items()) / sum(
            _WEIGHTS[name] for name in used
        )
        bar = threshold + limits.verifier_skip_margin
        if score >= bar:
            return True, (
                f"the retrieved passages back the answer ({grounding:.2f}) and it already "
                f"scores {score:.2f} without a verifier (accepted from {threshold:.2f})"
            )
        return False, f"the answer scores {score:.2f} without a verifier, below {bar:.2f}"

    def threshold_for(self, risk: RiskLevel) -> float:
        """High-risk queries must clear a higher bar."""
        thresholds = self.settings.confidence
        return thresholds.accept_high_risk if risk is RiskLevel.HIGH else thresholds.accept

    @staticmethod
    def verification_required(estimate: ComplexityEstimate) -> bool:
        """High-risk queries may only be accepted after a verifier has scored the answer."""
        return estimate.risk is RiskLevel.HIGH

    @staticmethod
    def verifier_status(verifier_node: Optional[NodeResult]) -> VerifierStatus:
        """Classify what the verifier did in this attempt."""
        if verifier_node is None:
            return VerifierStatus.NOT_USED
        if verifier_node.status is NodeStatus.SKIPPED and verifier_node.error_kind == NOT_NEEDED:
            # An optional verifier that was left out on purpose.
            return VerifierStatus.NOT_USED
        if verifier_node.status is not NodeStatus.SUCCESS:
            return VerifierStatus.FAILED  # the call failed, or it was skipped
        if valid_signal(verifier_node.signals.get("verifier_score")) is None:
            return VerifierStatus.NO_SCORE
        return VerifierStatus.VALID

    # ------------------------------------------------------------------ #
    # Signals
    # ------------------------------------------------------------------ #

    @staticmethod
    def is_abstention(answer: str) -> bool:
        """True when the answer says it cannot answer the question, or part of it."""
        return bool(_NO_ANSWER_PATTERN.search(answer.strip()))

    @staticmethod
    def split_abstention(answer: str) -> AnswerParts:
        """Separate what an answer answers from what it says it cannot answer.

        ``"The Pro plan allows 600 requests per minute. The documents do not
        mention a webhook limit."`` answers one thing and declares another
        unanswerable. Treating the whole of it as a non-answer throws away
        the supported half; treating it as a full answer hides the gap. The
        answer is cut into sentences (and at "but"/"however"); a piece that
        matches the non-answer wording is *unsupported*, the rest is
        *supported*. It is a partial answer only when the supported pieces
        hold real content, not a closing "Please contact support."
        """
        text = answer.strip()
        if not _NO_ANSWER_PATTERN.search(text):
            return AnswerParts(supported=text, unsupported=[], partial=False)
        supported: List[str] = []
        unsupported: List[str] = []
        for piece in _PIECE_SPLIT.split(text):
            piece = _LIST_MARKER.sub("", piece or "").strip()
            if not piece:
                continue
            (unsupported if _NO_ANSWER_PATTERN.search(piece) else supported).append(piece)
        if not unsupported:
            # The wording only matched across a cut: treat it as one refusal.
            return AnswerParts(supported="", unsupported=[text], partial=False)
        kept = " ".join(supported)
        partial = len(set(keyword_terms(kept))) >= _MIN_SUPPORTED_TERMS
        return AnswerParts(supported=kept, unsupported=unsupported, partial=partial)

    @staticmethod
    def answer_quality(answer: str, level: ComplexityLevel) -> float:
        """Score the answer text itself, from 0 (useless) to 1 (no warning signs)."""
        text = answer.strip()
        if not text:
            return 0.0
        if _NO_ANSWER_PATTERN.search(text):
            return _NO_ANSWER_QUALITY

        quality = 1.0
        hedges = sum(1 for pattern in _HEDGE_PATTERNS if pattern.search(text))
        quality -= min(_MAX_HEDGE_PENALTY, hedges * _HEDGE_PENALTY)
        if len(text) < _MIN_ANSWER_CHARS.get(level, 0):
            quality -= _SHORT_ANSWER_PENALTY
        return _clamp(quality)

    @staticmethod
    def retrieval_grounding(
        answer: str,
        retrieval: NodeResult,
        min_relevance: float = _MIN_RELEVANCE_FOR_GROUNDING,
    ) -> Optional[float]:
        """Score how well the answer is backed by the retrieved passages.

        Returns ``None`` when no passage reached the minimum relevance: an
        answer written from the model's own knowledge is not marked down for
        not quoting passages that have nothing to do with the question.
        A retrieval that failed outright scores 0.

        Three parts:
        * relevance - how good the best passage was;
        * word support - share of the answer's content words found in the passages;
        * number support - share of the answer's numbers found in the passages
          (an invented figure is the most damaging kind of hallucination).
        """
        documents: List[RetrievedDocument] = retrieval.documents
        if retrieval.status is not NodeStatus.SUCCESS:
            return 0.0
        if not documents:
            return None

        top_score = max(document.score for document in documents)
        if top_score < min_relevance:
            return None
        relevance = _clamp(top_score / _STRONG_RELEVANCE)
        context = " ".join(document.content for document in documents).lower()
        answer_lower = answer.lower()

        words = {word for word in _WORD.findall(answer_lower) if word not in _STOPWORDS}
        word_support = (
            sum(1 for word in words if word in context) / len(words) if words else 1.0
        )

        context_numbers = {number.replace(",", "") for number in _NUMBER.findall(context)}
        answer_numbers = {number.replace(",", "") for number in _NUMBER.findall(answer_lower)}
        if answer_numbers:
            number_support = len(answer_numbers & context_numbers) / len(answer_numbers)
            return _clamp(0.4 * relevance + 0.3 * word_support + 0.3 * number_support)
        return _clamp(0.5 * relevance + 0.5 * word_support)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _explain(
        used: Dict[str, float],
        missing: List[str],
        overall: float,
        threshold: float,
        notes: List[str],
        blockers: List[str],
    ) -> str:
        """Describe the score, what was missing, and whether the answer can be accepted."""
        parts = ", ".join(
            f"{name.replace('_', ' ')} "
            + (f"missing (counted as {value:.2f})" if name in missing else f"{value:.2f}")
            for name, value in used.items()
        )
        meets = overall >= threshold
        text = (
            f"{parts} -> {overall:.2f}, which "
            f"{'passes' if meets else 'is below'} the {threshold:.2f} threshold"
        )
        if notes:
            text += " (" + "; ".join(notes) + ")"
        text += "."
        if blockers:
            text += " Not accepted" + (" even so" if meets else "") + ": " + "; ".join(blockers) + "."
        return text
