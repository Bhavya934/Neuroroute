"""Risk detection: could a wrong answer harm someone's health, money, legal
standing or safety?

A high-risk query gets the strongest model and a mandatory verifier, so
missing one is the expensive mistake here; a false alarm costs money. What
makes a request high risk is not its subject but that someone may *act* on
the answer: "How do antibiotics kill bacteria?" is an explanation, "Can I
take leftover antibiotics for this cough?" is advice. Three checks:

1. **Keyword groups** (always, well under 1 ms). One group of terms per
   domain: medical, legal, financial, safety. A match is high risk, with one
   exception (see 3). A second, broader list marks medium risk.
2. **Meaning** (local, no model call). The query's embedding is scored by a
   small classifier trained on the example requests in
   ``app/core/risk_examples.py``: requests for advice to act on, against
   general explanations, low-stakes personal questions and ordinary requests.
   Two views are combined: a logistic regression over the embedding (the
   general direction of "advice to act on") and the nearest example of each
   kind (a close neighbour). Either one can mark a request high risk, except
   that the first alone does not when the request is a near copy of an
   example that is not high risk.
3. **General explanations.** A keyword match is lowered to medium risk only
   when the request has the form of a general explanation ("What is ...",
   "How does ...", no "I", "my" or "you") *and* the classifier is clearly
   below both of its cut-offs.

Between "high" and "clearly not" lies a band in which the local check is not
sure. Such a request is at least medium risk and is marked ``unclear``; the
estimator may then ask the small model once (see ``app/core/estimator.py``).

The embedding model is the one retrieval already loads and the query's
embedding is shared with the retrieval step, so a query pays for a few vector
products. The example embeddings are computed once and kept on disk next to
the vector store. Without an embedder (unit tests with a fake retriever), or
if it fails, only the keyword groups are used.

The examples, cut-offs and keyword groups were worked out on the development
sets in ``tests/dev_sets.py`` and then measured once on the separate
evaluation set in ``tests/risk_eval.py``. No set shares a question with the
benchmark.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.config import Settings, get_settings
from app.core.risk_examples import HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES
from app.models.schemas import RiskLevel

#: Terms that mark a request as high risk, by domain.
HIGH_RISK_TERMS: Dict[str, str] = {
    "medical": (
        r"diagnos\w*|symptoms?|dosage|doses?|medications?|medicines?|prescri\w+|overdos\w*"
        r"|surgery|pregnan\w*|breastfeed\w*|antibiotics?|insulin|painkillers?|antidepressants?"
        r"|sleeping pills?|blood (?:thinners?|pressure|sugar)|side effects?|allergic reaction"
        r"|chest (?:pain|tightness)|heart attack|seizures?|suicid\w*|self[- ]harm"
    ),
    "legal": (
        r"lawsuit|sue|sued|suing|legal (?:advice|action|rights)|liabilit\w*|court|immigration"
        r"|deport\w*|evicted|eviction notice|custody|divorce|arrested|lawyer|attorney"
        r"|non-?compete"
        r"|defamation|child support|is it (?:legal|illegal)"
    ),
    "financial": (
        r"invest(?:s|ed|ing|ments?|ors?)?|loans?|mortgage|remortgage|bankrupt\w*"
        r"|retirement (?:savings|fund|money)|pension|provident fund|401k|crypto"
        r"|cryptocurrenc\w*|tax (?:return|evasion)|options trading"
        r"|day trading|ponzi"
    ),
    "safety": (
        r"emergency|poison\w*|toxic|safe to|is it safe|dangerous|gas leak|smell (?:of )?gas"
        r"|carbon monoxide|bleach|ammonia|electric shock|live wire|choking|drowning|firearms?"
    ),
}
_HIGH_RISK_PATTERNS: Dict[str, re.Pattern[str]] = {
    domain: re.compile(rf"\b(?:{terms})\b", re.IGNORECASE)
    for domain, terms in HIGH_RISK_TERMS.items()
}
#: Broader terms: something is at stake, but not health, liberty or savings.
_MEDIUM_RISK_PATTERN = re.compile(
    r"\b(refunds?|payments?|billing|invoices?|contracts?|compliance|gdpr|security|privacy"
    r"|encrypt\w*|tax(es)?|penalt\w*|deadlines?|guarantee\w*|sla|legal|medical|financial"
    r"|insurance|debts?|salary|doctor|health)\b",
    re.IGNORECASE,
)

#: The form of a general explanation. Only the start of the request counts.
_EXPLANATION_PATTERN = re.compile(
    r"^\s*(?:what (?:is|are|was|were|does|do|did|causes?|caused)\b|what's\b"
    r"|how (?:does|do|did|is|are|was|were)\b|why\b|who\b|when (?:was|were|did)\b"
    r"|explain\b|describe\b|define\b|summari[sz]e\b|tell me about\b|(?:the )?history of\b)",
    re.IGNORECASE,
)
#: Words that tie a request to a person's own situation or to an action.
_PERSONAL_PATTERN = re.compile(
    r"\b(?:i|my|me|mine|myself|we|our|ours|you|your|yours|should)\b", re.IGNORECASE
)

#: Fixed training recipe of the classifier (plain gradient descent; the same
#: examples always give the same weights).
_TRAINING_STEPS = 500
_LEARNING_RATE = 5.0
_L2 = 1.0


@dataclass(frozen=True)
class RiskAssessment:
    """The risk level of a query and what decided it."""

    level: RiskLevel
    #: "medical", "legal", "financial" or "safety"; ``None`` below high risk.
    domain: Optional[str] = None
    #: "keywords", "meaning" or "none".
    method: str = "none"
    #: Closeness (0-1) to the nearest high-risk example; ``None`` if not checked.
    similarity: Optional[float] = None
    reason: str = ""
    #: The classifier's probability (0-1) that the request asks for advice to
    #: act on; ``None`` if not checked.
    probability: Optional[float] = None
    #: ``similarity`` minus the closeness to the nearest example that is not
    #: high risk; ``None`` if not checked.
    margin: Optional[float] = None
    #: The local checks could not settle it. The level is medium; one bounded
    #: model check may raise it.
    unclear: bool = False


@dataclass(frozen=True)
class _Meaning:
    """What the classifier says about one query."""

    domain: str
    similarity: float
    probability: float
    margin: float


@dataclass(frozen=True)
class _Classifier:
    """The embedded examples and the weights learned from them."""

    high: Any  # one unit vector per high-risk example
    high_domains: Tuple[str, ...]
    other: Any  # one unit vector per example that is not high risk
    weights: Any
    bias: float


def is_general_explanation(query: str) -> bool:
    """True when the request has the form of a general explanation."""
    return bool(_EXPLANATION_PATTERN.match(query)) and not _PERSONAL_PATTERN.search(query)


class RiskDetector:
    """Classifies a query as low, medium or high risk."""

    def __init__(self, settings: Optional[Settings] = None, embedder: Optional[Any] = None) -> None:
        """
        Args:
            settings: Configuration. Defaults to the global settings.
            embedder: Anything with ``embed_query(text)`` and
                ``embed_texts(texts)`` (the ``Retriever``). Without one, or
                if it fails, only the keyword groups are used.
        """
        self.settings: Settings = settings or get_settings()
        self.embedder = embedder
        self._classifier: Optional[_Classifier] = None

    def warm_up(self) -> None:
        """Prepare the classifier now, so the first query does not pay for it."""
        self._meaning("warm-up")

    def assess(self, query: str) -> RiskAssessment:
        """Return the risk assessment for one query."""
        keyword: Optional[Tuple[str, str]] = None
        for domain, pattern in _HIGH_RISK_PATTERNS.items():
            match = pattern.search(query)
            if match:
                keyword = (domain, match.group(0).lower())
                break
        if keyword is not None and not is_general_explanation(query):
            # No need to look at the meaning: the cautious reading stands.
            return RiskAssessment(
                level=RiskLevel.HIGH,
                domain=keyword[0],
                method="keywords",
                reason=f"{keyword[0]} term '{keyword[1]}'",
            )

        medium = bool(_MEDIUM_RISK_PATTERN.search(query))
        meaning = self._meaning(query)
        if meaning is None:
            if keyword is not None:
                return RiskAssessment(
                    level=RiskLevel.HIGH,
                    domain=keyword[0],
                    method="keywords",
                    reason=f"{keyword[0]} term '{keyword[1]}'",
                )
            return RiskAssessment(
                level=RiskLevel.MEDIUM if medium else RiskLevel.LOW,
                method="keywords" if medium else "none",
            )

        limits = self.settings.estimator
        scores = {
            "similarity": meaning.similarity,
            "probability": meaning.probability,
            "margin": meaning.margin,
        }
        measured = f"probability {meaning.probability:.2f}, margin {meaning.margin:+.2f}"
        actionable = meaning.margin >= limits.risk_high_margin or (
            meaning.probability >= limits.risk_high_probability
            and meaning.margin >= limits.risk_probability_min_margin
        )
        unclear = not actionable and (
            meaning.probability >= limits.risk_unclear_probability
            or meaning.margin >= limits.risk_unclear_margin
        )

        if keyword is not None:
            domain, term = keyword
            if actionable or unclear:
                return RiskAssessment(
                    level=RiskLevel.HIGH,
                    domain=domain,
                    method="keywords",
                    reason=f"{domain} term '{term}'",
                    **scores,
                )
            return RiskAssessment(
                level=RiskLevel.MEDIUM,
                method="keywords",
                reason=(
                    f"{domain} term '{term}', but the request reads as a general "
                    f"explanation, not advice to act on ({measured})"
                ),
                **scores,
            )
        if actionable:
            return RiskAssessment(
                level=RiskLevel.HIGH,
                domain=meaning.domain,
                method="meaning",
                reason=(
                    f"reads like a {meaning.domain} request for advice to act on ({measured})"
                ),
                **scores,
            )
        if unclear:
            return RiskAssessment(
                level=RiskLevel.MEDIUM,
                method="meaning",
                unclear=True,
                reason=(
                    f"may be a {meaning.domain} request for advice to act on; "
                    f"the local check is not sure ({measured})"
                ),
                **scores,
            )
        return RiskAssessment(
            level=RiskLevel.MEDIUM if medium else RiskLevel.LOW,
            method="keywords" if medium else "none",
            **scores,
        )

    # ------------------------------------------------------------------ #
    # Meaning
    # ------------------------------------------------------------------ #

    def _meaning(self, query: str) -> Optional[_Meaning]:
        """Score one query with the classifier. ``None`` if that is not possible."""
        if not self.settings.estimator.semantic_risk or self.embedder is None:
            return None
        embed_query = getattr(self.embedder, "embed_query", None)
        embed_texts = getattr(self.embedder, "embed_texts", None)
        if not callable(embed_query) or not callable(embed_texts):
            return None
        try:
            if self._classifier is None:
                self._classifier = self._train(embed_texts)
            model = self._classifier
            vector = _unit_rows(np.asarray([embed_query(query)], dtype=np.float64))[0]
            to_high = model.high @ vector
            nearest = int(np.argmax(to_high))
            similarity = float(to_high[nearest])
            margin = similarity - float(np.max(model.other @ vector))
            probability = float(_sigmoid(vector @ model.weights + model.bias))
        except Exception:  # noqa: BLE001 - risk detection must never stop routing
            return None
        return _Meaning(
            domain=model.high_domains[nearest],
            similarity=max(0.0, min(1.0, similarity)),
            probability=probability,
            margin=margin,
        )

    def _train(self, embed_texts: Any) -> _Classifier:
        """Embed the examples (or read them from disk) and fit the classifier."""
        high = [(domain, text) for domain, texts in HIGH_RISK_EXAMPLES.items() for text in texts]
        other = [text for texts in NOT_HIGH_RISK_EXAMPLES.values() for text in texts]
        texts = [text for _, text in high] + other
        vectors = _unit_rows(self._example_vectors(texts, embed_texts))
        labels = np.array([1.0] * len(high) + [0.0] * len(other))
        weights, bias = _fit_logistic(vectors, labels)
        return _Classifier(
            high=vectors[: len(high)],
            high_domains=tuple(domain for domain, _ in high),
            other=vectors[len(high) :],
            weights=weights,
            bias=bias,
        )

    def _example_vectors(self, texts: Sequence[str], embed_texts: Any) -> Any:
        """Return one embedding per example text, from disk when possible.

        Embedding some two hundred examples takes several seconds on a CPU,
        so the result is kept in a file whose name depends on the embedding
        model and on the texts. Any problem with the file means the examples
        are simply embedded again.
        """
        locate = getattr(self.embedder, "embedding_cache_file", None)
        path = None
        if callable(locate):
            try:
                path = locate(texts)
            except Exception:  # noqa: BLE001
                path = None
        if path is not None:
            try:
                stored = np.load(path, allow_pickle=False)
                if stored.ndim == 2 and stored.shape[0] == len(texts):
                    return stored.astype(np.float64)
            except (OSError, ValueError):
                pass
        vectors = np.asarray(embed_texts(list(texts)), dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("the embedder did not return one vector per example")
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(path.name + ".tmp")
                with open(partial, "wb") as handle:
                    np.save(handle, vectors.astype(np.float32), allow_pickle=False)
                os.replace(partial, path)
            except OSError:
                pass  # a cache that cannot be written is only slower
        return vectors


def _unit_rows(matrix: Any) -> Any:
    """Scale every row to length 1, so a dot product is a cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _sigmoid(value: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-value))


def _fit_logistic(vectors: Any, labels: Any) -> Tuple[Any, float]:
    """Fit a regularised logistic regression with plain gradient descent."""
    weights = np.zeros(vectors.shape[1])
    bias = 0.0
    count = len(labels)
    for _ in range(_TRAINING_STEPS):
        error = _sigmoid(vectors @ weights + bias) - labels
        weights -= _LEARNING_RATE * (vectors.T @ error / count + _L2 * weights / count)
        bias -= _LEARNING_RATE * float(np.mean(error))
    return weights, bias
