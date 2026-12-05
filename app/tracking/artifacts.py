"""Saved benchmark and simulation results, read for the dashboard.

Read-only. Nothing here runs a model or changes a result file:

* ``results/v2/summary.json``           - the live V2 competitive benchmark
  (four approaches, 40 questions, one run each), with the V1 figures it was
  compared against.
* ``results/v2/traces/<set>/<id>.json`` - the complete recorded run of every
  question, used to replay NeuroRoute's execution path.
* ``results/feedback_sim/simulation.json`` - the feedback-layer simulation.
  Simulated evidence only; no model provider was called to produce it.

The manual audit findings below come from ``results/v2/analyst_notes.md``
(section 13.3 and 13.5). They are a person's reading of the answers and are
kept apart from the rubric marks, which are never changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.models.schemas import FinalResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
V2_SUMMARY = RESULTS_DIR / "v2" / "summary.json"
V2_TRACES = RESULTS_DIR / "v2" / "traces"
SIMULATION = RESULTS_DIR / "feedback_sim" / "simulation.json"

#: The four configurations, NeuroRoute first.
APPROACHES: List[Tuple[str, str]] = [
    ("neuroroute", "NeuroRoute V2"),
    ("fixed_large_rag", "Fixed large + RAG"),
    ("always_large", "Always large (no RAG)"),
    ("always_small", "Always small"),
]
APPROACH_LABELS: Dict[str, str] = dict(APPROACHES)

SCOPES: Dict[str, str] = {
    "combined": "Both sets · 40 questions",
    "original": "Original set · 20",
    "fresh": "Fresh unseen set · 20",
}

CATEGORY_LABELS: Dict[str, str] = {
    "simple_factual": "Simple fact",
    "calculator": "Arithmetic",
    "document": "Document lookup",
    "moderate_reasoning": "Moderate reasoning",
    "complex_reasoning": "Complex reasoning",
    "high_risk": "High risk",
    "unsupported": "Not answerable",
}

SET_LABELS: Dict[str, str] = {"original": "Original", "fresh": "Fresh"}

#: A person's reading of answers whose rubric mark is in doubt. The rubric
#: marks themselves are unchanged (analyst_notes.md, 13.3 and 13.5).
AUDIT_FINDINGS: List[Dict[str, str]] = [
    {
        "Question": "F09",
        "Configuration": "Fixed large + RAG",
        "Rubric mark": "Wrong",
        "Audit reading": "Arguably correct: says the second retry comes after “7 more days”; "
        "the rubric pattern expected “7 days”.",
        "Effect": "Understates the baseline by one answer",
    },
    {
        "Question": "F12",
        "Configuration": "NeuroRoute V2",
        "Rubric mark": "Wrong",
        "Audit reading": "One fact marked missing is present in other words; the first-response "
        "time really is missing.",
        "Effect": "None: still wrong",
    },
    {
        "Question": "B14",
        "Configuration": "Always large, Fixed large + RAG",
        "Rubric mark": "No answer",
        "Audit reading": "The account's 1,000-token output cap on the large model was spent on "
        "hidden reasoning. A provider limit, not a wrong answer.",
        "Effect": "Counted as a failure, cost included",
    },
]

#: What the benchmark can and cannot show.
LIMITATIONS: List[str] = [
    "40 questions, one run per configuration: a difference of one or two answers is noise.",
    "Marks come from keyword rubrics frozen before the run. They can miss a fact said in other "
    "words, so manual audit findings are listed separately.",
    "Groq free-tier limits: runs were spaced (62 s around large-model calls) and resent calls "
    "are reported. Waiting time is never counted as latency.",
    "The large model has a 1,000-token output cap per request on this account. It caused both "
    "failed runs and every baseline run over 45 s.",
    "Latency is one network path at one time of day. Local timings may be overstated by a few "
    "tens of milliseconds: other offline work ran on the same machine for part of the run.",
    "Results describe the engine as it was frozen for the run. Uploads and the feedback layer "
    "were added later and have not been measured live.",
    "NeuroRoute's confidence score is a heuristic, never used here as proof that an answer is right.",
]


# --------------------------------------------------------------------------- #
# V2 benchmark
# --------------------------------------------------------------------------- #


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_v2_summary(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The V2 summary, or None when it has not been produced."""
    data = _read_json(Path(path) if path else V2_SUMMARY)
    return data if isinstance(data, dict) and "scopes" in data else None


@dataclass
class ApproachRow:
    """One configuration's totals over a set of questions."""

    approach: str
    label: str
    attempted: int
    answered: int
    failed: int
    correct: int
    total_cost_usd: float
    mean_cost_usd: float
    median_ms: Optional[float]
    p95_ms: Optional[float]
    total_tokens: int
    model_calls: int
    large_calls: int
    retrieval_runs: int
    verifier_calls: int
    escalations: int
    resent_calls: int

    @property
    def accuracy_pct(self) -> float:
        return 100.0 * self.correct / self.attempted if self.attempted else 0.0


def _row(approach: str, cell: Dict[str, Any]) -> ApproachRow:
    latency = cell.get("latency") or {}
    return ApproachRow(
        approach=approach,
        label=APPROACH_LABELS.get(approach, approach),
        attempted=int(cell.get("attempted", 0)),
        answered=int(cell.get("answered", 0)),
        failed=int(cell.get("failed", 0)),
        correct=int(cell.get("correct", 0)),
        total_cost_usd=float(cell.get("total_cost_usd", 0.0)),
        mean_cost_usd=float(cell.get("mean_cost_usd", 0.0)),
        median_ms=latency.get("median_ms"),
        p95_ms=latency.get("p95_ms"),
        total_tokens=int(cell.get("total_tokens", 0)),
        model_calls=int(cell.get("model_calls", 0)),
        large_calls=int(cell.get("calls_large", 0)),
        retrieval_runs=int(cell.get("retrieval_runs", 0)),
        verifier_calls=int(cell.get("verifier_calls", 0)),
        escalations=int(cell.get("escalations", 0)),
        resent_calls=int(cell.get("resent_calls", 0)),
    )


def approach_rows(summary: Dict[str, Any], scope: str = "combined") -> List[ApproachRow]:
    """The four configurations over one set of questions, NeuroRoute first."""
    cells = summary["scopes"][scope]
    return [_row(key, cells[key]) for key, _ in APPROACHES if key in cells]


def category_rows(summary: Dict[str, Any], scope: str = "combined") -> List[Dict[str, Any]]:
    """Per category and configuration: questions, correct, cost and median latency."""
    rows: List[Dict[str, Any]] = []
    for category, group in summary["categories"][scope].items():
        for key, label in APPROACHES:
            cell = group["cells"].get(key)
            if cell is None:
                continue
            row = _row(key, cell)
            rows.append(
                {
                    "category": category,
                    "category_label": CATEGORY_LABELS.get(category, category),
                    "approach": key,
                    "label": label,
                    "questions": row.attempted,
                    "correct": row.correct,
                    "total_cost_usd": row.total_cost_usd,
                    "median_ms": row.median_ms,
                    "total_tokens": row.total_tokens,
                }
            )
    return rows


def pct_change(new: Optional[float], old: Optional[float]) -> Optional[float]:
    """Percentage change from ``old`` to ``new`` (negative = lower)."""
    if new is None or old in (None, 0):
        return None
    return 100.0 * (new - old) / old


def v1_vs_v2(summary: Dict[str, Any], approach: str = "neuroroute") -> List[Dict[str, Any]]:
    """V1 and V2 figures for one configuration on the original 20 questions."""
    pair = summary.get("v1_vs_v2", {}).get("approaches", {}).get(approach)
    if not pair:
        return []
    v1, v2 = pair["v1"], pair["v2"]
    metrics = [
        ("Correct (of 20)", "correct"),
        ("Total cost ($)", "total_cost_usd"),
        ("Total tokens", "total_tokens"),
        ("Model calls", "model_calls"),
        ("Large-model calls", "large_model_calls"),
        ("Escalations", "escalations"),
        ("Verifier runs", "verifier_runs"),
        ("Median latency (ms)", "median_latency_ms"),
        ("Failed model calls", "failed_calls"),
    ]
    return [
        {
            "metric": label,
            "key": key,
            "v1": v1.get(key),
            "v2": v2.get(key),
            "change_pct": pct_change(v2.get(key), v1.get(key)),
        }
        for label, key in metrics
    ]


def v1_generated_at(summary: Dict[str, Any]) -> str:
    return str(summary.get("v1_vs_v2", {}).get("v1_generated_at", ""))[:10]


def overheads(summary: Dict[str, Any], scope: str = "combined") -> Dict[str, Any]:
    return dict(summary.get("overheads", {}).get(scope, {}))


def routing_checks(summary: Dict[str, Any], scope: str = "combined") -> Dict[str, Any]:
    return dict(summary.get("routing", {}).get(scope, {}))


def failures(summary: Dict[str, Any]) -> List[Dict[str, str]]:
    """Runs that produced no answer, with the recorded reason."""
    out = []
    for key, reason in (summary.get("failures") or {}).items():
        set_name, question, approach = (key.split("/") + ["", "", ""])[:3]
        out.append(
            {
                "Set": SET_LABELS.get(set_name, set_name),
                "Question": question,
                "Configuration": APPROACH_LABELS.get(approach, approach),
                "Recorded reason": reason,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Recorded traces
# --------------------------------------------------------------------------- #

#: Fields the saved traces include but the models compute themselves.
_COMPUTED_FIELDS = {"total_tokens": ("prompt_tokens",), "passed": ("overall", "threshold")}


def _strip_computed(value: Any) -> Any:
    """Drop computed fields (saved with the trace) so the response validates again."""
    if isinstance(value, dict):
        return {
            key: _strip_computed(item)
            for key, item in value.items()
            if not (
                key in _COMPUTED_FIELDS and all(marker in value for marker in _COMPUTED_FIELDS[key])
            )
        }
    if isinstance(value, list):
        return [_strip_computed(item) for item in value]
    return value


@dataclass
class RecordedQuestion:
    set_name: str
    query_id: str
    category: str
    query: str
    path: Path = field(repr=False)

    @property
    def title(self) -> str:
        return f"{self.query_id} · {CATEGORY_LABELS.get(self.category, self.category)} · {self.query}"


def recorded_questions(traces_dir: Optional[Path] = None) -> List[RecordedQuestion]:
    """Every question with a saved trace, original set first."""
    root = Path(traces_dir) if traces_dir else V2_TRACES
    found: List[RecordedQuestion] = []
    for set_name in ("original", "fresh"):
        for path in sorted((root / set_name).glob("*.json")):
            data = _read_json(path)
            if not isinstance(data, dict) or "question" not in data:
                continue
            question = data["question"]
            found.append(
                RecordedQuestion(
                    set_name=set_name,
                    query_id=str(question.get("id", path.stem)),
                    category=str(question.get("category", "")),
                    query=str(question.get("query", "")),
                    path=path,
                )
            )
    return found


@dataclass
class RecordedRun:
    """NeuroRoute's recorded response to one benchmark question, with its rubric mark."""

    question: RecordedQuestion
    response: FinalResponse
    correct: bool
    facts_missing: List[str]
    started_at: str


def load_recorded_run(question: RecordedQuestion, approach: str = "neuroroute") -> Optional[RecordedRun]:
    """The saved NeuroRoute run for a question, rebuilt as a ``FinalResponse``."""
    data = _read_json(question.path)
    if not isinstance(data, dict):
        return None
    for run in data.get("runs", []):
        if run.get("approach") != approach:
            continue
        payload = (run.get("trace") or {}).get("response")
        if not payload:
            return None
        evaluation = run.get("evaluation") or {}
        return RecordedRun(
            question=question,
            response=FinalResponse.model_validate(_strip_computed(payload)),
            correct=bool(evaluation.get("correct")),
            facts_missing=list(evaluation.get("facts_missing") or []),
            started_at=str(run.get("started_at", "")),
        )
    return None


# --------------------------------------------------------------------------- #
# Feedback simulation (simulated, not measured)
# --------------------------------------------------------------------------- #


def load_simulation(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The saved simulation. Refuses a file that is not marked as simulated."""
    data = _read_json(Path(path) if path else SIMULATION)
    if not isinstance(data, dict) or data.get("simulated") is not True:
        return None
    return data


def simulation_rows(simulation: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per scenario: rule-based arm against the feedback arm (means over seeds)."""
    rows = []
    for scenario in simulation.get("scenarios", []):
        static = scenario["mean"]["static"]
        adaptive = scenario["mean"]["feedback"]
        rows.append(
            {
                "name": scenario["name"],
                "title": scenario["title"],
                "description": scenario.get("description", ""),
                "seeds": len(scenario.get("seeds", [])),
                "queries": int(scenario.get("queries_per_seed", 0)),
                "cost_change_pct": pct_change(adaptive["total_cost_usd"], static["total_cost_usd"]),
                "latency_change_pct": pct_change(adaptive["mean_latency_ms"], static["mean_latency_ms"]),
                "failed_calls": (static["failed_model_calls"], adaptive["failed_model_calls"]),
                "escalations": (static["escalations"], adaptive["escalations"]),
                "over_budget": (static["over_latency_budget"], adaptive["over_latency_budget"]),
                "accepted_pct": (static["accepted_pct"], adaptive["accepted_pct"]),
                "correct_pct": (static["simulated_correct_pct"], adaptive["simulated_correct_pct"]),
                "adjusted_queries": adaptive.get("adjusted_queries", 0.0),
                "overhead_ms": (scenario.get("overhead") or {}).get("mean_ms"),
            }
        )
    return rows
