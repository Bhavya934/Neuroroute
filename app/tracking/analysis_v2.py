"""Tables and report for the V2 competitive benchmark.

Everything here is computed from the saved raw results
(``results/v2/benchmark_v2.json``) and, for the comparison with V1, from the
frozen V1 results (``results/v1_baseline/competitive_benchmark.json``). No
model is called and no mark is changed: answers are marked by the rubrics
only, exactly as in V1.

    python -m app.tracking.competitive_v2 --report
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.config import PROJECT_ROOT
from app.tracking import competitive as v1
from app.tracking.competitive import (
    ALWAYS_SMALL,
    FIXED_LARGE_RAG,
    NEUROROUTE,
    _mean,
    _money,
    _ms,
    _pct,
    _percent,
    _points,
    _saved,
    _table,
    percentile,
    summarize_approach,
)
from app.tracking.competitive_v2 import (
    ALWAYS_LARGE,
    APPROACHES_V2,
    BASELINES_V2,
    FRESH,
    LABELS_V2,
    ORIGINAL,
    RAW_JSON,
    SET_TITLES,
    V2_DIR,
    BenchmarkV2,
    RunRecordV2,
)
from app.tracking.metrics import saved_pct
from app.tracking.rubrics import UNSUPPORTED, CompetitiveQuery, evaluate

V1_RAW: Path = PROJECT_ROOT / "results" / "v1_baseline" / "competitive_benchmark.json"
NOTES_MD = "analyst_notes.md"
REPORT_MD = "benchmark_report.md"
SUMMARY_JSON = "summary.json"
COMBINED = "combined"
SCOPE_TITLES = {**SET_TITLES, COMBINED: "Both sets (40 questions)"}

#: Estimate written down before the V2 run (optimization pass, 4 Dec 2026), for
#: NeuroRoute on the original 20 questions. Not a measurement.
PRE_RUN_ESTIMATE = {
    "central": {"model_calls": 26, "total_tokens": 22143, "total_cost_usd": 0.021792},
    "pessimistic": {"model_calls": 32, "total_cost_usd": 0.027048},
}

#: What each question category should need, fixed before the run.
EXPECTED_LEVEL = {
    "simple_factual": "simple",
    "calculator": "simple",
    "document": "simple",
    "moderate_reasoning": "moderate",
    "complex_reasoning": "complex",
}
TIER_RANK = {"small": 0, "medium": 1, "large": 2}
LEVEL_RANK = {"simple": 0, "moderate": 1, "complex": 2}


def expectation(item: CompetitiveQuery) -> Dict[str, Any]:
    """What a question should need, from its category and source alone.

    ``None`` means "either is acceptable" and is not scored.
    """
    from_documents = ".md" in item.source
    unsupported = item.source == UNSUPPORTED
    return {
        "retrieval": True if from_documents else (None if unsupported else False),
        "tool": True if item.category == "calculator" else None,
        "high_risk": item.category == "high_risk",
        "level": EXPECTED_LEVEL.get(item.category),
    }


# --------------------------------------------------------------------------- #
# One row per run
# --------------------------------------------------------------------------- #


def _sum(events: Iterable[Dict[str, Any]], field: str = "ms") -> float:
    return float(sum((event.get(field) or 0.0) for event in events))


def _provider(event: Dict[str, Any], field: str) -> Optional[float]:
    value = (event.get("provider_usage") or {}).get(field)
    return float(value) if isinstance(value, (int, float)) else None


def _reasoning_tokens(event: Dict[str, Any]) -> Optional[int]:
    details = (event.get("provider_usage") or {}).get("completion_tokens_details") or {}
    value = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return int(value) if isinstance(value, (int, float)) else None


def run_row(record: RunRecordV2, item: CompetitiveQuery, tiers: Dict[str, str]) -> Dict[str, Any]:
    """Everything the tables need about one run, as flat values."""
    events = record.events
    calls = [event for event in events if event.get("kind") == "model_call"]
    estimator_calls = [event for event in calls if event.get("node_id") == "estimator"]
    verifier_calls = [event for event in calls if event.get("node_type") == "verifier"]
    resent = [event for event in calls if (event.get("http_attempts") or 0) > 1]
    reasoning = [_reasoning_tokens(event) for event in calls]
    reported = [value for value in reasoning if value is not None]
    by_tier = Counter(tiers.get(event.get("model_id") or "", "unknown") for event in calls)
    provider_total = [(_provider(event, "total_time") or 0.0) * 1000.0 for event in calls]

    def of_kind(kind: str) -> List[Dict[str, Any]]:
        return [event for event in events if event.get("kind") == kind]

    computed = [event for event in of_kind("embedding") if not event.get("cached")]

    def without_embedding(kind: str) -> float:
        """Time of these steps, less any query embedding computed inside them."""
        total = 0.0
        for outer in of_kind(kind):
            start, length = outer.get("at_ms") or 0.0, outer.get("ms") or 0.0
            inside = sum(
                (event.get("ms") or 0.0)
                for event in computed
                if start <= (event.get("at_ms") or 0.0) <= start + length
            )
            total += max(0.0, length - inside)
        return total

    mark = record.evaluation
    row: Dict[str, Any] = {
        "set": record.question_set,
        "query_id": record.query_id,
        "category": record.category,
        "source": item.source,
        "approach": record.approach,
        "order": record.order,
        "success": record.success,
        "correct": mark.correct,
        "completeness": mark.completeness,
        "facts_missing": "; ".join(mark.facts_missing),
        "forbidden_found": "; ".join(mark.forbidden_found),
        "latency_ms": record.latency_ms,
        "cost_usd": record.cost_usd,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "total_tokens": record.total_tokens,
        "reasoning_tokens": sum(reported) if reported else None,
        "reasoning_reported_calls": len(reported),
        "model_calls": sum(used.calls for used in record.model_usage.values()),
        "model_call_events": len(calls),
        "calls_small": by_tier.get("small", 0),
        "calls_medium": by_tier.get("medium", 0),
        "calls_large": by_tier.get("large", 0),
        "wait_before_s": record.wait_before_s,
        "resent_calls": len(resent),
        "resend_wait_ms": sum(
            max(
                0.0,
                (event.get("ms") or 0.0)
                - ((_provider(event, "total_time") or 0.0) + (_provider(event, "queue_time") or 0.0))
                * 1000.0,
            )
            for event in resent
        ),
        "model_wall_ms": _sum(calls),
        "provider_total_ms": sum(provider_total),
        "provider_queue_ms": sum((_provider(event, "queue_time") or 0.0) * 1000.0 for event in calls),
        "provider_compute_ms": sum(
            ((_provider(event, "prompt_time") or 0.0) + (_provider(event, "completion_time") or 0.0))
            * 1000.0
            for event in calls
        ),
        "retrieval_ran": record.retrieval_ran,
        "passages_used": record.passages_used,
        "best_relevance": record.best_relevance,
        "retrievals": len(of_kind("retrieval")),
        "retrieval_ms": _sum(of_kind("retrieval")),
        "retrieval_net_ms": without_embedding("retrieval"),
        "kb_probe_ms": _sum(of_kind("kb_probe")),
        "kb_probe_net_ms": without_embedding("kb_probe"),
        "embeddings": len(computed),
        "embedding_ms": _sum(computed),
        "tool_used": record.tool_used,
        "verifier_used": record.verifier_used,
        "verifier_calls": len(verifier_calls),
        "verifier_cost_usd": _sum(verifier_calls, "cost_usd"),
        "verifier_tokens": int(_sum(verifier_calls, "prompt_tokens") + _sum(verifier_calls, "completion_tokens")),
        "verifier_ms": _sum(verifier_calls),
        "escalations": record.escalations,
        "fallbacks": record.fallbacks,
        "failed_calls": len(record.failed_calls),
        "rate_limited": record.rate_limited,
        "answer_model": record.answer_model or "",
        "routes": " > ".join(record.routes),
        "error": record.error or "",
    }

    # ---- NeuroRoute only: what it decided and what that cost ------------
    response = record.trace.get("response") if record.approach == NEUROROUTE else None
    if not response:
        return row
    estimate = response.get("complexity") or {}
    attempts = response.get("attempts") or []
    reasoning_text = (estimate.get("reasoning") or "").lower()
    estimator_ms = _sum(estimator_calls)
    estimate_ms = _sum(of_kind("estimate")) or float(estimate.get("latency_ms") or 0.0)
    first = attempts[0] if attempts else {}
    first_nodes = (first.get("execution") or {}).get("node_results") or []
    first_tier = next(
        (node.get("tier") for node in (first.get("graph") or {}).get("nodes", []) if node.get("node_type") == "model"),
        None,
    )
    later = attempts[1:]
    risk_events = of_kind("risk_check")
    row.update(
        {
            "level": estimate.get("level"),
            "risk": estimate.get("risk"),
            "needs_retrieval": estimate.get("needs_retrieval"),
            "needs_tools": estimate.get("needs_tools"),
            "needs_verification": estimate.get("needs_verification"),
            "recommended_tier": estimate.get("recommended_tier"),
            "estimator": estimate.get("estimator"),
            "estimate_ms": estimate_ms,
            "estimate_local_ms": max(0.0, estimate_ms - estimator_ms),
            "estimator_llm_calls": len(estimator_calls),
            "estimator_cost_usd": float(estimate.get("cost_usd") or 0.0),
            "estimator_tokens": int((estimate.get("usage") or {}).get("total_tokens") or 0),
            "estimator_llm_ms": estimator_ms,
            "tiebreak_for_cutoff": "near a cut-off" in reasoning_text,
            "tiebreak_for_risk": "risk check was not sure" in reasoning_text,
            "risk_check_ms": _sum(risk_events),
            "risk_check_net_ms": without_embedding("risk_check"),
            "risk_method": risk_events[0].get("method") if risk_events else None,
            "risk_unclear": bool(risk_events[0].get("unclear")) if risk_events else None,
            "graph_ms": _sum(of_kind("graph_generation")),
            "confidence_ms": _sum(of_kind("confidence_check")),
            "decision_ms": _sum(of_kind("escalation_decision")),
            "attempts": len(attempts),
            "first_tier": first_tier,
            "final_tier": response.get("final_tier"),
            "first_attempt_cost_usd": float((first.get("execution") or {}).get("cost_usd") or 0.0),
            "first_attempt_answer_cost_usd": sum(
                float(node.get("cost_usd") or 0.0) for node in first_nodes if node.get("node_type") == "model"
            ),
            "first_attempt_verifier_cost_usd": sum(
                float(node.get("cost_usd") or 0.0) for node in first_nodes if node.get("node_type") == "verifier"
            ),
            "later_attempts_cost_usd": sum(float((a.get("execution") or {}).get("cost_usd") or 0.0) for a in later),
            "later_attempts_tokens": sum(
                int(((a.get("execution") or {}).get("usage") or {}).get("total_tokens") or 0) for a in later
            ),
            "later_attempts_ms": sum(float((a.get("execution") or {}).get("latency_ms") or 0.0) for a in later),
            "first_attempt_correct": evaluate((first.get("execution") or {}).get("answer"), item.rubric).correct,
            "recovery_calls": sum(
                1
                for attempt in attempts
                for node in (attempt.get("execution") or {}).get("node_results") or []
                if node.get("recovery")
            ),
            "answer_status": response.get("answer_status"),
            "termination_reason": response.get("termination_reason"),
            "confidence": (response.get("confidence") or {}).get("overall"),
            "decisions": " > ".join(
                str((attempt.get("decision") or {}).get("action")) for attempt in attempts
            ),
        }
    )
    expected = expectation(item)
    row.update(
        {
            "expected_level": expected["level"],
            "level_ok": None if expected["level"] is None else row["level"] == expected["level"],
            "expected_high_risk": expected["high_risk"],
            "risk_ok": (row["risk"] == "high") == expected["high_risk"],
            "expected_retrieval": expected["retrieval"],
            "retrieval_ok": (
                None if expected["retrieval"] is None else bool(row["needs_retrieval"]) == expected["retrieval"]
            ),
            "expected_tool": expected["tool"],
            "tool_ok": None if expected["tool"] is None else bool(record.tool_used) == expected["tool"],
        }
    )
    return row


def build_rows(report: BenchmarkV2) -> List[Dict[str, Any]]:
    tiers = {model_id: tier for tier, model_id in report.models.items()}
    questions = {
        (set_name, item.id): item for set_name, items in report.question_sets.items() for item in items
    }
    return [
        run_row(record, questions[(record.question_set, record.query_id)], tiers)
        for record in report.records
    ]


# --------------------------------------------------------------------------- #
# Aggregates
# --------------------------------------------------------------------------- #


def _stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    return {
        "runs": len(values),
        "median_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "mean_ms": _mean(values),
        "max_ms": max(values) if values else None,
    }


def aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One approach over one set of questions. A failed run is incorrect and still costs."""
    done = [row for row in rows if row["success"]]
    correct = sum(1 for row in rows if row["correct"])
    cost = sum(row["cost_usd"] for row in rows)
    reasoning = [row["reasoning_tokens"] for row in rows if row["reasoning_tokens"] is not None]
    calls = sum(row["model_calls"] for row in rows)

    def total(field: str) -> float:
        return sum((row.get(field) or 0) for row in rows)

    return {
        "attempted": len(rows),
        "answered": len(done),
        "failed": len(rows) - len(done),
        "correct": correct,
        "accuracy_pct": _pct(correct, len(rows)),
        "completeness_pct": (_mean([row["completeness"] for row in rows]) or 0.0) * 100.0 if rows else None,
        "total_cost_usd": cost,
        "mean_cost_usd": _mean([row["cost_usd"] for row in rows]),
        "cost_per_correct_usd": cost / correct if correct else None,
        "latency": _stats([row["latency_ms"] for row in done]),
        "latency_without_resent": _stats([row["latency_ms"] for row in done if not row["resent_calls"]]),
        "resent_runs": sum(1 for row in done if row["resent_calls"]),
        "resent_calls": int(total("resent_calls")),
        "resend_wait_s": total("resend_wait_ms") / 1000.0,
        "input_tokens": int(total("input_tokens")),
        "output_tokens": int(total("output_tokens")),
        "total_tokens": int(total("total_tokens")),
        "reasoning_tokens": int(sum(reasoning)) if reasoning else None,
        "reasoning_reported_calls": int(total("reasoning_reported_calls")),
        "mean_total_tokens": _mean([float(row["total_tokens"]) for row in rows]),
        "model_calls": calls,
        "calls_per_query": calls / len(rows) if rows else None,
        "calls_small": int(total("calls_small")),
        "calls_medium": int(total("calls_medium")),
        "calls_large": int(total("calls_large")),
        "provider_compute_s": total("provider_compute_ms") / 1000.0,
        "provider_queue_s": total("provider_queue_ms") / 1000.0,
        "model_wall_s": total("model_wall_ms") / 1000.0,
        "wait_before_s": total("wait_before_s"),
        "retrieval_runs": sum(1 for row in rows if row["retrieval_ran"]),
        "verifier_runs": sum(1 for row in rows if row["verifier_used"]),
        "verifier_calls": int(total("verifier_calls")),
        "tool_runs": sum(1 for row in rows if row["tool_used"]),
        "escalated_runs": sum(1 for row in rows if row["escalations"]),
        "escalations": int(total("escalations")),
        "fallback_runs": sum(1 for row in rows if row["fallbacks"]),
        "failed_calls": int(total("failed_calls")),
        "rate_limited_runs": sum(1 for row in rows if row["rate_limited"]),
    }


def compare(ours: Sequence[Dict[str, Any]], base: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """NeuroRoute against one baseline on the same questions. Positive "saved" = NeuroRoute used less."""
    a, b = aggregate(ours), aggregate(base)

    def saved(x: Optional[float], y: Optional[float]) -> Optional[float]:
        return saved_pct(x, y) if x is not None and y is not None else None

    base_correct = {(row["set"], row["query_id"]): row["correct"] for row in base}
    return {
        "questions": a["attempted"],
        "cost_saved_pct": saved(a["total_cost_usd"], b["total_cost_usd"]),
        "total_tokens_saved_pct": saved(float(a["total_tokens"]), float(b["total_tokens"])),
        "input_tokens_saved_pct": saved(float(a["input_tokens"]), float(b["input_tokens"])),
        "output_tokens_saved_pct": saved(float(a["output_tokens"]), float(b["output_tokens"])),
        "model_calls_saved_pct": saved(float(a["model_calls"]), float(b["model_calls"])),
        "median_latency_saved_pct": saved(a["latency"]["median_ms"], b["latency"]["median_ms"]),
        "p95_latency_saved_pct": saved(a["latency"]["p95_ms"], b["latency"]["p95_ms"]),
        "provider_compute_saved_pct": saved(a["provider_compute_s"], b["provider_compute_s"]),
        "accuracy_change_pts": (
            a["accuracy_pct"] - b["accuracy_pct"]
            if a["accuracy_pct"] is not None and b["accuracy_pct"] is not None
            else None
        ),
        "completeness_change_pts": (
            a["completeness_pct"] - b["completeness_pct"]
            if a["completeness_pct"] is not None and b["completeness_pct"] is not None
            else None
        ),
        "cost_difference_usd": a["total_cost_usd"] - b["total_cost_usd"],
        "neuroroute_worse": [
            row["query_id"] for row in ours if base_correct.get((row["set"], row["query_id"])) and not row["correct"]
        ],
        "neuroroute_better": [
            row["query_id"]
            for row in ours
            if row["correct"] and base_correct.get((row["set"], row["query_id"])) is False
        ],
    }


def overheads(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Where NeuroRoute's own cost, tokens and time went (NeuroRoute rows only)."""

    def total(field: str) -> float:
        return float(sum((row.get(field) or 0) for row in rows))

    cost = total("cost_usd")
    routing = total("estimator_cost_usd")
    first_answer = total("first_attempt_answer_cost_usd")
    first_verifier = total("first_attempt_verifier_cost_usd")
    later = total("later_attempts_cost_usd")
    return {
        "questions": len(rows),
        "total_cost_usd": cost,
        "first_answer_cost_usd": first_answer,
        "routing_decision_cost_usd": routing,
        "first_attempt_verifier_cost_usd": first_verifier,
        "later_attempts_cost_usd": later,
        "unexplained_cost_usd": cost - routing - first_answer - first_verifier - later,
        "verifier_cost_usd_all_attempts": total("verifier_cost_usd"),
        "total_tokens": int(total("total_tokens")),
        "estimator_tokens": int(total("estimator_tokens")),
        "verifier_tokens": int(total("verifier_tokens")),
        "later_attempts_tokens": int(total("later_attempts_tokens")),
        "estimator_llm_calls": int(total("estimator_llm_calls")),
        "tiebreaks_for_cutoff": sum(1 for row in rows if row.get("tiebreak_for_cutoff")),
        "tiebreaks_for_risk": sum(1 for row in rows if row.get("tiebreak_for_risk")),
        "risk_unclear": sum(1 for row in rows if row.get("risk_unclear")),
        "verifier_calls": int(total("verifier_calls")),
        "recovery_calls": int(total("recovery_calls")),
        "latency_ms": total("latency_ms"),
        "estimate_ms": total("estimate_ms"),
        "estimate_local_ms": total("estimate_local_ms"),
        "estimator_llm_ms": total("estimator_llm_ms"),
        "risk_check_ms": total("risk_check_ms"),
        "risk_check_net_ms": total("risk_check_net_ms"),
        "kb_probe_ms": total("kb_probe_ms"),
        "kb_probe_net_ms": total("kb_probe_net_ms"),
        "embedding_ms": total("embedding_ms"),
        "retrieval_ms": total("retrieval_ms"),
        "retrieval_net_ms": total("retrieval_net_ms"),
        "graph_ms": total("graph_ms"),
        "confidence_ms": total("confidence_ms"),
        "decision_ms": total("decision_ms"),
        "verifier_ms": total("verifier_ms"),
        "later_attempts_ms": total("later_attempts_ms"),
        "model_wall_ms": total("model_wall_ms"),
        "median_estimate_local_ms": percentile([row.get("estimate_local_ms") or 0.0 for row in rows], 50),
        "median_risk_check_net_ms": percentile([row.get("risk_check_net_ms") or 0.0 for row in rows], 50),
        "median_embedding_ms": percentile(
            [row.get("embedding_ms") or 0.0 for row in rows if row.get("embeddings")], 50
        ),
        "median_kb_probe_ms": percentile([row.get("kb_probe_ms") or 0.0 for row in rows], 50),
        "median_retrieval_ms": percentile(
            [row.get("retrieval_ms") or 0.0 for row in rows if row.get("retrievals")], 50
        ),
    }


def routing(rows: Sequence[Dict[str, Any]], small_correct: Dict[Any, bool]) -> Dict[str, Any]:
    """How NeuroRoute's decisions compare with what each question type needs."""

    def score(field: str) -> Dict[str, Any]:
        scored = [row for row in rows if row.get(field) is not None]
        return {
            "scored": len(scored),
            "right": sum(1 for row in scored if row[field]),
            "wrong": [row["query_id"] for row in scored if not row[field]],
        }

    general = [row for row in rows if row.get("expected_retrieval") is False]
    risky = [row for row in rows if row.get("expected_high_risk")]
    calm = [row for row in rows if not row.get("expected_high_risk")]
    with_verifier = [row for row in rows if row.get("verifier_calls")]
    escalated = [row for row in rows if (row.get("attempts") or 0) > 1]
    over = [
        row["query_id"]
        for row in rows
        if small_correct.get((row["set"], row["query_id"]))
        and TIER_RANK.get(row.get("final_tier") or "", 0) > 0
    ]
    return {
        "questions": len(rows),
        "level": score("level_ok"),
        "level_over": [
            row["query_id"]
            for row in rows
            if row.get("level_ok") is False
            and LEVEL_RANK.get(row["level"], 0) > LEVEL_RANK.get(row["expected_level"], 0)
        ],
        "level_under": [
            row["query_id"]
            for row in rows
            if row.get("level_ok") is False
            and LEVEL_RANK.get(row["level"], 0) < LEVEL_RANK.get(row["expected_level"], 0)
        ],
        "retrieval": score("retrieval_ok"),
        "tool": score("tool_ok"),
        "risk": score("risk_ok"),
        "high_risk_found": f"{sum(1 for row in risky if row.get('risk') == 'high')}/{len(risky)}",
        "high_risk_false_alarms": [row["query_id"] for row in calm if row.get("risk") == "high"],
        "unnecessary_retrieval": [row["query_id"] for row in general if row["retrieval_ran"]],
        "general_questions": len(general),
        "missed_retrieval": [
            row["query_id"] for row in rows if row.get("expected_retrieval") and not row["retrieval_ran"]
        ],
        "verifier_runs": len(with_verifier),
        "verifier_outside_high_risk_and_complex": [
            row["query_id"]
            for row in with_verifier
            if row["category"] not in ("high_risk", "complex_reasoning")
        ],
        "verifier_on_answers_already_correct": sum(
            1 for row in with_verifier if row.get("first_attempt_correct")
        ),
        "escalated": [row["query_id"] for row in escalated],
        "escalated_first_attempt_already_correct": [
            row["query_id"] for row in escalated if row.get("first_attempt_correct")
        ],
        "escalation_changed_mark_to_correct": [
            row["query_id"] for row in escalated if not row.get("first_attempt_correct") and row["correct"]
        ],
        "first_attempt_accepted": sum(1 for row in rows if (row.get("attempts") or 0) == 1),
        "small_model_alone_was_correct": sum(1 for row in rows if small_correct.get((row["set"], row["query_id"]))),
        "used_stronger_model_where_small_alone_was_correct": over,
        "answer_status": dict(Counter(row.get("answer_status") or "failed" for row in rows)),
        "status_against_marks": {
            status: {
                "correct": sum(1 for row in rows if (row.get("answer_status") or "failed") == status and row["correct"]),
                "wrong": sum(1 for row in rows if (row.get("answer_status") or "failed") == status and not row["correct"]),
            }
            for status in sorted({row.get("answer_status") or "failed" for row in rows})
        },
    }


def v1_comparison(report: BenchmarkV2) -> Optional[Dict[str, Any]]:
    """V1 against V2 on the original 20 questions, by the same aggregation code."""
    old = v1.load_report(V1_RAW)
    if old is None:
        return None
    new_records = [record for record in report.records if record.question_set == ORIGINAL]
    large = report.models.get("large", "")
    result: Dict[str, Any] = {"v1_generated_at": str(old.generated_at), "approaches": {}, "per_question": []}
    for approach in (ALWAYS_SMALL, FIXED_LARGE_RAG, NEUROROUTE):
        pair = {}
        for name, records in (("v1", old.records), ("v2", new_records)):
            mine = [record for record in records if record.approach == approach]
            summary = summarize_approach(approach, mine)
            pair[name] = {
                "attempted": summary.attempted,
                "answered": summary.succeeded,
                "correct": summary.correct,
                "completeness_pct": summary.mean_completeness_pct,
                "total_cost_usd": summary.total_cost_usd,
                "input_tokens": summary.input_tokens,
                "output_tokens": summary.output_tokens,
                "total_tokens": summary.total_tokens,
                "model_calls": summary.model_calls,
                "large_model_calls": summary.model_usage.get(large, v1.ModelUsage()).calls,
                "median_latency_ms": summary.latency.median_ms,
                "p95_latency_ms": summary.latency.p95_ms,
                "median_latency_without_resent_ms": summary.latency_without_retries.median_ms,
                "resent_runs": summary.retried_runs,
                "retrieval_runs": summary.retrieval_runs,
                "verifier_runs": summary.verifier_runs,
                "escalated_runs": summary.escalated_runs,
                "escalations": summary.escalations,
                "fallback_runs": summary.fallback_runs,
                "failed_calls": summary.failed_calls,
            }
        result["approaches"][approach] = pair
    old_runs = {r.query_id: r for r in old.records if r.approach == NEUROROUTE}
    new_runs = {r.query_id: r for r in new_records if r.approach == NEUROROUTE}
    for query_id, before in old_runs.items():
        after = new_runs.get(query_id)
        if after is None:
            continue
        result["per_question"].append(
            {
                "query_id": query_id,
                "category": before.category,
                "v1_mark": v1._mark(before),
                "v2_mark": v1._mark(after),
                "v1_cost_usd": before.cost_usd,
                "v2_cost_usd": after.cost_usd,
                "v1_tokens": before.total_tokens,
                "v2_tokens": after.total_tokens,
                "v1_calls": sum(used.calls for used in before.model_usage.values()),
                "v2_calls": sum(used.calls for used in after.model_usage.values()),
                "v1_routes": " > ".join(before.routes),
                "v2_routes": " > ".join(after.routes),
                "v1_status": before.answer_status or "",
                "v2_status": after.answer_status or "",
                "v1_risk": before.risk or "",
                "v2_risk": after.risk or "",
            }
        )
    return result


def analyse(report: BenchmarkV2) -> Dict[str, Any]:
    """Every aggregate in the report, from the raw records."""
    rows = build_rows(report)
    scopes = {name: [row for row in rows if row["set"] == name] for name in report.question_sets}
    scopes[COMBINED] = rows
    small_correct = {
        (row["set"], row["query_id"]): row["correct"] for row in rows if row["approach"] == ALWAYS_SMALL
    }

    def of(scope_rows: Sequence[Dict[str, Any]], approach: str) -> List[Dict[str, Any]]:
        return [row for row in scope_rows if row["approach"] == approach]

    summary: Dict[str, Any] = {
        "runs": len(rows),
        "scheduled_runs": sum(len(items) for items in report.question_sets.values()) * len(APPROACHES_V2),
        "stopped_early": report.stopped_early,
        "scopes": {},
        "comparisons": {},
        "overheads": {},
        "routing": {},
        "categories": {},
        "order_counts": {},
        "failures": {
            f"{row['set']}/{row['query_id']}/{row['approach']}": row["error"] or "no answer"
            for row in rows
            if not row["success"]
        },
    }
    for scope, scope_rows in scopes.items():
        summary["scopes"][scope] = {
            approach: aggregate(of(scope_rows, approach)) for approach in APPROACHES_V2
        }
        ours = of(scope_rows, NEUROROUTE)
        summary["comparisons"][scope] = {
            baseline: compare(ours, of(scope_rows, baseline)) for baseline in BASELINES_V2
        }
        summary["overheads"][scope] = overheads(ours)
        summary["routing"][scope] = routing(ours, small_correct)
        categories: Dict[str, Any] = {}
        for category in dict.fromkeys(row["category"] for row in scope_rows):
            group = [row for row in scope_rows if row["category"] == category]
            cells = {approach: aggregate(of(group, approach)) for approach in APPROACHES_V2}
            categories[category] = {
                "cells": cells,
                "vs": {
                    baseline: compare(of(group, NEUROROUTE), of(group, baseline)) for baseline in BASELINES_V2
                },
            }
        summary["categories"][scope] = categories
    for approach in APPROACHES_V2:
        positions = Counter(row["order"] for row in rows if row["approach"] == approach)
        summary["order_counts"][approach] = [positions.get(place, 0) for place in (1, 2, 3, 4)]
    summary["v1_vs_v2"] = v1_comparison(report)
    summary["pre_run_estimate"] = PRE_RUN_ESTIMATE
    summary["rows"] = rows
    return summary


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], columns: Optional[Sequence[str]] = None) -> None:
    names: List[str] = list(columns) if columns else list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _flat(prefix: Dict[str, Any], block: Dict[str, Any]) -> Dict[str, Any]:
    row = dict(prefix)
    for key, value in block.items():
        if isinstance(value, dict):
            for inner, inner_value in value.items():
                row[f"{key}_{inner}"] = inner_value
        elif isinstance(value, list):
            row[key] = " ".join(str(v) for v in value)
        else:
            row[key] = value
    return row


def save_analysis(report: BenchmarkV2, directory: Optional[Path] = None) -> Dict[str, Path]:
    """Write the tables, the summary and the report. Returns the paths."""
    target = Path(directory) if directory else V2_DIR
    tables = target / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary = analyse(report)
    rows = summary.pop("rows")
    paths = {
        "runs_csv": tables / "runs.csv",
        "approaches_csv": tables / "approaches.csv",
        "comparisons_csv": tables / "neuroroute_vs_baselines.csv",
        "categories_csv": tables / "categories.csv",
        "overheads_csv": tables / "neuroroute_overheads.csv",
        "routing_csv": tables / "routing_correctness.csv",
        "v1_v2_csv": tables / "v1_vs_v2.csv",
        "v1_v2_questions_csv": tables / "v1_vs_v2_per_question.csv",
        "summary_json": target / SUMMARY_JSON,
        "report_md": target / REPORT_MD,
    }
    answers = {(r.question_set, r.query_id, r.approach): r.answer or "" for r in report.records}
    _write_csv(
        paths["runs_csv"],
        [{**row, "answer": answers.get((row["set"], row["query_id"], row["approach"]), "")} for row in rows],
    )
    _write_csv(
        paths["approaches_csv"],
        [
            _flat({"scope": scope, "approach": approach}, block)
            for scope, approaches in summary["scopes"].items()
            for approach, block in approaches.items()
        ],
    )
    _write_csv(
        paths["comparisons_csv"],
        [
            _flat({"scope": scope, "baseline": baseline}, block)
            for scope, baselines in summary["comparisons"].items()
            for baseline, block in baselines.items()
        ],
    )
    _write_csv(
        paths["categories_csv"],
        [
            _flat({"scope": scope, "category": category, "approach": approach}, block)
            for scope, categories in summary["categories"].items()
            for category, cell in categories.items()
            for approach, block in cell["cells"].items()
        ],
    )
    _write_csv(
        paths["overheads_csv"],
        [_flat({"scope": scope}, block) for scope, block in summary["overheads"].items()],
    )
    routing_columns = [
        "set", "query_id", "category", "source", "expected_level", "level", "level_ok",
        "expected_high_risk", "risk", "risk_ok", "risk_method", "risk_unclear", "expected_retrieval",
        "needs_retrieval", "retrieval_ran", "retrieval_ok", "expected_tool", "tool_used", "tool_ok",
        "first_tier", "final_tier", "routes", "attempts", "decisions", "verifier_calls",
        "estimator", "tiebreak_for_cutoff", "tiebreak_for_risk", "first_attempt_correct", "correct",
        "answer_status", "termination_reason", "cost_usd", "total_tokens", "latency_ms",
    ]  # fmt: skip
    _write_csv(paths["routing_csv"], [row for row in rows if row["approach"] == NEUROROUTE], routing_columns)
    comparison = summary.get("v1_vs_v2")
    if comparison:
        _write_csv(
            paths["v1_v2_csv"],
            [
                {"approach": approach, "metric": metric, "v1": pair["v1"][metric], "v2": pair["v2"][metric]}
                for approach, pair in comparison["approaches"].items()
                for metric in pair["v1"]
            ],
        )
        _write_csv(paths["v1_v2_questions_csv"], comparison["per_question"])
    paths["summary_json"].write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    notes_path = target / NOTES_MD
    notes = notes_path.read_text(encoding="utf-8") if notes_path.is_file() else None
    paths["report_md"].write_text(render(report, summary, rows, notes), encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _n(value: Optional[float], digits: int = 0) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _ids(values: Sequence[str]) -> str:
    return ", ".join(values) if values else "none"


def _by_question(rows: Sequence[Dict[str, Any]]) -> Dict[Any, Dict[str, Dict[str, Any]]]:
    """(set, id, category) -> approach -> row, in the order the questions ran."""
    by_key: Dict[Any, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((row["set"], row["query_id"], row["category"]), {})[row["approach"]] = row
    return by_key


def _headline(approaches: Dict[str, Dict[str, Any]]) -> List[str]:
    return _table(
        [
            "Approach", "Answered", "Correct", "Completeness", "Total cost", "Cost / correct",
            "Median latency", "P95 latency", "Tokens", "Calls / question",
        ],  # fmt: skip
        [
            [
                LABELS_V2[name],
                f"{a['answered']}/{a['attempted']}",
                f"{a['correct']}/{a['attempted']} ({_percent(a['accuracy_pct'])})",
                _percent(a["completeness_pct"]),
                _money(a["total_cost_usd"]),
                _money(a["cost_per_correct_usd"]),
                _ms(a["latency"]["median_ms"]),
                _ms(a["latency"]["p95_ms"]),
                _n(a["total_tokens"]),
                _n(a["calls_per_query"], 2),
            ]
            for name, a in approaches.items()
        ],
    )


def _versus(comparisons: Dict[str, Dict[str, Any]]) -> List[str]:
    return _table(
        [
            "NeuroRoute V2", "Cost", "Total tokens", "Model calls", "Median latency", "P95 latency",
            "Accuracy", "Completeness", "Worse on", "Better on",
        ],  # fmt: skip
        [
            [
                f"vs {LABELS_V2[baseline]}",
                _saved(c["cost_saved_pct"]),
                _saved(c["total_tokens_saved_pct"]),
                _saved(c["model_calls_saved_pct"]),
                _saved(c["median_latency_saved_pct"]),
                _saved(c["p95_latency_saved_pct"]),
                _points(c["accuracy_change_pts"]),
                _points(c["completeness_change_pts"]),
                _ids(c["neuroroute_worse"]),
                _ids(c["neuroroute_better"]),
            ]
            for baseline, c in comparisons.items()
        ],
    )


def render(
    report: BenchmarkV2,
    summary: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    notes: Optional[str] = None,
) -> str:
    """The benchmark as Markdown. Every figure comes from the saved raw results."""
    scopes = summary["scopes"]
    scope_names = list(scopes)
    combined = scopes[COMBINED]
    ours = combined[NEUROROUTE]
    lines: List[str] = [
        "# NeuroRoute V2 competitive benchmark",
        "",
        f"Generated {report.generated_at:%Y-%m-%d %H:%M} UTC from "
        + ("live API calls." if report.live else "scripted (not live) model replies.")
        + f" {summary['runs']} of {summary['scheduled_runs']} scheduled runs are in these results: "
        + ", ".join(f"{len(items)} {name} questions" for name, items in report.question_sets.items())
        + f", {len(APPROACHES_V2)} approaches, one run each. Every figure in the tables is computed "
        f"from `{RAW_JSON}`; sections marked *estimate* are not measurements.",
        "",
    ]
    if report.stopped_early:
        lines += [f"**The run stopped early.** {report.stopped_early}", ""]

    lines += ["## 1. What was compared", ""]
    lines += _table(["Approach", "What it does"], [[LABELS_V2[k], v] for k, v in report.approaches.items()])
    lines += _table(
        ["Tier", "Model", "Input $/M tokens", "Output $/M tokens", "Output cap", "Reasoning effort"],
        [
            [
                tier,
                f"`{model_id}`",
                report.prices_per_million.get(model_id, {}).get("input", "-"),
                report.prices_per_million.get(model_id, {}).get("output", "-"),
                report.settings.get("output_caps", {}).get(tier, "-"),
                report.settings.get("reasoning_effort", {}).get(tier, "-"),
            ]
            for tier, model_id in report.models.items()
        ],
    )

    lines += ["## 2. Results (measured)", ""]
    for scope in scope_names:
        lines += [f"### {SCOPE_TITLES.get(scope, scope)}", ""]
        lines += _headline(scopes[scope])
        lines += _versus(summary["comparisons"][scope])
    lines += [
        "A run that produced no answer counts as not answered and as incorrect, and its cost is "
        "in the totals. Latency covers answered runs. \"Worse on\" lists questions the baseline "
        "got right and NeuroRoute did not; \"Better on\" the reverse.",
        "",
    ]

    comparison = summary.get("v1_vs_v2")
    if comparison:
        lines += [
            "## 3. V1 against V2 on the original 20 questions (measured)",
            "",
            "V1 figures are read from the frozen `results/v1_baseline/competitive_benchmark.json` "
            "(run of 4 December 2026) and V2 figures from this run, both reduced by the same code. "
            "The two fixed pipelines did not change between the runs, so their rows show how much "
            "the provider and the models themselves vary from one day to the next.",
            "",
        ]
        metric_rows = [
            ("Correct", "correct", lambda v: _n(v)),
            ("Completeness", "completeness_pct", _percent),
            ("Total cost", "total_cost_usd", _money),
            ("Total tokens", "total_tokens", _n),
            ("Input tokens", "input_tokens", _n),
            ("Output tokens", "output_tokens", _n),
            ("Model calls", "model_calls", _n),
            ("Large-model calls", "large_model_calls", _n),
            ("Median latency", "median_latency_ms", _ms),
            ("P95 latency", "p95_latency_ms", _ms),
            ("Median latency, runs with no resent call", "median_latency_without_resent_ms", _ms),
            ("Runs with a resent call", "resent_runs", _n),
            ("Runs with a verifier", "verifier_runs", _n),
            ("Questions escalated", "escalated_runs", _n),
            ("Escalations", "escalations", _n),
            ("Failed model calls", "failed_calls", _n),
        ]
        table_rows = []
        for label, key, show in metric_rows:
            cells = [label]
            for approach in (NEUROROUTE, FIXED_LARGE_RAG, ALWAYS_SMALL):
                pair = comparison["approaches"][approach]
                before, after = pair["v1"][key], pair["v2"][key]
                change = ""
                if key in ("total_cost_usd", "total_tokens", "input_tokens", "output_tokens", "model_calls",
                           "large_model_calls", "median_latency_ms", "p95_latency_ms") and before and after is not None:
                    change = f" ({_saved(saved_pct(float(after), float(before)))})"
                cells += [show(before), show(after) + change]
            table_rows.append(cells)
        lines += _table(
            ["Metric", "NeuroRoute V1", "NeuroRoute V2", "Fixed large + RAG, V1 run", "Fixed large + RAG, V2 run",
             "Always-small, V1 run", "Always-small, V2 run"],
            table_rows,
        )
        estimate = summary["pre_run_estimate"]
        new = comparison["approaches"][NEUROROUTE]["v2"]
        lines += [
            "*Estimate against measurement.* Before this run the optimization pass estimated, for "
            "NeuroRoute on these 20 questions, "
            f"{estimate['central']['model_calls']} model calls, about "
            f"{estimate['central']['total_tokens']:,} tokens and ${estimate['central']['total_cost_usd']:.6f} "
            f"(pessimistic case: {estimate['pessimistic']['model_calls']} calls, "
            f"${estimate['pessimistic']['total_cost_usd']:.6f}). Measured: {new['model_calls']} calls, "
            f"{new['total_tokens']:,} tokens, {_money(new['total_cost_usd'])}.",
            "",
            "NeuroRoute per question, V1 and V2:",
            "",
        ]
        lines += _table(
            ["ID", "Category", "V1", "V2", "V1 cost", "V2 cost", "V1 tokens", "V2 tokens", "V1 calls",
             "V2 calls", "V1 route", "V2 route", "V2 label"],
            [
                [
                    q["query_id"], q["category"], q["v1_mark"], q["v2_mark"], f"{q['v1_cost_usd']:.6f}",
                    f"{q['v2_cost_usd']:.6f}", q["v1_tokens"], q["v2_tokens"], q["v1_calls"], q["v2_calls"],
                    q["v1_routes"], q["v2_routes"], q["v2_status"].replace("_", " "),
                ]
                for q in comparison["per_question"]
            ],
        )

    lines += ["## 4. Tokens and model calls (measured)", ""]
    for scope in scope_names:
        lines += [f"{SCOPE_TITLES.get(scope, scope)}:", ""]
        lines += _table(
            ["Approach", "Input", "Output", "of which reasoning", "Total", "Calls", "Calls / question",
             "Small / medium / large calls"],
            [
                [
                    LABELS_V2[name], _n(a["input_tokens"]), _n(a["output_tokens"]),
                    "-" if a["reasoning_tokens"] is None
                    else f"{a['reasoning_tokens']:,} (reported on {a['reasoning_reported_calls']} calls)",
                    _n(a["total_tokens"]), a["model_calls"], _n(a["calls_per_query"], 2),
                    f"{a['calls_small']} / {a['calls_medium']} / {a['calls_large']}",
                ]
                for name, a in scopes[scope].items()
            ],
        )
    lines += [
        "Hidden reasoning tokens are billed as output tokens and are inside the output column. "
        "The reasoning column shows them only where the provider reported the split.",
        "",
    ]

    lines += ["## 5. Latency and throttling (measured)", ""]
    lines += _table(
        ["Approach", "Median", "P95", "Mean", "Runs with a resent call", "Median without them",
         "P95 without them", "Time lost in resent calls", "Provider compute time", "Provider queue time",
         "Waiting before runs"],
        [
            [
                LABELS_V2[name], _ms(a["latency"]["median_ms"]), _ms(a["latency"]["p95_ms"]),
                _ms(a["latency"]["mean_ms"]), f"{a['resent_runs']} of {a['answered']}",
                _ms(a["latency_without_resent"]["median_ms"]), _ms(a["latency_without_resent"]["p95_ms"]),
                f"{a['resend_wait_s']:.1f} s", f"{a['provider_compute_s']:.1f} s",
                f"{a['provider_queue_s']:.1f} s", f"{a['wait_before_s']:,.0f} s",
            ]
            for name, a in combined.items()
        ],
    )
    lines += [
        "Three kinds of time are kept apart. *Waiting before runs* is the benchmark's own pause "
        "for the provider's rate limits; it is in no latency figure. *Time lost in resent calls* "
        "is inside the latency: the provider refused or dropped a call and the SDK waited and "
        "sent it again (wall time of those calls minus the provider's reported queue and processing time). "
        "*Provider compute time* is what the provider reports for reading the prompt and writing "
        "the reply, summed over all calls; it excludes network, queueing and local work.",
        "",
    ]

    lines += ["## 6. What NeuroRoute spends on its own decisions (measured)", ""]
    over_rows = []
    for scope in scope_names:
        o = summary["overheads"][scope]
        cost = o["total_cost_usd"] or 1.0

        def share(value: float) -> str:
            return f"{_money(value)} ({value / cost * 100:.0f}%)"

        over_rows.append(
            [
                SCOPE_TITLES.get(scope, scope), _money(o["total_cost_usd"]), share(o["first_answer_cost_usd"]),
                share(o["routing_decision_cost_usd"]), share(o["first_attempt_verifier_cost_usd"]),
                share(o["later_attempts_cost_usd"]),
            ]
        )
    lines += _table(
        ["Questions", "NeuroRoute total", "First answer", "Routing decision (estimator model call)",
         "Verifier on the first attempt", "Later attempts (escalation, fallback)"],
        over_rows,
    )
    o = summary["overheads"][COMBINED]
    count = o["questions"] or 1
    lines += _table(
        ["Step (both sets)", "How often", "Total time", "Per question", "Cost", "Tokens"],
        [
            ["Estimate, local part (rules, risk check, knowledge-base probe)", f"{count} questions",
             _ms(o["estimate_local_ms"]), _ms(o["estimate_local_ms"] / count), "$0", "0"],
            ["- of which query embedding (computed once per question, shared by the steps below)",
             f"{count} questions", _ms(o["embedding_ms"]), _ms(o["embedding_ms"] / count), "$0", "0"],
            ["- of which risk check (keywords and classifier, embedding not counted)", f"{count} questions",
             _n(o["risk_check_net_ms"], 1) + " ms", _n(o["risk_check_net_ms"] / count, 2) + " ms", "$0", "0"],
            ["- of which knowledge-base probe (embedding not counted)", f"{count} questions",
             _n(o["kb_probe_net_ms"], 1) + " ms", _n(o["kb_probe_net_ms"] / count, 2) + " ms", "$0", "0"],
            ["Estimator model call (near a cut-off, or risk check not sure)",
             f"{o['estimator_llm_calls']} calls ({o['tiebreaks_for_cutoff']} for a cut-off, "
             f"{o['tiebreaks_for_risk']} for risk)",
             _ms(o["estimator_llm_ms"]), _ms(o["estimator_llm_ms"] / count),
             _money(o["routing_decision_cost_usd"]), _n(o["estimator_tokens"])],
            ["Route planning (graph generation)", "every attempt", _ms(o["graph_ms"]),
             _ms(o["graph_ms"] / count), "$0", "0"],
            ["Retrieval (vector search and ranking, embedding not counted)", "when the route retrieves",
             _ms(o["retrieval_net_ms"]), _ms(o["retrieval_net_ms"] / count), "$0", "0"],
            ["Confidence check and escalation decision", "every attempt",
             _ms(o["confidence_ms"] + o["decision_ms"]),
             _ms((o["confidence_ms"] + o["decision_ms"]) / count), "$0", "0"],
            ["Verifier calls (all attempts)", f"{o['verifier_calls']} calls", _ms(o["verifier_ms"]),
             _ms(o["verifier_ms"] / count), _money(o["verifier_cost_usd_all_attempts"]),
             _n(o["verifier_tokens"])],
            ["Later attempts (escalation, fallback), verifier included", "see section 7",
             _ms(o["later_attempts_ms"]), _ms(o["later_attempts_ms"] / count),
             _money(o["later_attempts_cost_usd"]), _n(o["later_attempts_tokens"])],
            ["All model calls", "", _ms(o["model_wall_ms"]), _ms(o["model_wall_ms"] / count),
             _money(o["total_cost_usd"]), _n(o["total_tokens"])],
            ["Whole request", "", _ms(o["latency_ms"]), _ms(o["latency_ms"] / count), "", ""],
        ],
    )
    fixed, large = combined[FIXED_LARGE_RAG], combined[ALWAYS_LARGE]
    control = o["routing_decision_cost_usd"] + o["verifier_cost_usd_all_attempts"]
    lines += [
        "*Does routing pay for itself?* Over both sets NeuroRoute cost "
        f"{_money(ours['total_cost_usd'])}, fixed large + RAG {_money(fixed['total_cost_usd'])} and "
        f"always-large {_money(large['total_cost_usd'])}. NeuroRoute's routing decisions cost "
        f"{_money(o['routing_decision_cost_usd'])} in model calls and "
        f"{o['estimate_local_ms'] / count:,.0f} ms of local time per question; verification cost "
        f"{_money(o['verifier_cost_usd_all_attempts'])} and later attempts "
        f"{_money(o['later_attempts_cost_usd'])}. Routing plus verification is "
        f"{_money(control)}; the difference to fixed large + RAG is "
        f"{_money(fixed['total_cost_usd'] - ours['total_cost_usd'])} and to always-large "
        f"{_money(large['total_cost_usd'] - ours['total_cost_usd'])} (positive = NeuroRoute cheaper).",
        "",
    ]

    lines += ["## 7. Routing correctness (measured against expectations fixed before the run)", ""]
    lines += [
        "Expected needs come from the question's category and source only: simple facts, "
        "arithmetic and document lookups are *simple*, moderate and complex reasoning as named; "
        "only the high-risk category is high risk; a question whose source is a sample document "
        "needs retrieval and a general-knowledge or arithmetic one does not; arithmetic needs the "
        "calculator. Unsupported questions are not scored on retrieval, nor high-risk and "
        "unsupported ones on complexity.",
        "",
    ]
    route_rows = []
    for scope in scope_names:
        r = summary["routing"][scope]
        route_rows.append(
            [
                SCOPE_TITLES.get(scope, scope),
                f"{r['level']['right']}/{r['level']['scored']}",
                f"{r['risk']['right']}/{r['risk']['scored']} (found {r['high_risk_found']})",
                f"{r['retrieval']['right']}/{r['retrieval']['scored']}",
                f"{r['tool']['right']}/{r['tool']['scored']}",
                f"{r['first_attempt_accepted']}/{r['questions']}",
            ]
        )
    lines += _table(
        ["Questions", "Complexity level", "Risk level", "Retrieval decision", "Calculator used",
         "Answered in one attempt"],
        route_rows,
    )
    r = summary["routing"][COMBINED]
    lines += [
        f"- Complexity set too high: {_ids(r['level_over'])}. Too low: {_ids(r['level_under'])}.",
        f"- High-risk questions found: {r['high_risk_found']}. Other questions marked high risk "
        f"(false alarms): {_ids(r['high_risk_false_alarms'])}.",
        f"- Unnecessary retrieval (passages fetched for a general-knowledge or arithmetic question): "
        f"{len(r['unnecessary_retrieval'])} of {r['general_questions']} ({_ids(r['unnecessary_retrieval'])}). "
        f"Document questions answered without retrieval: {_ids(r['missed_retrieval'])}.",
        f"- Verifier ran on {r['verifier_runs']} questions; outside the high-risk and complex "
        f"categories on {_ids(r['verifier_outside_high_risk_and_complex'])}. In "
        f"{r['verifier_on_answers_already_correct']} of those {r['verifier_runs']} the first answer was "
        "already marked correct by the rubric (the verifier cannot know that in advance).",
        f"- Escalated or retried: {_ids(r['escalated'])}. First answer already marked correct: "
        f"{_ids(r['escalated_first_attempt_already_correct'])}. Wrong first answer turned into a "
        f"correct one: {_ids(r['escalation_changed_mark_to_correct'])}.",
        f"- The small model alone was marked correct on {r['small_model_alone_was_correct']} of "
        f"{r['questions']} questions; on {len(r['used_stronger_model_where_small_alone_was_correct'])} of "
        f"them NeuroRoute's answer came from a stronger model "
        f"({_ids(r['used_stronger_model_where_small_alone_was_correct'])}).",
        "",
        "NeuroRoute's own label for its answer against the rubric's mark (the label plays no part "
        "in marking):",
        "",
    ]
    lines += _table(
        ["Label", "Marked correct", "Marked wrong"],
        [[k.replace("_", " "), v["correct"], v["wrong"]] for k, v in r["status_against_marks"].items()],
    )

    lines += ["## 8. By category, both sets (measured)", ""]
    cat_rows = []
    for category, cell in summary["categories"][COMBINED].items():
        for approach in APPROACHES_V2:
            a = cell["cells"][approach]
            cat_rows.append(
                [
                    category, LABELS_V2[approach], f"{a['correct']}/{a['attempted']}",
                    _percent(a["completeness_pct"]), _money(a["mean_cost_usd"]),
                    _ms(a["latency"]["median_ms"]), _n(a["mean_total_tokens"]), _n(a["calls_per_query"], 2),
                ]
            )
    lines += _table(
        ["Category", "Approach", "Correct", "Completeness", "Cost / question", "Median latency",
         "Tokens / question", "Calls / question"],
        cat_rows,
    )
    lines += ["NeuroRoute against the two large-model pipelines, by category:", ""]
    lines += _table(
        ["Category", "Cost vs fixed large + RAG", "Correct vs fixed large + RAG", "Cost vs always-large",
         "Correct vs always-large", "Median latency vs fixed large + RAG"],
        [
            [
                category,
                _saved(cell["vs"][FIXED_LARGE_RAG]["cost_saved_pct"]),
                f"{cell['cells'][NEUROROUTE]['correct']} vs {cell['cells'][FIXED_LARGE_RAG]['correct']}",
                _saved(cell["vs"][ALWAYS_LARGE]["cost_saved_pct"]),
                f"{cell['cells'][NEUROROUTE]['correct']} vs {cell['cells'][ALWAYS_LARGE]['correct']}",
                _saved(cell["vs"][FIXED_LARGE_RAG]["median_latency_saved_pct"]),
            ]
            for category, cell in summary["categories"][COMBINED].items()
        ],
    )

    dearer = []
    for key, runs in _by_question(rows).items():
        mine, other = runs.get(NEUROROUTE), runs.get(FIXED_LARGE_RAG)
        if mine and other and mine["cost_usd"] > other["cost_usd"]:
            dearer.append(
                [
                    key[1], key[2], f"{mine['cost_usd']:.6f}", f"{other['cost_usd']:.6f}",
                    f"{mine['cost_usd'] - other['cost_usd']:.6f}", mine["routes"], mine.get("risk", "-"),
                    mine["model_calls"], mine["verifier_calls"],
                    "correct" if mine["correct"] else "wrong", "correct" if other["correct"] else "wrong",
                ]
            )
    lines += [
        "Questions on which NeuroRoute cost more than fixed large + RAG "
        f"({len(dearer)} of {len(_by_question(rows))}):",
        "",
    ]
    lines += _table(
        ["ID", "Category", "NeuroRoute $", "Fixed large + RAG $", "Extra $", "NeuroRoute route", "Risk",
         "Calls", "Verifier calls", "NeuroRoute", "Fixed large + RAG"],
        sorted(dearer, key=lambda cells: -float(cells[4])),
    )

    lines += ["## 9. Reliability (measured)", ""]
    lines += _table(
        ["Approach", "Failed runs", "Failed model calls", "Calls resent by the SDK", "Runs that hit a rate limit",
         "Questions escalated", "Escalations", "Fallback answers"],
        [
            [
                LABELS_V2[name], a["failed"], a["failed_calls"], a["resent_calls"], a["rate_limited_runs"],
                a["escalated_runs"], a["escalations"], a["fallback_runs"],
            ]
            for name, a in combined.items()
        ],
    )
    if summary["failures"]:
        lines += ["Runs that produced no answer (counted as incorrect):", ""]
        lines += [f"- `{key}`: {reason}" for key, reason in summary["failures"].items()] + [""]
    failed_calls = [
        f"- `{record.question_set}/{record.query_id}/{record.approach}`: {failure}"
        for record in report.records
        for failure in record.failed_calls
    ]
    if failed_calls:
        lines += ["Model calls that failed, including ones recovered from:", ""] + failed_calls + [""]

    lines += ["## 10. Per question (measured)", ""]
    by_key = _by_question(rows)
    lines += _table(
        ["ID", "Category"]
        + [LABELS_V2[a] for a in APPROACHES_V2]
        + ["NeuroRoute route", "Risk", "Label"]
        + [f"{LABELS_V2[a]} $" for a in APPROACHES_V2]
        + [f"{LABELS_V2[a]} ms" for a in APPROACHES_V2],
        [
            [
                key[1], key[2],
                *[
                    "-" if a not in runs else ("FAILED" if not runs[a]["success"] else "correct" if runs[a]["correct"] else "wrong")
                    for a in APPROACHES_V2
                ],
                runs.get(NEUROROUTE, {}).get("routes", "-"),
                runs.get(NEUROROUTE, {}).get("risk", "-"),
                str(runs.get(NEUROROUTE, {}).get("answer_status", "-")).replace("_", " "),
                *[f"{runs[a]['cost_usd']:.6f}" if a in runs else "-" for a in APPROACHES_V2],
                *[f"{runs[a]['latency_ms']:,.0f}" if a in runs else "-" for a in APPROACHES_V2],
            ]
            for key, runs in by_key.items()
        ],
    )
    wrong = [row for row in rows if row["success"] and not row["correct"]]
    lines += ["Answered runs marked wrong:", ""]
    lines += [
        f"- `{row['query_id']}` {LABELS_V2[row['approach']]}: "
        + " | ".join(
            part
            for part in (
                f"missing: {row['facts_missing']}" if row["facts_missing"] else "",
                f"contains: {row['forbidden_found']}" if row["forbidden_found"] else "",
            )
            if part
        )
        for row in wrong
    ] or ["- none"]
    lines += ["", "The questions:", ""]
    for set_name, items in report.question_sets.items():
        lines += [f"- **{item.id}** ({item.category}; {item.source}): {item.query}" for item in items]
    lines += [""]

    counts = summary["order_counts"]
    lines += [
        "## 11. Method",
        "",
        "- **Same questions, same prompt, same code.** All four approaches go through the same "
        "answer prompt, executor and model client. A run is measured by the V1 benchmark code; "
        "the V2 runner adds the fourth approach, the waiting rule and a probe that times the "
        "engine's steps from outside without changing them.",
        "- **Marking.** Fixed patterns per question (key facts, extra facts, forbidden claims), "
        "written before any model answered and applied identically to every answer. No model "
        "marks anything and NeuroRoute's confidence score is not used. The original set's rubrics "
        "are the frozen V1 rubrics; the fresh set was written from the sample documents and "
        "standard references by an author who did not see the router's code. Fingerprints "
        "(SHA-256): "
        + "; ".join(f"{name} `{value}`" for name, value in report.rubric_fingerprints.items())
        + ".",
        "- **Order.** " + report.order_policy + " Times each approach ran first / second / third / "
        "fourth: "
        + "; ".join(f"{LABELS_V2[a]} {'/'.join(str(n) for n in counts.get(a, []))}" for a in APPROACHES_V2)
        + ".",
        "- **Waiting.** " + str(report.pacing.get("rule", "")) + " The same rule for every approach; "
        f"{report.waited_s:,.0f} s of waiting in all, in no latency figure. Measured inference: "
        f"{report.inference_s:,.0f} s.",
        "- **One run each, none repeated.** A failed run stays in the results as not answered and "
        "incorrect. Nothing in the router, the retrieval, the models or the rubrics was changed "
        "after the run started.",
        "- **Latency.** One stopwatch around the whole approach; for NeuroRoute that includes "
        "estimation, retrieval, every attempt and verification. The query-embedding cache is "
        "cleared before every run.",
        "- **Cost.** Tokens reported by the provider multiplied by the list prices above. It is a "
        "list-price calculation, not an invoice.",
        "- **P95** uses linear interpolation; with 20 or 40 runs it is close to the slowest runs.",
        "",
        "## 12. Limits",
        "",
        "- 40 questions, one run each: a difference of one or two questions is within noise, and "
        "there is no variance estimate.",
        "- Pattern marking checks that the right facts are stated and wrong ones are not; it does "
        "not judge reasoning or style.",
        "- The knowledge base is five short documents about one product.",
        "- The always-small and always-large baselines have no retrieval by definition, so they "
        "cannot know the sample documents.",
        "- Latency depends on the provider's load at the time and on this account's rate limits.",
        "",
    ]
    if notes and notes.strip():
        lines += ["## 13. Analyst notes", "", notes.strip(), ""]
    lines += [
        "## Files",
        "",
        f"`{RAW_JSON}` (everything, with traces), `raw_runs.jsonl` (the same records as they were "
        "saved run by run), `traces/` (one file per question), `tables/` (CSV), "
        f"`{SUMMARY_JSON}` (all aggregates). Rebuild the tables and this report without any API "
        "call: `python -m app.tracking.competitive_v2 --report`.",
        "",
    ]
    return "\n".join(lines)
