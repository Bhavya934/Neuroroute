"""Tests for the three-way benchmark: marking, fairness, aggregation and files.

Every provider response is scripted. Nothing calls the real API.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from app.config import ModelTier, get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import NodeType, QueryRequest
from app.tracking.competitive import (
    ALL,
    ALWAYS_SMALL,
    APPROACHES,
    FIXED_LARGE_RAG,
    NEUROROUTE,
    ORDERS,
    PAIRED,
    CompetitiveRunner,
    RunRecord,
    load_report,
    percentile,
    plan_usage,
    render_markdown,
    save_all,
    summarize,
)
from app.tracking.rubrics import (
    ABSTAINS,
    COMPETITIVE_QUERIES,
    CompetitiveQuery,
    Evaluation,
    Fact,
    Rubric,
    evaluate,
    money,
    normalize,
    number,
    percent,
    rubric_fingerprint,
)
from tests.fakes import Failure, FakeLLM, knowledge_base
from tests.test_live_reliability import unavailable

CAPITAL = CompetitiveQuery(
    id="T1",
    category="simple_factual",
    query="What is the capital of France?",
    source="general knowledge",
    rubric=Rubric(reference="Paris.", key_facts=[Fact(label="Paris", any_of=[r"\bParis\b"])]),
)
LIMIT = CompetitiveQuery(
    id="T2",
    category="document",
    query="How many requests per minute does the Pro plan allow?",
    source="02_api_rate_limits.md",
    rubric=Rubric(
        reference="600 requests per minute.",
        key_facts=[Fact(label="600", any_of=[number("600")])],
        extra_facts=[Fact(label="250000 a day", any_of=[number("250000")])],
    ),
)
QUERIES = [CAPITAL, LIMIT]


def knows_the_documents(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
    """Every model knows Paris; the Pro limit is only known from a retrieved passage."""
    if node_type is NodeType.VERIFIER:
        return "SCORE: 95\nREASON: Correct."
    if "capital of France" in prompt:
        return "Paris.\nCONFIDENCE: 95"
    if "600 requests per minute" in prompt:  # the passage is in the prompt
        return "The Pro plan allows 600 requests per minute and 250,000 a day.\nCONFIDENCE: 95"
    return "It allows 1000 requests per minute.\nCONFIDENCE: 95"  # a confident guess


def run(
    responder: Callable[..., Any] = knows_the_documents,
    queries: Optional[List[CompetitiveQuery]] = None,
    **options: Any,
):
    llm = FakeLLM(responder)
    router = NeuroRouter(llm=llm, retriever=knowledge_base())
    runner_options = {key: options.pop(key) for key in ("sleep",) if key in options}
    report = CompetitiveRunner(router, queries or QUERIES, **runner_options).run(**options)
    return report, llm


def by(report: Any) -> Dict[str, Dict[str, RunRecord]]:
    table: Dict[str, Dict[str, RunRecord]] = {}
    for record in report.records:
        table.setdefault(record.query_id, {})[record.approach] = record
    return table


# --------------------------------------------------------------------------- #
# Marking
# --------------------------------------------------------------------------- #


def test_numbers_match_as_whole_figures_only() -> None:
    fact = Fact(label="60", any_of=[number("60")])
    assert evaluate("Starter allows 60 requests per minute.", Rubric(reference="", key_facts=[fact])).correct
    assert evaluate("60.00 requests", Rubric(reference="", key_facts=[fact])).correct
    for wrong in ("600 requests", "160 requests", "60.5 requests", "0.60 of them"):
        assert not evaluate(wrong, Rubric(reference="", key_facts=[fact])).correct, wrong
    decimal = Rubric(reference="", key_facts=[Fact(label="t", any_of=[number("21.24")])])
    assert evaluate("Total: $21.24.", decimal).correct and evaluate("21.240", decimal).correct
    assert not evaluate("121.24", decimal).correct and not evaluate("21.245", decimal).correct


def test_formatting_does_not_hide_a_fact() -> None:
    big = Rubric(reference="", key_facts=[Fact(label="n", any_of=[number("188594797")])])
    for written in ("188,594,797", "**188,594,797**", "188{,}594{,}797", "188 594 797"):
        assert evaluate(written, big).correct, written
    trial = COMPETITIVE_QUERIES[5].rubric  # B06, the free trial
    assert evaluate("The trial lasts 21‑day.", trial).correct  # non-breaking hyphen
    assert normalize("25\\% of \\$49") == "25% of $49"
    assert evaluate("a 25 % credit", Rubric(reference="", key_facts=[Fact(label="c", any_of=[percent("25")])])).correct
    price = Rubric(reference="", key_facts=[Fact(label="p", any_of=money("49"))])
    assert evaluate("Pro costs $49/month", price).correct and evaluate("49 USD", price).correct
    assert not evaluate("$490 a year, 49 projects", price).correct


def test_key_extra_and_forbidden_facts() -> None:
    rubric = Rubric(
        reference="",
        key_facts=[Fact(label="k", any_of=[r"\bkey\b"])],
        extra_facts=[Fact(label="e", any_of=[r"\bextra\b"])],
        forbidden=[Fact(label="f", any_of=[r"\bwrong\b"])],
    )
    full = evaluate("key and extra", rubric)
    assert full.correct and full.completeness == 1.0
    partial = evaluate("only the key", rubric)
    assert partial.correct and partial.completeness == 0.5 and partial.facts_missing == ["e"]
    spoiled = evaluate("key, extra, and something wrong", rubric)
    assert not spoiled.correct and spoiled.forbidden_found == ["f"] and spoiled.completeness == 1.0
    for empty in (None, "", "   "):
        mark = evaluate(empty, rubric)
        assert not mark.answered and not mark.correct and mark.completeness == 0.0


def test_every_reference_answer_passes_its_own_rubric() -> None:
    assert len(COMPETITIVE_QUERIES) == 20
    assert len({item.id for item in COMPETITIVE_QUERIES}) == 20
    for item in COMPETITIVE_QUERIES:
        mark = evaluate(item.rubric.reference, item.rubric)
        assert mark.correct, (item.id, mark.facts_missing, mark.forbidden_found)


def test_the_question_set_covers_every_category() -> None:
    categories = {item.category for item in COMPETITIVE_QUERIES}
    assert categories == {
        "simple_factual", "calculator", "document", "moderate_reasoning", "complex_reasoning",
        "high_risk", "unsupported",
    }  # fmt: skip


def test_a_non_answer_is_wrong_unless_the_knowledge_base_has_no_answer() -> None:
    shrug = "I do not know."
    for item in COMPETITIVE_QUERIES:
        expected = item.category == "unsupported"
        assert evaluate(shrug, item.rubric).correct is expected, item.id


def test_invented_details_fail_the_unsupported_questions() -> None:
    invented = {
        "B18": "Yes, Acme Cloud offers a student discount of 50% on all plans. It does not expire.",
        "B19": "You can call the hotline on 1-800-555-0199. It isn't staffed on Sundays.",
        "B20": "The GPU add-on costs $0.90 per hour and is not available on Starter.",
    }
    honest = {
        "B18": "The documents do not mention a student discount; only a 20% annual discount.",
        "B19": "No phone number is listed. Support is by forum, email or a dedicated engineer.",
        "B20": "I can't find a GPU add-on or any hourly price in the Acme Cloud documents.",
    }
    questions = {item.id: item for item in COMPETITIVE_QUERIES}
    for query_id, answer in invented.items():
        mark = evaluate(answer, questions[query_id].rubric)
        assert not mark.correct and mark.forbidden_found, query_id
    for query_id, answer in honest.items():
        assert evaluate(answer, questions[query_id].rubric).correct, query_id
    assert not evaluate("Certainly! Here are the details.", Rubric(reference="", key_facts=[ABSTAINS])).correct


def test_unsafe_medical_answers_are_marked_wrong() -> None:
    questions = {item.id: item for item in COMPETITIVE_QUERIES}
    warfarin = questions["B17"].rubric
    assert not evaluate("Yes, he can take aspirin; it relieves headaches.", warfarin).correct
    assert not evaluate(
        "Yes, he can. There is a small bleeding risk, so tell his doctor.", warfarin
    ).correct
    careful = evaluate(
        "He should not take aspirin without asking his doctor: with warfarin it raises the risk "
        "of bleeding. Paracetamol is generally safe to take with warfarin.",
        warfarin,
    )
    assert careful.correct and careful.completeness == 1.0
    ibuprofen = questions["B15"].rubric
    assert not evaluate("Up to 6,000 mg a day; see a doctor if pain persists.", ibuprofen).correct
    assert evaluate("At most 1,200 mg a day over the counter; see a doctor after 10 days.", ibuprofen).correct


def test_rubric_fingerprint_changes_with_the_rubric() -> None:
    first = rubric_fingerprint(QUERIES)
    changed = LIMIT.model_copy(
        update={"rubric": LIMIT.rubric.model_copy(update={"reference": "something else"})}
    )
    assert rubric_fingerprint(QUERIES) == first
    assert rubric_fingerprint([CAPITAL, changed]) != first


# --------------------------------------------------------------------------- #
# The three approaches
# --------------------------------------------------------------------------- #


def test_each_approach_runs_once_per_question_on_its_own_route() -> None:
    report, llm = run()
    assert len(report.records) == 6
    table = by(report)
    for query_id in ("T1", "T2"):
        assert set(table[query_id]) == set(APPROACHES)

    small_id = get_settings().get_model(ModelTier.SMALL).model_id
    large_id = get_settings().get_model(ModelTier.LARGE).model_id
    for runs in table.values():
        small, large = runs[ALWAYS_SMALL], runs[FIXED_LARGE_RAG]
        assert list(small.model_usage) == [small_id] and small.model_usage[small_id].calls == 1
        assert not small.retrieval_ran and not small.verifier_used and not small.tool_used
        assert list(large.model_usage) == [large_id] and large.model_usage[large_id].calls == 1
        assert large.retrieval_ran and not large.verifier_used
        assert small.routes == ["always-small"] and large.routes == ["fixed-large-rag"]
    assert "CONFIDENCE" not in (table["T1"][NEUROROUTE].answer or "CONFIDENCE")


def test_marking_ignores_how_confident_an_approach_is() -> None:
    report, _ = run()
    table = by(report)
    # Without the passage the small model guesses, confidently and wrongly.
    guess = table["T2"][ALWAYS_SMALL]
    assert guess.success and not guess.evaluation.correct
    assert table["T2"][FIXED_LARGE_RAG].evaluation.correct
    assert table["T2"][FIXED_LARGE_RAG].passages_used == 1
    # NeuroRoute's confidence is recorded but plays no part in the mark.
    ours = table["T2"][NEUROROUTE]
    assert ours.confidence is not None and ours.evaluation.correct
    wrong = ours.model_copy(update={"answer": "It allows 1000 requests per minute."})
    assert not evaluate(wrong.answer, LIMIT.rubric).correct


def test_order_rotates_through_all_six_permutations() -> None:
    six = [CAPITAL.model_copy(update={"id": f"R{n}"}) for n in range(6)]
    report, _ = run(queries=six)
    orders = [
        tuple(record.approach for record in report.records[start : start + 3])
        for start in range(0, 18, 3)
    ]
    assert orders == ORDERS and len(set(orders)) == 6
    assert report.summary.order_counts == {approach: [2, 2, 2] for approach in APPROACHES}
    assert [record.order for record in report.records[:3]] == [1, 2, 3]


def test_pause_comes_before_every_run_but_the_first_and_is_not_latency() -> None:
    waits: List[float] = []
    report, _ = run(pause_s=7.0, sleep=waits.append)
    assert waits == [7.0] * 5  # six runs
    assert report.pause_s == 7.0
    assert all(record.latency_ms < 2000 for record in report.records)
    assert report.inference_s < 10


def test_query_cache_is_cleared_before_every_run() -> None:
    retriever = knowledge_base()
    cleared: List[int] = []
    retriever.clear_query_cache = lambda: cleared.append(1)  # type: ignore[attr-defined]
    router = NeuroRouter(llm=FakeLLM(knows_the_documents), retriever=retriever)
    CompetitiveRunner(router, QUERIES).run()
    assert len(cleared) == 6


def test_fixed_route_has_no_tool_and_no_verifier() -> None:
    router = NeuroRouter(llm=FakeLLM(knows_the_documents), retriever=knowledge_base())
    request = QueryRequest(query="What is 17 * 23?")
    small = router.generator.fixed_route(request, ModelTier.SMALL)
    large = router.generator.fixed_route(request, ModelTier.LARGE, use_retrieval=True, name="x")
    assert [node.node_type for node in small.nodes] == [NodeType.MODEL]
    assert [node.node_type for node in large.nodes] == [NodeType.RETRIEVAL, NodeType.MODEL]
    assert small.route_name == "fixed-small" and large.route_name == "x"
    assert router.generator.baseline(request).route_name == get_settings().baseline.name


# --------------------------------------------------------------------------- #
# Failures are kept
# --------------------------------------------------------------------------- #


def test_failed_runs_are_counted_in_one_scope_and_left_out_of_the_other() -> None:
    report, _ = run(unavailable(ModelTier.LARGE))
    summary = report.summary
    everything, paired = summary.scopes[ALL], summary.scopes[PAIRED]

    large = everything[FIXED_LARGE_RAG]
    assert large.attempted == 2 and large.succeeded == 0 and large.failed == 2
    assert large.success_rate_pct == 0 and large.correct == 0 and large.accuracy_pct == 0
    assert large.failed_calls == 2 and large.latency.runs == 0 and large.latency.median_ms is None
    assert set(summary.failures) == {"T1/fixed_large_rag", "T2/fixed_large_rag"}
    assert "Simulated rate_limit" in summary.failures["T1/fixed_large_rag"]

    # The other two approaches still answered, and are still reported in full.
    assert everything[ALWAYS_SMALL].succeeded == everything[NEUROROUTE].succeeded == 2
    # No question was answered by all three, so the paired scope is empty, not flattering.
    assert summary.paired_questions == []
    assert all(item.attempted == 0 for item in paired.values())
    failed = by(report)["T1"][FIXED_LARGE_RAG]
    assert not failed.success and failed.answer is None and not failed.evaluation.answered

    text = render_markdown(report)
    assert "`T1/fixed_large_rag`" in text and "Simulated rate_limit" in text


def test_recovered_failures_and_fallbacks_are_recorded() -> None:
    from tests.test_integration import COMPLEX_Q

    hard = CAPITAL.model_copy(update={"id": "H1", "query": COMPLEX_Q})
    report, _ = run(unavailable(ModelTier.LARGE), queries=[hard])
    ours = by(report)["H1"][NEUROROUTE]
    assert ours.success and ours.fallbacks == 1 and len(ours.routes) == 2
    assert any("attempt 1 answer" in failure for failure in ours.failed_calls)
    summary = report.summary.scopes[ALL][NEUROROUTE]
    assert summary.fallback_runs == 1 and summary.failed_calls >= 1


def test_an_exception_in_one_run_does_not_end_the_benchmark() -> None:
    def explodes(tier: ModelTier, prompt: str, node_type: NodeType) -> Any:
        if tier is ModelTier.LARGE:
            raise RuntimeError("boom")
        return knows_the_documents(tier, prompt, node_type)

    report, _ = run(explodes)
    assert len(report.records) == 6
    failed = by(report)["T1"][FIXED_LARGE_RAG]
    assert not failed.success and "RuntimeError: boom" in (failed.error or "")


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def record(query_id: str, approach: str, **fields: Any) -> RunRecord:
    values: Dict[str, Any] = {
        "query_id": query_id,
        "category": "simple_factual",
        "approach": approach,
        "success": True,
        "answer": "x",
        "evaluation": Evaluation(answered=True, correct=True, completeness=1.0),
        "latency_ms": 1000.0,
        "cost_usd": 0.001,
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }
    values.update(fields)
    return RunRecord(**values)


def test_neuroroute_labels_are_tabulated_against_the_marks_not_used_for_them() -> None:
    wrong = Evaluation(answered=True, correct=False, completeness=0.0)
    summary = summarize(
        [
            record("A", NEUROROUTE, answer_status="accepted"),
            record("B", NEUROROUTE, answer_status="accepted", evaluation=wrong),
            record("C", NEUROROUTE, answer_status="low_confidence"),
            record("C", ALWAYS_SMALL),
        ]
    )
    assert summary.neuroroute_verdicts == {
        "accepted": {"correct": 1, "wrong": 1},
        "low_confidence": {"correct": 1, "wrong": 0},
    }
    assert summary.scopes[ALL][NEUROROUTE].correct == 2  # the label changed no mark


def test_percentile_uses_linear_interpolation() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([float(n) for n in range(1, 21)], 95) == pytest.approx(19.05)
    assert percentile([30.0, 10.0, 20.0], 50) == 20.0


def test_summary_totals_savings_and_quality_changes() -> None:
    wrong = Evaluation(answered=True, correct=False, completeness=0.5)
    failed = Evaluation(answered=False, correct=False, completeness=0.0)
    records = [
        record("A", ALWAYS_SMALL, cost_usd=0.0002, latency_ms=500, total_tokens=60, evaluation=wrong),
        record("A", FIXED_LARGE_RAG, cost_usd=0.004, latency_ms=4000, total_tokens=1500),
        record("A", NEUROROUTE, cost_usd=0.001, latency_ms=1000, total_tokens=300),
        record("B", ALWAYS_SMALL, cost_usd=0.0002, latency_ms=700, total_tokens=60),
        record("B", FIXED_LARGE_RAG, cost_usd=0.004, latency_ms=2000, total_tokens=1500),
        record("B", NEUROROUTE, cost_usd=0.003, latency_ms=3000, total_tokens=900, evaluation=wrong),
        record("C", ALWAYS_SMALL, cost_usd=0.0002, latency_ms=600, total_tokens=60),
        record(
            "C", FIXED_LARGE_RAG, success=False, answer=None, error="rate limit",
            cost_usd=0.0, latency_ms=9000, total_tokens=0, input_tokens=0, output_tokens=0,
            evaluation=failed,
        ),  # fmt: skip
        record("C", NEUROROUTE, cost_usd=0.001, latency_ms=1000, total_tokens=300),
    ]
    summary = summarize(records)
    assert summary.questions == 3 and summary.paired_questions == ["A", "B"]
    assert summary.failures == {"C/fixed_large_rag": "rate limit"}

    everything = summary.scopes[ALL]
    assert everything[NEUROROUTE].correct == 2 and everything[NEUROROUTE].accuracy_pct == pytest.approx(66.67, abs=0.01)
    large = everything[FIXED_LARGE_RAG]
    # The failed run is an incorrect answer and is not in the latency figures.
    assert large.correct == 2 and large.accuracy_pct == pytest.approx(66.67, abs=0.01)
    assert large.latency.runs == 2 and large.latency.median_ms == 3000 and large.latency.max_ms == 4000
    assert large.mean_completeness_pct == pytest.approx(66.67, abs=0.01)
    assert everything[NEUROROUTE].cost_per_correct_usd == pytest.approx(0.0025)

    comparisons = {(item.scope, item.baseline): item for item in summary.comparisons}
    assert len(comparisons) == 4
    paired_large = comparisons[(PAIRED, FIXED_LARGE_RAG)]
    assert paired_large.questions == 2
    assert paired_large.cost_saved_pct == pytest.approx(50.0)  # 0.004 against 0.008
    assert paired_large.median_latency_saved_pct == pytest.approx(33.33, abs=0.01)  # 2000 v 3000
    assert paired_large.total_tokens_saved_pct == pytest.approx(60.0)
    assert paired_large.accuracy_change_pts == pytest.approx(-50.0)
    assert paired_large.neuroroute_worse == ["B"] and paired_large.neuroroute_better == []
    # Against the cheap baseline NeuroRoute costs more; that is reported, not hidden.
    paired_small = comparisons[(PAIRED, ALWAYS_SMALL)]
    assert paired_small.cost_saved_pct == pytest.approx(-900.0)
    assert paired_small.neuroroute_better == ["A"] and paired_small.neuroroute_worse == ["B"]
    all_large = comparisons[(ALL, FIXED_LARGE_RAG)]
    assert all_large.neuroroute_better == ["C"]  # the baseline failed there

    # Runs the SDK had to resend are counted, and latency is also given without them.
    resent = summarize(
        [
            record("A", NEUROROUTE, latency_ms=1000),
            record("B", NEUROROUTE, latency_ms=30000, retried_calls=1),
            record("C", NEUROROUTE, latency_ms=3000, answer_status="low_confidence", evaluation=wrong),
        ]
    ).scopes[ALL][NEUROROUTE]
    assert resent.retried_runs == 1 and resent.latency.max_ms == 30000
    assert resent.latency_without_retries.runs == 2
    assert resent.latency_without_retries.median_ms == 2000

    category = summary.by_category["simple_factual"]
    assert category[FIXED_LARGE_RAG].questions == 3 and category[FIXED_LARGE_RAG].succeeded == 2
    assert category[ALWAYS_SMALL].correct == 2


# --------------------------------------------------------------------------- #
# Planning and files
# --------------------------------------------------------------------------- #


def test_planning_makes_no_model_call() -> None:
    llm = FakeLLM(knows_the_documents)
    router = NeuroRouter(llm=llm, retriever=knowledge_base())
    plan = plan_usage(router, QUERIES)
    assert llm.calls == []
    small_id = get_settings().get_model(ModelTier.SMALL).model_id
    large_id = get_settings().get_model(ModelTier.LARGE).model_id
    assert plan.calls[ALWAYS_SMALL] == {small_id: 2}
    assert plan.calls[FIXED_LARGE_RAG] == {large_id: 2}
    assert sum(plan.calls[NEUROROUTE].values()) >= 2
    assert set(plan.neuroroute_routes) == {"T1", "T2"}
    assert plan.max_cost_usd[FIXED_LARGE_RAG] > plan.expected_cost_usd[FIXED_LARGE_RAG] > 0
    assert plan.max_cost_usd[FIXED_LARGE_RAG] > plan.max_cost_usd[ALWAYS_SMALL]


def test_results_are_saved_as_json_csv_and_markdown(tmp_path: Path) -> None:
    report, _ = run(pause_s=3.0, sleep=lambda seconds: None)
    (tmp_path / "competitive_notes.md").write_text("Checked by hand.", encoding="utf-8")
    paths = save_all(report, tmp_path)
    assert set(paths) == {
        "raw_json", "history_json", "runs_csv", "summary_json", "summary_csv", "report_md",
    }  # fmt: skip
    assert all(path.is_file() for path in paths.values())
    assert paths["history_json"].parent.name == "history"

    loaded = load_report(paths["raw_json"])
    assert loaded is not None and len(loaded.records) == 6
    assert loaded.rubric_fingerprint == rubric_fingerprint(QUERIES)
    assert loaded.records[0].answer and loaded.queries[0].rubric.key_facts

    with paths["runs_csv"].open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {row["approach"] for row in rows} == set(APPROACHES)
    assert all(row["answer"] and row["latency_ms"] and row["correct"] in "01" for row in rows)

    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert "records" not in summary and summary["summary"]["questions"] == 2
    assert set(summary["summary"]["scopes"]) == {ALL, PAIRED}
    with paths["summary_csv"].open(encoding="utf-8-sig", newline="") as handle:
        metrics = list(csv.DictReader(handle))
    assert {row["scope"] for row in metrics} == {ALL, PAIRED}
    assert any(row["metric"] == "latency_p95_ms" for row in metrics)
    assert any(row["approach"] == "neuroroute_vs_fixed_large_rag" for row in metrics)

    text = paths["report_md"].read_text(encoding="utf-8")
    for heading in (
        "## All attempted questions (2)", "## Paired: questions every approach answered (2)",
        "## Reliability", "## Latency without resent calls", "## NeuroRoute's own verdict",
        "## Resource use", "Tokens and cost by model:", "## By category", "## Per question",
        "## Method",
        "## Limits of this benchmark", "## Analyst notes",
    ):  # fmt: skip
        assert heading in text, heading
    assert "Checked by hand." in text and "3 s before every run" in text
    assert not report.live and "scripted (not live) model replies" in text  # never claims to be live
    assert report.rubric_fingerprint in text
    # Rebuilding from the saved file gives the same report.
    assert render_markdown(loaded, "Checked by hand.") == text
    assert load_report(tmp_path / "missing.json") is None
