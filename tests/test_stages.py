"""Unit tests for the five routing stages and the calculator tool."""

from __future__ import annotations

from typing import List, Optional

import pytest

from app.components.tools import CalculatorTool, ToolError, safe_eval
from app.config import ModelTier, get_settings
from app.core.confidence import ConfidenceChecker
from app.core.escalator import Escalator
from app.core.estimator import ComplexityEstimator
from app.core.executor import GraphExecutor, parse_verifier_score, split_confidence
from app.core.graph import ANSWER_NODE, RETRIEVE_NODE, VERIFY_NODE, GraphGenerator
from app.models.schemas import (
    BudgetConstraints,
    ComplexityEstimate,
    ComplexityLevel,
    ComputationGraph,
    ConfidenceScore,
    EscalationAction,
    ExecutionResult,
    GraphNode,
    NodeResult,
    NodeStatus,
    NodeType,
    QueryRequest,
    RiskLevel,
    TerminationReason,
    TokenUsage,
)
from tests.fakes import PRO_PLAN_DOC, FakeLLM, knowledge_base

SIMPLE_Q = "What is the capital of France?"
MODERATE_Q = (
    "Compare the Pro and Enterprise plans and explain which is better "
    "for a team of 20 with strict uptime needs"
)
COMPLEX_Q = (
    "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
    "design a step-by-step migration strategy, and evaluate the main risks"
)


#: Settings under which every planned verifier runs (adaptive verification off).
ALWAYS_VERIFY = get_settings().model_copy(
    update={
        "confidence": get_settings().confidence.model_copy(update={"adaptive_verification": False})
    }
)


def make_estimate(
    level: ComplexityLevel = ComplexityLevel.SIMPLE,
    risk: RiskLevel = RiskLevel.LOW,
    needs_retrieval: bool = False,
    needs_tools: bool = False,
    tier: Optional[ModelTier] = None,
) -> ComplexityEstimate:
    default_tier = {
        ComplexityLevel.SIMPLE: ModelTier.SMALL,
        ComplexityLevel.MODERATE: ModelTier.MEDIUM,
        ComplexityLevel.COMPLEX: ModelTier.LARGE,
    }[level]
    return ComplexityEstimate(
        score={"simple": 0.1, "moderate": 0.5, "complex": 0.9}[level.value],
        level=level,
        risk=risk,
        needs_retrieval=needs_retrieval,
        needs_tools=needs_tools,
        needs_verification=level is ComplexityLevel.COMPLEX or risk is RiskLevel.HIGH,
        recommended_tier=tier or (ModelTier.LARGE if risk is RiskLevel.HIGH else default_tier),
        estimated_output_tokens=300,
    )


def node_types(graph: ComputationGraph) -> List[NodeType]:
    return [node.node_type for node in graph.nodes]


# --------------------------------------------------------------------------- #
# Calculator tool
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What is 17 times 23?", "17 * 23 = 391"),
        ("calculate 15% of 240", "(15 / 100 * 240) = 36"),
        ("what is (12 + 8) / 4", "(12 + 8) / 4 = 5"),
        ("How much is 1,200 x 3", "1200 * 3 = 3600"),
        ("what is the square root of 144 plus 3 squared", "sqrt(144) + (3 ** 2) = 21"),
    ],
)
def test_calculator_evaluates_arithmetic(text: str, expected: str) -> None:
    assert CalculatorTool().run(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Is 24/7 support included?",
        "What is 24/7 support?",
        "What happened on 2026-12-03?",
        "Refunds take 5-10 days, what is that about?",
        "How many requests per minute does the Pro plan allow?",
    ],
)
def test_calculator_ignores_text_that_is_not_arithmetic(text: str) -> None:
    assert CalculatorTool().can_handle(text) is False


def test_calculator_refuses_unsafe_or_impossible_input() -> None:
    for expression in ("__import__('os').system('dir')", "1 / 0", "9 ** 9 ** 9", "abs(3)"):
        with pytest.raises(ToolError):
            safe_eval(expression)


# --------------------------------------------------------------------------- #
# Stage 1: estimator
# --------------------------------------------------------------------------- #


def test_estimator_levels_from_rules_alone() -> None:
    estimator = ComplexityEstimator()  # no LLM, no retriever: rules only
    simple = estimator.estimate(QueryRequest(query=SIMPLE_Q))
    moderate = estimator.estimate(QueryRequest(query=MODERATE_Q))
    hard = estimator.estimate(QueryRequest(query=COMPLEX_Q))

    assert (simple.level, simple.recommended_tier) == (ComplexityLevel.SIMPLE, ModelTier.SMALL)
    assert (moderate.level, moderate.recommended_tier) == (ComplexityLevel.MODERATE, ModelTier.MEDIUM)
    assert (hard.level, hard.recommended_tier) == (ComplexityLevel.COMPLEX, ModelTier.LARGE)
    assert simple.score < moderate.score < hard.score
    assert hard.needs_verification and not simple.needs_verification
    assert simple.estimator == "rules" and simple.cost_usd == 0


def test_high_risk_query_gets_the_large_model_and_a_verifier() -> None:
    estimate = ComplexityEstimator().estimate(
        QueryRequest(query="What dosage of ibuprofen is safe to take with other medication?")
    )
    assert estimate.level is ComplexityLevel.SIMPLE
    assert estimate.risk is RiskLevel.HIGH
    assert estimate.recommended_tier is ModelTier.LARGE
    assert estimate.needs_verification


def test_arithmetic_query_needs_the_calculator() -> None:
    estimator = ComplexityEstimator()
    assert estimator.estimate(QueryRequest(query="What is 17 times 23?")).needs_tools
    assert not estimator.estimate(QueryRequest(query="What is 17 times 23?", allow_tools=False)).needs_tools
    assert not estimator.estimate(QueryRequest(query=SIMPLE_Q)).needs_tools


def test_retrieval_is_decided_by_probing_the_knowledge_base() -> None:
    estimator = ComplexityEstimator(retriever=knowledge_base())
    in_kb = estimator.estimate(QueryRequest(query="How many requests does the Pro plan allow?"))
    not_in_kb = estimator.estimate(QueryRequest(query=SIMPLE_Q))
    disabled = estimator.estimate(
        QueryRequest(query="How many requests does the Pro plan allow?", allow_retrieval=False)
    )

    assert in_kb.needs_retrieval and in_kb.signals["kb_relevance"] == 0.75
    assert not not_in_kb.needs_retrieval
    assert not disabled.needs_retrieval


def test_llm_tiebreak_runs_only_when_the_rule_score_is_borderline() -> None:
    llm = FakeLLM(lambda tier, prompt, node_type: '{"complexity": "moderate", "risk": "low"}')
    # V1 behaviour: the small model is also asked at the simple/moderate cut-off.
    base = get_settings()
    both_cutoffs = base.model_copy(
        update={"estimator": base.estimator.model_copy(update={"tiebreak_at_lower_cutoff": True})}
    )
    estimator = ComplexityEstimator(both_cutoffs, llm=llm)

    # Two reasoning words give a rule score of 0.30, within 0.07 of the 0.35 cut-off.
    borderline = estimator.estimate(
        QueryRequest(query="Summarize the pros and cons of microservices versus monoliths")
    )
    assert len(llm.calls) == 1 and llm.calls[0]["tier"] is ModelTier.SMALL
    assert borderline.estimator == "rules+llm"
    assert borderline.level is ComplexityLevel.MODERATE  # the model tipped it over
    assert borderline.cost_usd > 0

    # A clear-cut query does not pay for the extra call.
    clear = estimator.estimate(QueryRequest(query=SIMPLE_Q))
    assert len(llm.calls) == 1
    assert clear.estimator == "rules"


def test_estimator_falls_back_to_rules_when_the_tiebreak_reply_is_unreadable() -> None:
    estimator = ComplexityEstimator(llm=FakeLLM(lambda tier, prompt, node_type: "not json"))
    estimate = estimator.estimate(
        QueryRequest(query="Summarize the pros and cons of microservices versus monoliths")
    )
    assert estimate.estimator == "rules"
    assert estimate.level is ComplexityLevel.SIMPLE


# --------------------------------------------------------------------------- #
# Stage 2: graph generator
# --------------------------------------------------------------------------- #


def test_default_route_for_each_level() -> None:
    generator = GraphGenerator()
    request = QueryRequest(query="q")

    simple = generator.generate(request, make_estimate(ComplexityLevel.SIMPLE))
    moderate = generator.generate(
        request, make_estimate(ComplexityLevel.MODERATE, needs_retrieval=True)
    )
    hard = generator.generate(request, make_estimate(ComplexityLevel.COMPLEX, needs_retrieval=True))

    assert simple.route_name == "direct_small"
    assert node_types(simple) == [NodeType.MODEL]

    assert moderate.route_name == "rag_medium"
    assert node_types(moderate) == [NodeType.RETRIEVAL, NodeType.MODEL]
    assert moderate.get_node(ANSWER_NODE).depends_on == [RETRIEVE_NODE]

    assert hard.route_name == "verified_large"
    assert node_types(hard) == [NodeType.RETRIEVAL, NodeType.MODEL, NodeType.VERIFIER]
    assert hard.get_node(ANSWER_NODE).tier is ModelTier.LARGE
    assert hard.get_node(VERIFY_NODE).tier is ModelTier.MEDIUM
    assert hard.get_node(VERIFY_NODE).depends_on == [ANSWER_NODE, RETRIEVE_NODE]

    assert simple.estimated_cost_usd < moderate.estimated_cost_usd < hard.estimated_cost_usd


def test_graph_adapts_the_template_to_the_query() -> None:
    generator = GraphGenerator()
    request = QueryRequest(query="q")

    # Moderate, but nothing relevant in the knowledge base: retrieval is dropped.
    no_kb = generator.generate(request, make_estimate(ComplexityLevel.MODERATE))
    assert no_kb.route_name == "direct_medium"
    assert "nothing relevant" in no_kb.rationale

    # Simple lookup of a fact that is in the knowledge base: retrieval is added.
    lookup = generator.generate(request, make_estimate(needs_retrieval=True))
    assert lookup.route_name == "rag_small"

    # Arithmetic: the calculator is added.
    sums = generator.generate(request, make_estimate(needs_tools=True))
    assert sums.route_name == "tool_small"
    assert sums.nodes[0].tool_name == "calculator"

    # High risk: strongest model plus a verifier, even for a simple question.
    risky = generator.generate(request, make_estimate(risk=RiskLevel.HIGH))
    assert risky.get_node(ANSWER_NODE).tier is ModelTier.LARGE
    assert NodeType.VERIFIER in node_types(risky)


def test_graph_is_weakened_to_fit_the_budget() -> None:
    generator = GraphGenerator()
    request = QueryRequest(query="q")
    estimate = make_estimate(ComplexityLevel.COMPLEX, needs_retrieval=True)
    full = generator.generate(request, estimate)
    # The plan is checked against its worst case, which is never below the expected cost.
    assert full.estimated_max_cost_usd >= full.estimated_cost_usd

    # A little short of the worst case: output allowances shrink, nothing is dropped.
    limit = full.estimated_max_cost_usd * 0.95
    trimmed = generator.generate(request, estimate, budget=BudgetConstraints(max_cost_usd=limit))
    assert NodeType.VERIFIER in node_types(trimmed)
    assert trimmed.get_node(ANSWER_NODE).tier is ModelTier.LARGE
    assert "limited to" in trimmed.rationale
    assert trimmed.estimated_max_cost_usd <= limit

    # Enough for the large model's worst case but not for a verifier as well.
    answer_cost = full.get_node(ANSWER_NODE).estimated_max_cost_usd
    tight = generator.generate(
        request, estimate, budget=BudgetConstraints(max_cost_usd=answer_cost * 1.01)
    )
    assert NodeType.VERIFIER not in node_types(tight)
    assert tight.get_node(ANSWER_NODE).tier is ModelTier.LARGE
    assert "verifier removed" in tight.rationale
    assert tight.estimated_max_cost_usd <= answer_cost * 1.01

    # Almost nothing: falls all the way to the small model.
    tiny = generator.generate(request, estimate, budget=BudgetConstraints(max_cost_usd=0.0000001))
    assert tiny.get_node(ANSWER_NODE).tier is ModelTier.SMALL
    assert "still exceeds" in tiny.rationale


def test_escalation_and_force_tier() -> None:
    generator = GraphGenerator()
    estimate = make_estimate(ComplexityLevel.SIMPLE)

    escalated = generator.generate(
        QueryRequest(query="q"), estimate, attempt=2, min_tier=ModelTier.MEDIUM, force_verification=True
    )
    assert escalated.attempt == 2
    assert escalated.get_node(ANSWER_NODE).tier is ModelTier.MEDIUM
    assert escalated.get_node(VERIFY_NODE).tier is ModelTier.SMALL
    assert escalated.route_name == "medium+verifier"

    forced = generator.generate(QueryRequest(query="q", force_tier=ModelTier.LARGE), estimate)
    assert forced.get_node(ANSWER_NODE).tier is ModelTier.LARGE


def test_baseline_is_the_same_fixed_route_for_any_query() -> None:
    baseline = GraphGenerator().baseline(QueryRequest(query="Hi"))
    assert baseline.route_name == "fixed-rag-large"
    assert node_types(baseline) == [NodeType.RETRIEVAL, NodeType.MODEL]
    assert baseline.get_node(ANSWER_NODE).tier is ModelTier.LARGE


# --------------------------------------------------------------------------- #
# Stage 3: executor
# --------------------------------------------------------------------------- #


def test_execution_order_respects_dependencies() -> None:
    nodes = [
        GraphNode(node_id="verify", node_type=NodeType.VERIFIER, name="v", tier=ModelTier.SMALL, depends_on=["answer"]),
        GraphNode(node_id="answer", node_type=NodeType.MODEL, name="a", tier=ModelTier.SMALL, depends_on=["retrieve"]),
        GraphNode(node_id="retrieve", node_type=NodeType.RETRIEVAL, name="r"),
    ]
    graph = ComputationGraph(route_name="test", nodes=nodes, output_node_id="answer")
    assert [node.node_id for node in GraphExecutor.execution_order(graph)] == ["retrieve", "answer", "verify"]


def test_executor_injects_context_and_parses_confidence_and_verifier_score() -> None:
    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        if node_type is NodeType.VERIFIER:
            return "SCORE: 90\nREASON: Matches the context."
        return "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 95"

    llm = FakeLLM(responder)
    request = QueryRequest(query="How many requests does the Pro plan allow?")
    graph = GraphGenerator().generate(
        request, make_estimate(ComplexityLevel.COMPLEX, needs_retrieval=True)
    )
    result = GraphExecutor(ALWAYS_VERIFY, llm=llm, retriever=knowledge_base()).execute(
        graph, request
    )

    assert result.success
    assert result.answer == "The Pro plan allows 600 requests per minute."  # confidence line removed
    retrieval, answer, verifier = result.node_results
    assert retrieval.documents == [PRO_PLAN_DOC]
    assert answer.signals == {"self_confidence": 0.95}
    assert verifier.signals == {"verifier_score": 0.90}

    # The retrieved passage reached the model, and the answer reached the verifier.
    assert PRO_PLAN_DOC.content in str(llm.calls_for(NodeType.MODEL)[0]["prompt"])
    verifier_prompt = str(llm.calls_for(NodeType.VERIFIER)[0]["prompt"])
    assert "ANSWER: The Pro plan allows 600 requests per minute." in verifier_prompt
    assert PRO_PLAN_DOC.content in verifier_prompt

    # Totals are the sum over nodes.
    assert result.cost_usd == pytest.approx(answer.cost_usd + verifier.cost_usd)
    assert result.usage.total_tokens == answer.usage.total_tokens + verifier.usage.total_tokens


def test_executor_passes_the_calculator_result_to_the_model() -> None:
    llm = FakeLLM(lambda tier, prompt, node_type: "17 times 23 is 391.\nCONFIDENCE: 99")
    request = QueryRequest(query="What is 17 times 23?")
    graph = GraphGenerator().generate(request, make_estimate(needs_tools=True))
    result = GraphExecutor(llm=llm, retriever=knowledge_base()).execute(graph, request)

    assert result.node_results[0].output == "17 * 23 = 391"
    assert "17 * 23 = 391" in str(llm.calls[0]["prompt"])
    assert result.node_results[0].cost_usd == 0


def test_execution_fails_when_the_answering_model_fails_and_verifier_is_skipped() -> None:
    llm = FakeLLM(lambda tier, prompt, node_type: None)
    request = QueryRequest(query="q")
    graph = GraphGenerator().generate(request, make_estimate(ComplexityLevel.COMPLEX))
    result = GraphExecutor(llm=llm, retriever=knowledge_base()).execute(graph, request)

    assert not result.success and result.answer is None
    assert "Simulated provider failure" in (result.error or "")
    assert result.node_results[-1].status is NodeStatus.SKIPPED


def test_confidence_and_score_parsing() -> None:
    assert split_confidence("Paris.\nCONFIDENCE: 90") == ("Paris.", 0.9)
    assert split_confidence("Paris.\n**Confidence:** 85%") == ("Paris.", 0.85)
    assert split_confidence("Paris.") == ("Paris.", None)
    # An out-of-range value is rejected, not clamped to perfect confidence.
    assert split_confidence("Paris.\nCONFIDENCE: 250") == ("Paris.", None)
    assert parse_verifier_score("SCORE: 40\nREASON: wrong number") == 0.4
    assert parse_verifier_score("no score here") is None


# --------------------------------------------------------------------------- #
# Stage 4: confidence checker
# --------------------------------------------------------------------------- #


def run_and_check(
    answer_reply: str,
    estimate: ComplexityEstimate,
    verifier_reply: str = "SCORE: 90\nREASON: ok",
    query: str = "How many requests does the Pro plan allow?",
) -> ConfidenceScore:
    def responder(tier: ModelTier, prompt: str, node_type: NodeType) -> str:
        return verifier_reply if node_type is NodeType.VERIFIER else answer_reply

    request = QueryRequest(query=query)
    graph = GraphGenerator().generate(request, estimate)
    # These tests are about how a verdict is scored, so the verifier always runs.
    result = GraphExecutor(ALWAYS_VERIFY, llm=FakeLLM(responder), retriever=knowledge_base()).execute(
        graph, request
    )
    return ConfidenceChecker().check(request, estimate, graph, result)


def test_grounded_confident_answer_passes() -> None:
    score = run_and_check(
        "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 95",
        make_estimate(needs_retrieval=True),
    )
    assert score.passed
    assert score.signals.self_assessment == 0.95
    assert score.signals.retrieval_grounding == pytest.approx(1.0)
    assert score.signals.verifier_agreement is None  # no verifier on this route
    assert "self assessment" in score.method and "verifier" not in score.method


def test_number_that_is_not_in_the_context_lowers_grounding() -> None:
    grounded = run_and_check(
        "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 95",
        make_estimate(needs_retrieval=True),
    )
    invented = run_and_check(
        "The Pro plan allows 5000 requests per minute.\nCONFIDENCE: 95",
        make_estimate(needs_retrieval=True),
    )
    assert invented.signals.retrieval_grounding < grounded.signals.retrieval_grounding
    assert invented.overall < grounded.overall


def test_hedged_and_non_answers_score_low() -> None:
    hedged = run_and_check(
        "I'm not sure, but it is probably 600 and might be higher.\nCONFIDENCE: 50",
        make_estimate(needs_retrieval=True),
    )
    assert not hedged.passed
    assert hedged.signals.answer_quality == pytest.approx(0.55)

    non_answer = run_and_check(
        "The context does not mention the request limit.\nCONFIDENCE: 90",
        make_estimate(needs_retrieval=True),
    )
    assert not non_answer.passed and non_answer.overall <= 0.40
    assert "could not answer" in non_answer.reasoning

    # A normal sentence with "does not include" is not treated as a non-answer.
    assert ConfidenceChecker.answer_quality(
        "The Starter plan does not include automatic backups.", ComplexityLevel.SIMPLE
    ) == 1.0


def test_verifier_disagreement_fails_and_high_risk_raises_the_threshold() -> None:
    disputed = run_and_check(
        "The Pro plan allows 600 requests per minute.\nCONFIDENCE: 95",
        make_estimate(ComplexityLevel.COMPLEX, needs_retrieval=True),
        verifier_reply="SCORE: 10\nREASON: The answer contradicts the context.",
    )
    assert disputed.signals.verifier_agreement == 0.10
    assert not disputed.passed

    checker = ConfidenceChecker()
    assert checker.threshold_for(RiskLevel.HIGH) > checker.threshold_for(RiskLevel.LOW)


def test_failed_execution_scores_zero() -> None:
    request = QueryRequest(query="q")
    estimate = make_estimate()
    graph = GraphGenerator().generate(request, estimate)
    failed = ExecutionResult(graph_id=graph.graph_id, success=False, error="Rate limit reached")
    score = ConfidenceChecker().check(request, estimate, graph, failed)
    assert score.overall == 0 and not score.passed and "Rate limit" in score.reasoning


# --------------------------------------------------------------------------- #
# Stage 5: escalator
# --------------------------------------------------------------------------- #


def decide(
    confidence: float,
    tier: ModelTier = ModelTier.SMALL,
    attempt: int = 1,
    with_verifier: bool = False,
    spent_cost: float = 0.0,
    budget: Optional[BudgetConstraints] = None,
    force_tier: Optional[ModelTier] = None,
    tokens: int = 500,
):
    request = QueryRequest(query="q", force_tier=force_tier)
    estimate = make_estimate()
    graph = GraphGenerator().generate(
        request, estimate, attempt=attempt, min_tier=tier, force_verification=with_verifier
    )
    execution = ExecutionResult(
        graph_id=graph.graph_id,
        answer="x",
        usage=TokenUsage(prompt_tokens=tokens, completion_tokens=tokens),
    )
    return Escalator().decide(
        request,
        estimate,
        graph,
        execution,
        ConfidenceScore(overall=confidence, threshold=0.75),
        attempt,
        spent_cost,
        100.0,
        tokens * 2,
        budget,
    )


def test_confident_answer_is_accepted() -> None:
    decision = decide(0.9)
    assert decision.action is EscalationAction.ACCEPT
    assert decision.termination_reason is TerminationReason.CONFIDENCE_MET


def test_low_confidence_escalates_one_tier_with_a_verifier() -> None:
    decision = decide(0.5, tier=ModelTier.SMALL)
    assert decision.action is EscalationAction.ESCALATE
    assert (decision.from_tier, decision.to_tier) == (ModelTier.SMALL, ModelTier.MEDIUM)
    assert decision.add_verification


def test_top_tier_adds_a_verifier_then_stops() -> None:
    without = decide(0.5, tier=ModelTier.LARGE)
    assert without.action is EscalationAction.ESCALATE
    assert without.to_tier is ModelTier.LARGE and without.add_verification

    with_verifier = decide(0.5, tier=ModelTier.LARGE, with_verifier=True)
    assert with_verifier.action is EscalationAction.TERMINATE
    assert with_verifier.termination_reason is TerminationReason.NO_HIGHER_TIER


def test_escalation_stops_at_the_limit_and_at_the_budget() -> None:
    at_limit = decide(0.5, tier=ModelTier.MEDIUM, attempt=3)  # 2 escalations already used
    assert at_limit.termination_reason is TerminationReason.MAX_ESCALATIONS_REACHED

    spent = decide(0.5, spent_cost=0.02, budget=BudgetConstraints(max_cost_usd=0.01))
    assert spent.termination_reason is TerminationReason.BUDGET_EXHAUSTED

    # Money is left, but not enough for another attempt on the next tier.
    cannot_afford = decide(
        0.5, spent_cost=0.0009, budget=BudgetConstraints(max_cost_usd=0.001), tokens=2000
    )
    assert cannot_afford.termination_reason is TerminationReason.BUDGET_EXHAUSTED
    assert "would exceed" in cannot_afford.reason


def test_forced_tier_is_never_escalated() -> None:
    decision = decide(0.5, force_tier=ModelTier.SMALL)
    assert decision.action is EscalationAction.TERMINATE
    assert decision.termination_reason is TerminationReason.NO_HIGHER_TIER


def test_loosely_related_passages_do_not_count_against_the_answer() -> None:
    weak = PRO_PLAN_DOC.model_copy(update={"score": 0.24})
    retrieval = NodeResult(
        node_id="retrieve", node_type=NodeType.RETRIEVAL, status=NodeStatus.SUCCESS, documents=[weak]
    )
    answer = "A monolith is simpler to deploy than microservices."
    assert ConfidenceChecker.retrieval_grounding(answer, retrieval) is None

    strong = retrieval.model_copy(update={"documents": [PRO_PLAN_DOC]})
    assert ConfidenceChecker.retrieval_grounding(answer, strong) is not None
