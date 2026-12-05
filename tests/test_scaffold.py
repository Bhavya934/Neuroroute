"""Smoke tests for the scaffold: config and schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import TIER_ORDER, ModelTier, get_settings
from app.models.routes import ROUTE_TEMPLATES, RouteName
from app.models.schemas import (
    BaselineComparison,
    ComputationGraph,
    ConfidenceScore,
    EscalationAction,
    EscalationDecision,
    GraphNode,
    NodeType,
    QueryRequest,
    TokenUsage,
)


def test_three_tiers_are_configured_cheapest_first() -> None:
    settings = get_settings()
    assert set(settings.models) == set(ModelTier)
    prices = [settings.get_model(tier).output_price_per_m for tier in TIER_ORDER]
    assert prices == sorted(prices)


def test_cost_and_latency_estimates() -> None:
    small = get_settings().get_model(ModelTier.SMALL)
    # 1M prompt tokens + 1M completion tokens = input price + output price.
    assert small.estimate_cost(1_000_000, 1_000_000) == pytest.approx(
        small.input_price_per_m + small.output_price_per_m
    )
    assert small.estimate_latency_ms(0) == small.base_latency_ms


def test_next_tier_stops_at_the_top() -> None:
    settings = get_settings()
    assert settings.next_tier(ModelTier.SMALL) is ModelTier.MEDIUM
    assert settings.next_tier(ModelTier.LARGE) is None


def test_query_is_stripped_and_blank_is_rejected() -> None:
    assert QueryRequest(query="  hello  ").query == "hello"
    with pytest.raises(ValidationError):
        QueryRequest(query="   ")


def test_graph_rejects_unknown_dependency() -> None:
    node = GraphNode(
        node_id="answer",
        node_type=NodeType.MODEL,
        name="Small model",
        tier=ModelTier.SMALL,
        depends_on=["missing"],
    )
    with pytest.raises(ValidationError):
        ComputationGraph(route_name="direct_small", nodes=[node], output_node_id="answer")


def test_model_node_requires_a_tier() -> None:
    with pytest.raises(ValidationError):
        GraphNode(node_id="answer", node_type=NodeType.MODEL, name="No tier")


def test_confidence_passed_is_computed() -> None:
    assert ConfidenceScore(overall=0.8, threshold=0.75).passed is True
    assert ConfidenceScore(overall=0.6, threshold=0.75).passed is False


def test_escalate_decision_needs_target_tier() -> None:
    with pytest.raises(ValidationError):
        EscalationDecision(action=EscalationAction.ESCALATE, reason="low confidence")


def test_token_usage_total_and_baseline_savings() -> None:
    assert TokenUsage(prompt_tokens=100, completion_tokens=50).total_tokens == 150
    comparison = BaselineComparison(
        baseline_name="fixed-rag-large",
        baseline_cost_usd=0.004,
        baseline_latency_ms=2000,
        baseline_tokens=1500,
        neuroroute_cost_usd=0.001,
        neuroroute_latency_ms=500,
        neuroroute_tokens=400,
    )
    assert comparison.cost_saved_pct == pytest.approx(75.0)
    assert comparison.latency_saved_pct == pytest.approx(75.0)


def test_every_route_name_has_a_template() -> None:
    assert set(ROUTE_TEMPLATES) == set(RouteName)
