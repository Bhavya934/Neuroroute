"""The five-stage execution view of one routed query, built from its trace.

Everything here is read from a ``FinalResponse``: its estimate, the graph and
results of every attempt, the confidence checks, the escalation decisions and
the step-by-step ``path``. Nothing is assumed from the route's name, so the
same code draws a live answer and a recorded benchmark run.

The five stages are the pipeline's own:

1. Estimate   - complexity, risk, whether documents or a tool are needed.
2. Plan       - the computation graph built for the attempt.
3. Execute    - retrieval, calculator and the answering model.
4. Check      - the confidence check, including the verifier call when the
                route has one (the executor runs it; its score feeds the check).
5. Decide     - accept, escalate, fall back or stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.config import ModelTier
from app.models.schemas import (
    AttemptRecord,
    EscalationAction,
    FinalResponse,
    NodeResult,
    NodeStatus,
    NodeType,
    PipelineStage,
    VerifierStatus,
)

USED = "used"
SKIPPED = "skipped"
FAILED = "failed"
OFF = "off"


@dataclass
class Stage:
    number: int
    name: str
    headline: str
    detail: str
    latency_ms: float
    cost_usd: float
    why: str
    status: str = USED  # "used", or "warning" / "stop" for the decision stage


@dataclass
class Component:
    name: str
    state: str  # used / skipped / failed / off
    note: str
    calls: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    attempts: List[int] = field(default_factory=list)


@dataclass
class Step:
    """One executed node of one attempt, for the attempt lanes."""

    kind: str  # Retrieve / Calculator / Answer / Verify
    name: str
    state: str
    detail: str
    latency_ms: float
    cost_usd: float


@dataclass
class Lane:
    attempt: int
    route: str
    steps: List[Step]
    confidence: float
    threshold: float
    passed: bool
    decision: str
    decision_detail: str
    decision_status: str


@dataclass
class ExecutionView:
    stages: List[Stage]
    lanes: List[Lane]
    components: List[Component]
    reasons: List[tuple]
    feedback_state: str  # off / unchanged / changed


_KIND = {
    NodeType.RETRIEVAL: "Retrieve",
    NodeType.TOOL: "Calculator",
    NodeType.MODEL: "Answer",
    NodeType.VERIFIER: "Verify",
}
_TIER_NAMES = {ModelTier.SMALL: "Small model", ModelTier.MEDIUM: "Medium model", ModelTier.LARGE: "Large model"}


def _tier(record: AttemptRecord, result: NodeResult) -> Optional[ModelTier]:
    try:
        return record.graph.get_node(result.node_id).tier
    except Exception:  # noqa: BLE001 - a node missing from the graph has no tier
        return None


def _state(result: NodeResult) -> str:
    if result.status is NodeStatus.SUCCESS:
        return USED
    if result.status is NodeStatus.SKIPPED:
        return SKIPPED
    return FAILED


def decision_words(record: AttemptRecord) -> tuple:
    """(title, detail, status) for an escalation decision."""
    decision = record.decision
    if decision.action is EscalationAction.ACCEPT:
        return "✓ Accept", "confidence met", "good"
    if decision.action is EscalationAction.ESCALATE:
        target = f"{decision.to_tier.value} model" if decision.to_tier else "stronger route"
        return "↑ Escalate", f"retry on {target}", "warning"
    if decision.action is EscalationAction.FALLBACK:
        target = f"{decision.to_tier.value} model" if decision.to_tier else "weaker model"
        return "↓ Fall back", f"model unavailable, using {target}", "warning"
    reason = decision.termination_reason.value.replace("_", " ") if decision.termination_reason else "stopped"
    return "■ Stop", reason, "serious"


def _step(record: AttemptRecord, result: NodeResult) -> Step:
    try:
        name = record.graph.get_node(result.node_id).name
    except Exception:  # noqa: BLE001
        name = result.node_id
    state = _state(result)
    if state == SKIPPED:
        detail = "skipped"
    elif state == FAILED:
        detail = (result.error or "failed")[:60]
    elif result.node_type is NodeType.RETRIEVAL:
        detail = f"{len(result.documents)} passages"
    elif result.node_type is NodeType.TOOL:
        detail = (result.output or "")[:40]
    else:
        detail = f"{result.usage.prompt_tokens + result.usage.completion_tokens:,} tokens"
    return Step(
        kind=_KIND.get(result.node_type, "Step"),
        name=name,
        state=state,
        detail=detail,
        latency_ms=result.latency_ms,
        cost_usd=result.cost_usd,
    )


def build_view(response: FinalResponse) -> ExecutionView:
    """Stages, attempt lanes, components and reasons for one response."""
    estimate = response.complexity
    attempts = response.attempts
    results = [(record, result) for record in attempts for result in record.execution.node_results]

    def total(node_types, field_name: str) -> float:
        return sum(
            getattr(result, field_name) for _, result in results if result.node_type in node_types
        )

    executed = (NodeType.RETRIEVAL, NodeType.TOOL, NodeType.MODEL)
    plan_ms = sum(step.latency_ms for step in response.path if step.stage is PipelineStage.GRAPH_GENERATION)
    decide_ms = sum(
        step.latency_ms
        for step in response.path
        if step.stage in (PipelineStage.ESCALATION, PipelineStage.TERMINATION)
    )
    check_ms = sum(step.latency_ms for step in response.path if step.stage is PipelineStage.CONFIDENCE_CHECK)
    check_cost = sum(record.confidence.cost_usd for record in attempts)

    first = attempts[0] if attempts else None
    last = attempts[-1] if attempts else None
    feedback = response.feedback
    feedback_state = OFF if feedback is None else ("changed" if feedback.influenced else "unchanged")

    # 1. Estimate
    needs = []
    if estimate.needs_retrieval:
        needs.append("documents")
    if estimate.needs_tools:
        needs.append("calculator")
    if estimate.needs_verification:
        needs.append("verification")
    stages = [
        Stage(
            1,
            "Estimate",
            f"{estimate.level.value.capitalize()} · {estimate.risk.value} risk",
            f"score {estimate.score:.2f} · needs {', '.join(needs) or 'no extras'}",
            estimate.latency_ms,
            estimate.cost_usd,
            estimate.reasoning,
        )
    ]
    # 2. Plan
    plan_note = f"{len(first.graph.nodes)} steps" if first else ""
    if feedback_state == "changed":
        plan_note += f" · history changed it from {feedback.original.route_name}"
    elif feedback_state == "unchanged":
        plan_note += " · history checked, no change"
    stages.append(
        Stage(2, "Plan", first.graph.route_name if first else "–", plan_note, plan_ms, 0.0,
              first.graph.rationale if first else "")
    )
    # 3. Execute
    parts = []
    for record, result in results:
        if result.node_type in executed and result.status is not NodeStatus.SKIPPED:
            tier = _tier(record, result)
            label = (tier.value if tier else _KIND[result.node_type].lower()) if result.node_type is NodeType.MODEL else _KIND[result.node_type].lower()
            if label not in parts:
                parts.append(label)
    stages.append(
        Stage(
            3,
            "Execute",
            " → ".join(parts) or "nothing ran",
            f"{len(attempts)} attempt{'s' if len(attempts) != 1 else ''}",
            total(executed, "latency_ms"),
            total(executed, "cost_usd"),
            "; ".join(
                f"attempt {record.attempt}: {record.graph.route_name}" for record in attempts
            ),
        )
    )
    # 4. Check
    verifier_calls = [result for _, result in results if result.node_type is NodeType.VERIFIER and result.status is not NodeStatus.SKIPPED]
    if last:
        conf = last.confidence
        check_detail = "verifier used" if verifier_calls else "no verifier on this route"
        if conf.verifier_status is VerifierStatus.FAILED:
            check_detail = "verifier failed"
        if not conf.passed and conf.overall >= conf.threshold:
            # The score cleared the bar but something else blocked acceptance.
            check_detail = "not accepted: " + (
                conf.blockers[0] if conf.blockers else "the answer is partial or unsupported"
            )
        stages.append(
            Stage(
                4,
                "Check",
                f"{conf.overall:.2f} vs bar {conf.threshold:.2f}",
                check_detail,
                check_ms + total((NodeType.VERIFIER,), "latency_ms"),
                check_cost + total((NodeType.VERIFIER,), "cost_usd"),
                conf.reasoning,
                "good" if conf.passed else "warning",
            )
        )
        title, detail, status = decision_words(last)
        if response.escalation_count:
            detail = f"after {response.escalation_count} escalation{'s' if response.escalation_count > 1 else ''} · {detail}"
        stages.append(Stage(5, "Decide", title, detail, decide_ms, 0.0, last.decision.reason, status))

    # Attempt lanes
    lanes = []
    for record in attempts:
        title, detail, status = decision_words(record)
        lanes.append(
            Lane(
                attempt=record.attempt,
                route=record.graph.route_name,
                steps=[_step(record, result) for result in record.execution.node_results],
                confidence=record.confidence.overall,
                threshold=record.confidence.threshold,
                passed=record.confidence.passed,
                decision=title,
                decision_detail=detail,
                decision_status=status,
            )
        )

    # Components: used, skipped or off, from the results themselves.
    components: List[Component] = []
    for tier in (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE):
        mine = [(r, x) for r, x in results if x.node_type is NodeType.MODEL and _tier(r, x) is tier]
        components.append(_component(_TIER_NAMES[tier], mine, "answer", "not chosen"))
    retrieval = [(r, x) for r, x in results if x.node_type is NodeType.RETRIEVAL]
    fetched = _component("Retrieval", retrieval, "search", estimate.retrieval_reason or "not needed")
    if fetched.state == USED:
        passages = {doc.doc_id for _, x in retrieval for doc in x.documents}
        fetched.note = f"{len(passages)} passage{'s' if len(passages) != 1 else ''} read"
    components.append(fetched)
    tool = [(r, x) for r, x in results if x.node_type is NodeType.TOOL]
    components.append(_component("Calculator", tool, "result", "no arithmetic found"))
    components.append(_component("Verifier", [(r, x) for r, x in results if x.node_type is NodeType.VERIFIER], "check", "not required for this risk and complexity"))
    components.append(
        Component(
            "Escalation",
            USED if response.escalation_count else SKIPPED,
            f"{response.escalation_count} retry on a stronger route" if response.escalation_count else "first answer decided",
            calls=response.escalation_count,
        )
    )
    if feedback_state == OFF:
        components.append(Component("Feedback", OFF, "learning from past queries is off"))
    else:
        components.append(
            Component(
                "Feedback",
                USED if feedback_state == "changed" else SKIPPED,
                "changed the route" if feedback_state == "changed" else "checked history, kept the rule-based route",
            )
        )

    reasons = [("Estimate", estimate.reasoning)]
    if estimate.retrieval_reason:
        reasons.append(("Documents", estimate.retrieval_reason))
    if feedback is not None:
        reasons.append(("Feedback", feedback.reason))
    for record in attempts:
        prefix = f"Attempt {record.attempt} · " if len(attempts) > 1 else ""
        reasons.append((f"{prefix}Plan", record.graph.rationale))
        reasons.append((f"{prefix}Check", record.confidence.reasoning))
        reasons.append((f"{prefix}Decision", record.decision.reason))
    return ExecutionView(stages, lanes, components, [r for r in reasons if r[1]], feedback_state)


def _component(name: str, items: List[tuple], noun: str, idle_note: str) -> Component:
    if not items:
        return Component(name, SKIPPED, idle_note)
    ran = [x for _, x in items if x.status is not NodeStatus.SKIPPED]
    if not ran:
        return Component(name, SKIPPED, "planned, skipped", attempts=sorted({r.attempt for r, _ in items}))
    failed = [x for x in ran if x.status is not NodeStatus.SUCCESS]
    state = FAILED if failed and len(failed) == len(ran) else USED
    model_ids = sorted({x.model_id for x in ran if x.model_id})
    note = ", ".join(model_ids) if model_ids else f"{len(ran)} {noun}{'s' if len(ran) > 1 and noun != 'passages' else ''}"
    if failed and state == USED:
        note += f" · {len(failed)} failed"
    return Component(
        name,
        state,
        note,
        calls=sum(x.model_calls for x in ran if x.model_id) or len(ran),
        latency_ms=sum(x.latency_ms for x in ran),
        cost_usd=sum(x.cost_usd for x in ran),
        attempts=sorted({r.attempt for r, x in items if x.status is not NodeStatus.SKIPPED}),
    )


def stage_latency_rows(view: ExecutionView) -> List[Dict[str, object]]:
    """Per-stage latency for the bar chart."""
    return [{"stage": f"{s.number}. {s.name}", "ms": round(s.latency_ms, 1)} for s in view.stages]
