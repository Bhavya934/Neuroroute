"""Route definitions: the catalogue of pathways the router can choose from.

A *route template* is a named recipe - an ordered list of components such as
"retrieve, then answer with the medium model". The graph generator
(``app.core.graph``) will pick a template for each query and turn it into a
concrete ``ComputationGraph``.

This file is declarative data only. Choosing between templates is routing
logic and belongs in ``app.core``.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.config import ModelTier
from app.models.schemas import ComplexityLevel, NodeType


class RouteName(str, Enum):
    """Names of the built-in route templates, cheapest first."""

    DIRECT_SMALL = "direct_small"
    RAG_SMALL = "rag_small"
    TOOL_SMALL = "tool_small"
    DIRECT_MEDIUM = "direct_medium"
    RAG_MEDIUM = "rag_medium"
    TOOL_MEDIUM = "tool_medium"
    VERIFIED_LARGE = "verified_large"


class RouteStep(BaseModel):
    """One component in a route template."""

    model_config = ConfigDict(frozen=True)

    node_type: NodeType
    tier: Optional[ModelTier] = None  # for MODEL / VERIFIER steps
    tool_name: Optional[str] = None  # for TOOL steps


class RouteTemplate(BaseModel):
    """A named, reusable pathway."""

    model_config = ConfigDict(frozen=True)

    name: RouteName
    description: str
    typical_use: str
    #: Steps run in order; each step receives the outputs of the ones before it.
    steps: List[RouteStep] = Field(min_length=1)


#: The built-in routes, by difficulty:
#: easy -> small model, moderate -> RAG + medium model,
#: high-risk -> multiple models + verification.
ROUTE_TEMPLATES: Dict[RouteName, RouteTemplate] = {
    RouteName.DIRECT_SMALL: RouteTemplate(
        name=RouteName.DIRECT_SMALL,
        description="Small model answers directly.",
        typical_use="Greetings, definitions, simple factual or rewrite requests.",
        steps=[RouteStep(node_type=NodeType.MODEL, tier=ModelTier.SMALL)],
    ),
    RouteName.RAG_SMALL: RouteTemplate(
        name=RouteName.RAG_SMALL,
        description="Retrieve documents, then the small model answers from them.",
        typical_use="Simple lookups of facts that are in the indexed documents.",
        steps=[
            RouteStep(node_type=NodeType.RETRIEVAL),
            RouteStep(node_type=NodeType.MODEL, tier=ModelTier.SMALL),
        ],
    ),
    RouteName.TOOL_SMALL: RouteTemplate(
        name=RouteName.TOOL_SMALL,
        description="Call a tool, then the small model writes the answer.",
        typical_use="Plain arithmetic.",
        steps=[
            RouteStep(node_type=NodeType.TOOL, tool_name="calculator"),
            RouteStep(node_type=NodeType.MODEL, tier=ModelTier.SMALL),
        ],
    ),
    RouteName.DIRECT_MEDIUM: RouteTemplate(
        name=RouteName.DIRECT_MEDIUM,
        description="Medium model answers directly.",
        typical_use="Moderate reasoning that needs no outside knowledge.",
        steps=[RouteStep(node_type=NodeType.MODEL, tier=ModelTier.MEDIUM)],
    ),
    RouteName.RAG_MEDIUM: RouteTemplate(
        name=RouteName.RAG_MEDIUM,
        description="Retrieve documents, then the medium model answers from them.",
        typical_use="Questions about the indexed documents.",
        steps=[
            RouteStep(node_type=NodeType.RETRIEVAL),
            RouteStep(node_type=NodeType.MODEL, tier=ModelTier.MEDIUM),
        ],
    ),
    RouteName.TOOL_MEDIUM: RouteTemplate(
        name=RouteName.TOOL_MEDIUM,
        description="Call a tool, then the medium model writes the answer.",
        typical_use="Arithmetic or other tasks a tool does more reliably than an LLM.",
        steps=[
            RouteStep(node_type=NodeType.TOOL, tool_name="calculator"),
            RouteStep(node_type=NodeType.MODEL, tier=ModelTier.MEDIUM),
        ],
    ),
    RouteName.VERIFIED_LARGE: RouteTemplate(
        name=RouteName.VERIFIED_LARGE,
        description="Retrieve, answer with the large model, then verify with a second model.",
        typical_use="Complex or high-risk queries where a wrong answer is costly.",
        steps=[
            RouteStep(node_type=NodeType.RETRIEVAL),
            RouteStep(node_type=NodeType.MODEL, tier=ModelTier.LARGE),
            RouteStep(node_type=NodeType.VERIFIER, tier=ModelTier.MEDIUM),
        ],
    ),
}


#: The template the graph generator starts from for each complexity level.
#: It then adapts the template to the query (see ``app.core.graph``).
DEFAULT_ROUTE_BY_LEVEL: Dict[ComplexityLevel, RouteName] = {
    ComplexityLevel.SIMPLE: RouteName.DIRECT_SMALL,
    ComplexityLevel.MODERATE: RouteName.RAG_MEDIUM,
    ComplexityLevel.COMPLEX: RouteName.VERIFIED_LARGE,
}
