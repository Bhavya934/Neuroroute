"""Live test: the full pipeline against the real Groq API and the real index.

These tests spend real API quota (three short queries), so they never run as
part of the normal suite. They are skipped unless BOTH are true:

* GROQ_API_KEY is set in ``.env``;
* the environment variable NEUROROUTE_LIVE_TESTS is set to 1.

To run them on purpose (PowerShell):

    $env:NEUROROUTE_LIVE_TESTS = "1"; python -m pytest tests/test_live.py -v
"""

from __future__ import annotations

import os

import pytest

from app.config import get_settings
from app.models.schemas import QueryRequest, TerminationReason

#: Live tests spend real API credits, so a key alone is not enough: they run
#: only when this is set as well.  PowerShell:  $env:NEUROROUTE_LIVE_TESTS = "1"
LIVE_FLAG = "NEUROROUTE_LIVE_TESTS"

pytestmark = pytest.mark.skipif(
    os.getenv(LIVE_FLAG) != "1" or not get_settings().has_groq_key,
    reason=f"live API tests are opt-in: set {LIVE_FLAG}=1 and GROQ_API_KEY",
)

QUERIES = [
    "What is the capital of France?",
    "Compare the Pro and Enterprise plans of Acme Cloud and explain which is better "
    "for a team of 20 with strict uptime needs",
    "Analyze the trade-offs between a monolith and microservices for a 10-person team, "
    "design a step-by-step migration strategy, and evaluate the main risks",
]


@pytest.mark.parametrize("query", QUERIES)
def test_real_query_is_answered(query: str) -> None:
    from app.core.pipeline import NeuroRouter

    response = NeuroRouter().route(QueryRequest(query=query))

    assert response.termination_reason is not TerminationReason.ERROR
    assert response.answer.strip()
    assert response.total_cost_usd > 0
    assert response.usage.total_tokens > 0
    assert response.path
