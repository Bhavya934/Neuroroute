"""Offline routing screen: which context and starting model each question gets.

Real estimator, planner and retriever; LLM tie-break off; mocked model (MockLLM). No API call.
Run: python results/v3/screen_routes.py > results/v3/offline_routes_pref.json
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
os.environ["GROQ_API_KEY"] = ""

from app.components.retriever import Retriever
from app.config import get_settings
from app.core.pipeline import NeuroRouter
from app.models.schemas import QueryRequest
from app.tracking.benchmark_v3 import MockLLM
from app.tracking.metrics import RequestMetrics
from app.tracking.rubrics_v3_pref import PREFERENCE_QUERIES

base = get_settings()
settings = base.model_copy(update={"estimator": base.estimator.model_copy(update={"use_llm_tiebreak": False})})
llm = MockLLM(settings, {q.query: q.rubric.reference for q in PREFERENCE_QUERIES})
router = NeuroRouter(settings, llm=llm, retriever=Retriever(settings=settings))
rows = []
for q in PREFERENCE_QUERIES:
    m = RequestMetrics.from_response(router.route(QueryRequest(query=q.query)))
    rows.append({"id": q.id, "category": m.category, "complexity": m.complexity_level.value,
                 "risk": m.risk.value, "start_tier": m.start_tier.value if m.start_tier else None,
                 "first_route": m.routes[0] if m.routes else None})
print(json.dumps({"rule": "Offline estimator + planner (LLM tie-break off, mocked model, no API call) over P01-P60.",
                  "rows": rows}, indent=1))
