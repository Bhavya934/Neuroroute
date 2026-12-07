"""Split each run's recorded latency into what can be measured separately. Offline; changes nothing.

Per run (from results/v3/runs.jsonl, which is read only):
- pacing_wait_s: the harness's wait before the run (rate-limit pacing). Never part of latency_ms.
- latency_ms: the recorded end-to-end latency (kept as recorded).
- model_call_ms: sum of the wall time of every model call (request to response, client-side).
  It includes the provider's own queueing and inference; they cannot be separated from here.
- injected_ms: injected slowdown waits (S3b, S3) plus the whole wall time of injected outage
  calls (S2: no request is sent, only a simulated error delay), inside model_call_ms.
- provider_ms: model_call_ms - injected_ms (real round trips to Groq, including natural failures).
- other_ms: latency_ms - model_call_ms (estimation, retrieval, verification logic, routing).
Reported per scenario, arm and phase: medians and P95 of latency_ms, provider_ms, injected_ms,
other_ms, and the total pacing wait. Run: .venv/Scripts/python.exe results/v3/latency_breakdown.py
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def p95(values):
    import os
    sys.path.insert(0, os.getcwd())
    os.environ.setdefault("GROQ_API_KEY", "")
    from app.tracking.benchmark_v3 import _p95  # the harness's own P95, so figures agree
    return _p95(list(values))


def split(run: dict) -> dict:
    calls = [e for e in run["events"] if e.get("kind") == "model_call"]
    model = sum(e.get("wall_ms", 0.0) for e in calls)
    injected = sum(e.get("added_ms", 0.0) + (e.get("wall_ms", 0.0) if e.get("injected") == "outage" else 0.0)
                   for e in calls)
    return {
        "latency_ms": run["latency_ms"],
        "pacing_wait_s": run["wait_before_s"],
        "model_call_ms": model,
        "injected_ms": injected,
        "provider_ms": model - injected,
        "other_ms": run["latency_ms"] - model,
        "slowest_call_ms": max((e.get("wall_ms", 0.0) - e.get("added_ms", 0.0) for e in calls
                                if e.get("injected") != "outage"), default=0.0),
    }


def describe(rows):
    out = {"runs": len(rows), "pacing_wait_total_s": round(sum(r["pacing_wait_s"] for r in rows), 1)}
    for key in ("latency_ms", "provider_ms", "injected_ms", "other_ms"):
        values = [r[key] for r in rows]
        out[key] = {"median": round(statistics.median(values), 1), "p95": round(p95(values), 1)}
    return out


def main(path: str = "results/v3/runs.jsonl") -> dict:
    runs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = defaultdict(list)
    slow_provider = []
    for run in runs:
        parts = split(run)
        groups[(run["scenario"], run["arm"], "all")].append(parts)
        groups[(run["scenario"], run["arm"], run["phase"])].append(parts)
        if parts["slowest_call_ms"] > 10_000:
            slow_provider.append({"scenario": run["scenario"], "arm": run["arm"], "position": run["position"],
                                  "question": run["question_id"], "slowest_provider_call_ms": round(parts["slowest_call_ms"]),
                                  "latency_ms": round(run["latency_ms"])})
    report = {"note": "pacing waits are outside latency_ms; provider_ms includes Groq queueing and inference (not separable here)",
              "total_pacing_wait_s": round(sum(r["wait_before_s"] for r in runs), 1),
              "groups": {f"{s}|{a}|{p}": describe(rows) for (s, a, p), rows in sorted(groups.items())},
              "provider_calls_over_10s": slow_provider}
    return report


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:]), indent=1))
