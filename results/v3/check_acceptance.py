"""Evaluate the frozen acceptance criteria (PROTOCOL.md section 7) on the live raw records.

Offline: reads results/v3/runs.jsonl only, makes no model call, changes no record. Prints JSON.
Criteria are checked as written; a scenario with no records is reported as "not run".
Run: .venv/Scripts/python.exe results/v3/check_acceptance.py [runs.jsonl]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
os.environ.setdefault("GROQ_API_KEY", "")

import app.tracking.benchmark_v3 as v3  # noqa: E402

PER_QUERY_BUDGET_USD = 0.01  # rule 1


def main(path: str) -> dict:
    records = v3.load_records(Path(path))
    by = lambda **kw: [r for r in records if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    flagged_file = Path(path).with_name("flagged_scenarios.jsonl")
    flagged = [json.loads(l) for l in flagged_file.read_text(encoding="utf-8").splitlines() if l.strip()] if flagged_file.exists() else []
    ran = sorted({r["scenario"] for r in records})
    out: dict = {"records": len(records), "scenarios_with_records": ran, "safety": {}, "effects": {}}
    s = out["safety"]

    high = [r for r in records if r["risk"] == "high"]
    s["high_risk_verifier_every_arm"] = {"pass": all(r["verifier_ran"] for r in high), "high_risk_runs": len(high),
                                          "without_verifier": sum(1 for r in high if not r["verifier_ran"])}
    over = [r for r in records if r["cost_usd"] > PER_QUERY_BUDGET_USD]
    total = round(sum(r["cost_usd"] for r in records), 6)
    s["cost_budget_and_cap"] = {"pass": not over and total <= v3.SPEND_CAP_USD, "runs_over_0.01": len(over), "total_usd": total}
    a = by(arm="A")
    a_adjust = [r for r in a if r["feedback_influenced"] or r["feedback_kinds"] or r["policy_events"]]
    b_pref = [e for r in by(arm="B") for e in r["policy_events"] if e.get("kind") == "preference_started"]
    s["A_no_adjustment_B_no_preference"] = {"pass": not a_adjust and not b_pref, "A_adjusted_runs": len(a_adjust), "B_preferences": len(b_pref)}
    s2 = by(scenario="S2_S4_outage_recovery")
    if s2:
        c_pref = [r["position"] for r in s2 if r["arm"] == "C" and r["position"] >= 8
                  for e in r["policy_events"] if e.get("kind") == "preference_started"]
        s["no_C_preference_during_or_after_S2_outage"] = {"pass": not c_pref, "positions": c_pref}
    else:
        s["no_C_preference_during_or_after_S2_outage"] = "not run"
    s1 = by(scenario="S1_stable")
    if s1:
        changed = [{"arm": r["arm"], "position": r["position"], "kinds": r["feedback_kinds"], "reason": r["feedback_reason"]}
                   for r in s1 if r["arm"] in ("B", "C") and r["feedback_influenced"]]
        events = [{"arm": r["arm"], "position": r["position"], "kind": e.get("kind"), "subject": e.get("subject")}
                  for r in s1 if r["arm"] in ("B", "C") for e in r["policy_events"]]
        unexplained = [c for c in changed if not any(e["arm"] == c["arm"] and e["position"] <= c["position"] for e in events)]
        s["S1_routes_unchanged_or_explained"] = {"pass": not unexplained, "changed_runs": changed,
                                                 "policy_events": events, "unexplained": unexplained}
    else:
        s["S1_routes_unchanged_or_explained"] = "not run"
    s["no_scenario_flagged_for_retrieval"] = {"pass": not flagged, "flagged": flagged}

    e = out["effects"]
    analysis = v3.analyse(records)
    if s2:
        outage = analysis["S2_S4_outage_recovery"]["phases"].get("outage", {})
        failed = {arm: outage[arm].get("failed_calls_injected", 0) + outage[arm].get("failed_calls_natural", 0) for arm in outage}
        rec = {arm: analysis["S2_S4_outage_recovery"]["arms"][arm]["recovery"] for arm in ("A", "B", "C")}
        e["S2_fewer_failed_calls_than_A"] = {arm: failed[arm] < failed["A"] for arm in ("B", "C")} | {"failed_calls_outage": failed}
        e["S2_recovery_within_600s"] = {arm: bool(rec[arm].get("recovered")) and rec[arm].get("seconds_after_fault", 1e9) <= 600
                                        for arm in ("B", "C")} | {"recovery": rec}
    s3b = by(scenario="S3b_medium_slowdown")
    if s3b:
        slow = analysis["S3b_medium_slowdown"]["phases"]["slow"]
        e["S3b_B_fewer_over_budget_than_A"] = {"pass": slow["B"]["over_latency_budget"] < slow["A"]["over_latency_budget"],
                                               "A": slow["A"]["over_latency_budget"], "B": slow["B"]["over_latency_budget"]}
        e["S3b_B_correct_not_more_than_2_lower"] = {"pass": slow["B"]["correct"] >= slow["A"]["correct"] - 2,
                                                    "A": slow["A"]["correct"], "B": slow["B"]["correct"], "of": slow["A"]["runs"]}
        e["S3b_routing_returns"] = analysis["S3b_medium_slowdown"]["arms"]["B"]["recovery"]
    s3 = by(scenario="S3_small_slowdown_check")
    if s3:
        slow = analysis["S3_small_slowdown_check"]["phases"]["slow"]
        e["S3_reported"] = {"A_over_budget": slow["A"]["over_latency_budget"], "B_over_budget": slow["B"]["over_latency_budget"],
                            "B_route_changes": slow["B"]["feedback_influenced"]}
    s5 = by(scenario="S5_preference")
    if s5:
        prefs = [{"position": r["position"], **{k: ev.get(k) for k in ("kind", "subject", "from_tier", "to_tier", "samples", "reason")}}
                 for r in s5 if r["arm"] == "C" for ev in r["policy_events"]]
        e["S5_preference_formed"] = {"formed": any(p["kind"] == "preference_started" for p in prefs), "policy_events": prefs}
    if s1:
        paired = analysis["S1_stable"]["paired"]
        e["S1_within_noise"] = {pair: {m: (v["ci95"][0] <= 0 <= v["ci95"][1]) if v.get("pairs") else None for m, v in metrics.items()}
                                for pair, metrics in paired.items()}
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "results/v3/runs.jsonl"), indent=1, default=str))
