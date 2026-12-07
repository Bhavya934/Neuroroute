"""Run one V3 live session: the named scenarios only, in protocol order (PROTOCOL.md rule 5).

Rule 5 splits the core over two days (day 1: S1_stable, S2_S4_outage_recovery; day 2:
S5_preference, S3b_medium_slowdown, S3_small_slowdown_check). The frozen harness has no
per-day switch, so this driver narrows ``scenarios()`` to the named keys and then calls the
harness's own ``live_run`` unchanged (same runner, cap, pacing, stopping rules, outputs;
finished scenarios are skipped as usual). The harness file is not modified, so its fingerprint
holds.

Run (after approval only):
  NEUROROUTE_V3_ALLOW_LIVE=yes .venv/Scripts/python.exe results/v3/run_live_session.py S1_stable S2_S4_outage_recovery
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.getcwd())

import app.tracking.benchmark_v3 as v3  # noqa: E402


def main(keys: list[str]) -> int:
    known = [s.key for s in v3.scenarios()]
    unknown = [k for k in keys if k not in known]
    if not keys or unknown:
        raise SystemExit(f"name scenarios from {known}; unknown: {unknown}")
    print(json.dumps({"session_scenarios": keys, "fingerprints": v3.protocol_fingerprint(v3.question_bank())}), flush=True)
    original = v3.scenarios
    v3.scenarios = lambda: [s for s in original() if s.key in keys]
    report = v3.live_run(include_optional=False)
    print(json.dumps({k: v for k, v in report.items() if k != "analysis"}, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
