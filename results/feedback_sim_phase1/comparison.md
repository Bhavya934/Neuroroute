# Feedback simulation: before vs after Phase 1

**Simulated evidence only.** Every number is the feedback arm minus the static arm, averaged over the same 5 seeds x 300 queries, with the same workloads and settings as `results/feedback_sim/` (which is left untouched). *Before* is the checkpoint code (tag `checkpoint/pre-phase1-feedback`) re-run; it reproduces the saved report exactly except the wall-clock overhead line. *After* is the Phase 1 code. The simulator's verifier is close to an oracle, so 'simulated correct' is not measured accuracy.

## stable

| Slice | Arm | Cost | Mean latency | p95 latency | Failed calls | Escalations | Over budget | Simulated correct | Route changes | Last change (queries into slice) |
|---|---|---|---|---|---|---|---|---|---|---|
| whole run | before | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| whole run | after | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| stable | before | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| stable | after | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |

## outage

| Slice | Arm | Cost | Mean latency | p95 latency | Failed calls | Escalations | Over budget | Simulated correct | Route changes | Last change (queries into slice) |
|---|---|---|---|---|---|---|---|---|---|---|
| whole run | before | -4.1% | -17.6% | -47.8% | -19.6 | +0.8 | +0.0 | +0.00 pt | 23.2 {'deprioritized_model': 20.4, 'start_model': 2.8} | - |
| whole run | after | -2.2% | -17.7% | -53.1% | -19.4 | +0.0 | +0.0 | -0.13 pt | 20.6 {'deprioritized_model': 20.6} | - |
| before | before | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| before | after | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| outage | before | +0.0% | -35.0% | -10.1% | -19.6 | +0.0 | +0.0 | +0.00 pt | 18.8 {'deprioritized_model': 18.4, 'start_model': 0.4} | 95.2 |
| outage | after | +0.0% | -34.7% | -9.7% | -19.4 | +0.0 | +0.0 | +0.00 pt | 18.6 {'deprioritized_model': 18.6} | 95.2 |
| after | before | -8.5% | +0.4% | +0.9% | +0.0 | +0.8 | +0.0 | +0.00 pt | 4.4 {'start_model': 2.4, 'deprioritized_model': 2.0} | 29.7 |
| after | after | -4.7% | -0.6% | -0.1% | +0.0 | +0.0 | +0.0 | -0.40 pt | 2.0 {'deprioritized_model': 2.0} | 10.5 |

## slowdown

| Slice | Arm | Cost | Mean latency | p95 latency | Failed calls | Escalations | Over budget | Simulated correct | Route changes | Last change (queries into slice) |
|---|---|---|---|---|---|---|---|---|---|---|
| whole run | before | -1.5% | -23.2% | -23.6% | +0.0 | +10.6 | -14.8 | +0.27 pt | 40.2 {'latency_estimate': 25.2, 'start_model': 15.0} | - |
| whole run | after | -1.2% | -23.3% | -23.6% | +0.0 | +7.4 | -14.8 | +0.27 pt | 32.8 {'latency_estimate': 31.6, 'start_model': 1.2} | - |
| before | before | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| before | after | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| slow | before | -1.6% | -35.7% | -0.9% | +0.0 | +5.6 | -14.8 | +0.80 pt | 24.0 {'latency_estimate': 20.0, 'start_model': 4.0} | 97.8 |
| slow | after | -1.6% | -35.7% | -0.9% | +0.0 | +5.6 | -14.8 | +0.80 pt | 24.0 {'latency_estimate': 23.6, 'start_model': 0.4} | 97.8 |
| after | before | -2.5% | -1.0% | -5.4% | +0.0 | +5.0 | +0.0 | +0.00 pt | 16.2 {'latency_estimate': 5.2, 'start_model': 11.0} | 81.6 |
| after | after | -1.7% | -1.9% | -4.9% | +0.0 | +1.8 | +0.0 | +0.00 pt | 8.8 {'latency_estimate': 8.0, 'start_model': 0.8} | 35.8 |

## small_drift

| Slice | Arm | Cost | Mean latency | p95 latency | Failed calls | Escalations | Over budget | Simulated correct | Route changes | Last change (queries into slice) |
|---|---|---|---|---|---|---|---|---|---|---|
| whole run | before | -0.5% | -2.7% | +0.0% | +0.0 | -23.4 | +0.0 | +0.00 pt | 64.6 {'start_model': 64.6} | - |
| whole run | after | -0.7% | -3.1% | +0.0% | +0.0 | -23.0 | +0.0 | +0.00 pt | 55.2 {'start_model': 55.2} | - |
| before | before | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| before | after | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 | +0.00 pt | 0.0  | - |
| drift | before | -4.8% | -11.5% | +0.0% | +0.0 | -23.2 | +0.0 | +0.00 pt | 30.4 {'start_model': 30.4} | 97.8 |
| drift | after | -4.8% | -11.5% | +0.0% | +0.0 | -23.2 | +0.0 | +0.00 pt | 30.4 {'start_model': 30.4} | 97.8 |
| after | before | +4.6% | +8.1% | +0.0% | +0.0 | -0.2 | +0.0 | +0.00 pt | 34.2 {'start_model': 34.2} | 78.4 |
| after | after | +3.8% | +6.5% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 24.8 {'start_model': 24.8} | 65.6 |

## noisy

| Slice | Arm | Cost | Mean latency | p95 latency | Failed calls | Escalations | Over budget | Simulated correct | Route changes | Last change (queries into slice) |
|---|---|---|---|---|---|---|---|---|---|---|
| whole run | before | +0.2% | +0.2% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 2.0 {'start_model': 2.0} | - |
| whole run | after | +0.2% | +0.2% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 2.0 {'start_model': 2.0} | - |
| noisy | before | +0.2% | +0.2% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 2.0 {'start_model': 2.0} | 237.0 |
| noisy | after | +0.2% | +0.2% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 2.0 {'start_model': 2.0} | 237.0 |

## explore_cost

| Slice | Arm | Cost | Mean latency | p95 latency | Failed calls | Escalations | Over budget | Simulated correct | Route changes | Last change (queries into slice) |
|---|---|---|---|---|---|---|---|---|---|---|
| whole run | before | -7.8% | -4.3% | +0.5% | +0.0 | +1.6 | +0.0 | +0.00 pt | 21.8 {'exploration': 12.8, 'start_model': 9.0} | - |
| whole run | after | -6.4% | -2.2% | +0.7% | +0.0 | +1.2 | +0.0 | +0.00 pt | 17.8 {'exploration': 12.8, 'start_model': 5.0} | - |
| before | before | +0.0% | -0.0% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 0.6 {'exploration': 0.6} | 50.7 |
| before | after | +0.0% | -0.0% | +0.0% | +0.0 | +0.2 | +0.0 | +0.00 pt | 0.6 {'exploration': 0.6} | 50.7 |
| expensive | before | -9.5% | -5.0% | +1.7% | +0.0 | +1.4 | +0.0 | +0.00 pt | 21.2 {'exploration': 12.2, 'start_model': 9.0} | 235.4 |
| expensive | after | -7.8% | -2.5% | +1.6% | +0.0 | +1.0 | +0.0 | +0.00 pt | 17.2 {'exploration': 12.2, 'start_model': 5.0} | 226.4 |

## What changed and why (investigated per seed)

- **outage, after the outage, -0.13 pt simulated correct and smaller saving (-4.7% vs -8.5%).** The whole difference is seed 2. Before Phase 1, that seed learned "start complex queries on medium" from the queries that medium served *because large was down*, and kept it for 68 queries after recovery (12 queries, -19% cost, +2 simulated-correct). That is the contamination Phase 1 removes: forced observations are no longer compared, so no preference forms. In seeds 3 and 4 the same -1 pt appears before and after; it comes from the health cooldown still steering 2-8 complex queries away from large just after it recovers (unchanged by Phase 1).
- **slowdown, fewer escalations (+10.6 -> +7.4), slightly smaller cost saving (-1.5% -> -1.2%), faster return (last change at query 36 of the after phase instead of 82).** Before, small was preferred for moderate document queries after the slowdown because its *final* acceptance was 100%. 42% of its first attempts were escalated (first-attempt acceptance 58%, lower bound 0.40 < 0.70). Under the first-attempt rule that preference no longer forms.
- **explore_cost, smaller saving (-7.8% -> -6.4%), latency -4.3% -> -2.2%.** In seeds 1 and 3 small's first attempts on moderate queries were accepted 4 of 5 times when the decision was due (lower bound 0.51 < 0.70), so the cheaper start was not adopted; final acceptance (100%) had adopted it before. Seeds 2 and 4 still adopt it. This is a real trade-off: the stricter evidence needs more first-attempt samples, so a genuinely cheaper model is adopted later or not at all within 300 queries.
- **small_drift, after the drift: overshoot reduced but not removed** (+4.6% -> +3.8% cost, +8.1% -> +6.5% latency, last change 78 -> 66 queries into the after phase). Re-checks now use only the latest re-checks since the preference started, but a re-check still happens only on every 5th query of a kind and at least 3 are needed (both settings left as they were), so recovery is bounded by about 15 queries of that kind.
- **stable, noisy:** identical.
