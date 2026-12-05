# Feedback-driven routing: offline simulation

**Everything in this file is simulated.** No model provider was called. Model replies, speeds, failures, documents and time are scripted by each scenario; only the router itself is real. These numbers show how the feedback layer behaves under controlled conditions. They are not measurements of the live system and must not be quoted as live improvements.

Each scenario routes the same stream of queries twice: once with feedback off (static) and once with feedback on. "Simulated correctness" is the simulator's own ground truth; "accepted" is the router's heuristic confidence check. Negative cost and latency changes mean feedback used less.

## Overview

| Scenario | Cost | Mean latency | P95 latency | Failed calls | Simulated correctness | Routes changed |
|---|---:|---:|---:|---:|---:|---:|
| Stable world (control) | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 pts | 0.0 of 300 |
| Large model rate limited, then restored | -4.1% | -17.6% | -47.8% | -19.6 | +0.0 pts | 23.2 of 300 |
| Medium model slows down under a 4 s latency budget | -1.5% | -23.2% | -23.6% | +0.0 | +0.3 pts | 40.2 of 300 |
| Small model gets worse at easy queries, then recovers | -0.5% | -2.7% | +0.0% | +0.0 | +0.0 pts | 64.6 of 300 |
| Noisy confidence signals in a stable world | +0.2% | +0.2% | +0.0% | +0.0 | +0.0 pts | 2.0 of 300 |
| Medium model becomes expensive; opt-in exploration | -7.8% | -4.3% | +0.5% | +0.0 | +0.0 pts | 21.8 of 300 |

## Overhead of the feedback layer (real time, not simulated)

Mean 0.375 ms per query across scenarios; largest single value 2.259 ms. This covers the history look-up, the second planning pass when an adjustment is suggested, the safety check and the recording. It makes no model call and loads no model.

## Stable world (control)

Nothing changes. The rule-based routes are already sensible.

*Expected:* Feedback should change little or nothing, and must not make things worse.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1194 | $0.1194 | +0.0% |
| Mean latency | 546 ms | 546 ms | +0.0% |
| P95 latency | 1654 ms | 1654 ms | +0.0% |
| Tokens | 109,199 | 109,199 | +0.0% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 11.4 | 11.4 | +0.0 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 99.5% | 99.5% | +0.0 pts |
| Simulated correctness (ground truth) | 99.5% | 99.5% | +0.0 pts |
| Queries whose route feedback changed | 0 | 0.0 |  |

Range over seeds: cost +0.0% to +0.0%, mean latency +0.0% to +0.0%, simulated correctness +0.0 pts to +0.0 pts.

## Large model rate limited, then restored

From query 100 to 199 every call to the large model fails with a rate limit after 2.5 s of retries. It works again from query 200.

*Expected:* Static routing pays for a failed call on every complex query during the outage. Feedback should set the large model aside after repeated failures, go straight to the medium model, and return to the large model after it recovers. High-risk queries must still try the large model.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1457 | $0.1399 | -4.1% |
| Mean latency | 920 ms | 757 ms | -17.6% |
| P95 latency | 3820 ms | 1996 ms | -47.8% |
| Tokens | 129,323 | 129,948 | +0.5% |
| Failed model calls | 30.6 | 11.0 | -19.6 |
| Escalations | 8.2 | 9.0 | +0.8 |
| Fallbacks | 30.6 | 11.0 | -19.6 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 97.4% | 97.4% | +0.0 pts |
| Simulated correctness (ground truth) | 97.4% | 97.4% | +0.0 pts |
| Queries whose route feedback changed | 0 | 23.2 |  |

Range over seeds: cost -9.6% to +0.0%, mean latency -21.7% to -15.9%, simulated correctness -0.3 pts to +0.7 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 pts | 0.0 | none | none |
| outage | +0.0% | -35.0% | -19.6 | +0.0 | +0.0 pts | 18.8 | query 10 | query 95 |
| after | -8.5% | +0.4% | +0.0 | +0.0 | +0.0 pts | 4.4 | query 1 | query 30 |

Adjustments per run, by kind: deprioritized model 20.4, start model 2.8.

## Medium model slows down under a 4 s latency budget

Every request carries a 4 s latency budget. From query 100 to 199 the medium model is 8 times slower than the planner assumes. It is normal again from 200.

*Expected:* Static routing keeps planning with the published speed and overruns the budget. Feedback should correct the latency estimate from measured calls, so the planner's own latency rules pick routes that fit. Fewer answers may be verified or come from the medium model while it is slow.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1123 | $0.1106 | -1.5% |
| Mean latency | 996 ms | 765 ms | -23.2% |
| P95 latency | 4840 ms | 3691 ms | -23.6% |
| Tokens | 104,595 | 110,793 | +5.9% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 8.8 | 19.4 | +10.6 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 27.4 | 12.6 | -14.8 |
| Accepted by the confidence check (heuristic) | 98.8% | 99.1% | +0.3 pts |
| Simulated correctness (ground truth) | 98.8% | 99.1% | +0.3 pts |
| Queries whose route feedback changed | 0 | 40.2 |  |

Range over seeds: cost -2.6% to -0.2%, mean latency -26.1% to -19.7%, simulated correctness +0.0 pts to +0.3 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 pts | 0.0 | none | none |
| slow | -1.6% | -35.7% | +0.0 | -14.8 | +0.8 pts | 24.0 | query 25 | query 98 |
| after | -2.5% | -1.0% | +0.0 | +0.0 | +0.0 pts | 16.2 | query 1 | query 82 |

Adjustments per run, by kind: latency estimate 25.2, start model 15.0.

## Small model gets worse at easy queries, then recovers

From query 100 to 199 the small model answers easy queries correctly only 25% of the time (and reports low confidence when wrong), so most first attempts are escalated. It recovers from query 200.

*Expected:* Static routing pays for a wasted first attempt on most easy queries. Feedback should start those queries on the medium model once enough escalations are seen, and return to the small model after re-checks show it has recovered.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1190 | $0.1185 | -0.5% |
| Mean latency | 615 ms | 599 ms | -2.7% |
| P95 latency | 1647 ms | 1647 ms | +0.0% |
| Tokens | 126,111 | 115,308 | -8.5% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 52.8 | 29.4 | -23.4 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 99.6% | 99.6% | +0.0 pts |
| Simulated correctness (ground truth) | 99.6% | 99.6% | +0.0 pts |
| Queries whose route feedback changed | 0 | 64.6 |  |

Range over seeds: cost -1.5% to +0.5%, mean latency -4.3% to -1.0%, simulated correctness +0.0 pts to +0.0 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 pts | 0.0 | none | none |
| drift | -4.8% | -11.5% | +0.0 | +0.0 | +0.0 pts | 30.4 | query 25 | query 98 |
| after | +4.6% | +8.1% | +0.0 | +0.0 | +0.0 pts | 34.2 | query 1 | query 78 |

Adjustments per run, by kind: start model 64.6.

## Noisy confidence signals in a stable world

Nothing changes, but 15% of right answers report low confidence, 10% of wrong answers report high confidence and verifiers misjudge 10% of answers.

*Expected:* Feedback should not chase the noise: few or no adjustments, and no loss of simulated correctness.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1300 | $0.1303 | +0.2% |
| Mean latency | 624 ms | 625 ms | +0.2% |
| P95 latency | 1701 ms | 1701 ms | +0.0% |
| Tokens | 130,460 | 130,591 | +0.1% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 51.0 | 51.2 | +0.2 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 97.5% | 97.5% | +0.0 pts |
| Simulated correctness (ground truth) | 99.4% | 99.4% | +0.0 pts |
| Queries whose route feedback changed | 0 | 2.0 |  |

Range over seeds: cost +0.0% to +1.0%, mean latency +0.0% to +0.9%, simulated correctness +0.0 pts to +0.0 pts.

Adjustments per run, by kind: start model 2.0.

## Medium model becomes expensive; opt-in exploration

The small model is nearly as good as the medium model on medium-hard queries (92% against 95%). From query 60 the medium model writes four times as many output tokens, so it costs and takes more. In every model, 30% of wrong answers report high confidence. Exploration is switched on (every 5th query of a kind); it is off by default.

*Expected:* Without exploration nothing can be learned about the cheaper model. With it, feedback should find that the small model is enough for medium-hard queries and prefer it. Simulated correctness may drop slightly: the acceptance signal is a heuristic.

Feedback settings changed from the defaults for this scenario: `explore_every=5`.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1493 | $0.1376 | -7.8% |
| Mean latency | 809 ms | 772 ms | -4.3% |
| P95 latency | 2146 ms | 2158 ms | +0.5% |
| Tokens | 147,633 | 145,386 | -1.4% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 8.2 | 9.8 | +1.6 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 99.6% | 99.6% | +0.0 pts |
| Simulated correctness (ground truth) | 99.0% | 99.0% | +0.0 pts |
| Queries whose route feedback changed | 0 | 21.8 |  |

Range over seeds: cost -10.6% to -4.8%, mean latency -10.2% to +2.8%, simulated correctness +0.0 pts to +0.0 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | -0.0% | +0.0 | +0.0 | +0.0 pts | 0.6 | query 51 | query 51 |
| expensive | -9.5% | -5.0% | +0.0 | +0.0 | +0.0 pts | 21.2 | query 18 | query 235 |

Adjustments per run, by kind: exploration 12.8, start model 9.0.
