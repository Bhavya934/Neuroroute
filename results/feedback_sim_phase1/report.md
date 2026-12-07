# Feedback-driven routing: offline simulation

**Everything in this file is simulated.** No model provider was called. Model replies, speeds, failures, documents and time are scripted by each scenario; only the router itself is real. These numbers show how the feedback layer behaves under controlled conditions. They are not measurements of the live system and must not be quoted as live improvements.

Each scenario routes the same stream of queries twice: once with feedback off (static) and once with feedback on. "Simulated correctness" is the simulator's own ground truth; "accepted" is the router's heuristic confidence check. Negative cost and latency changes mean feedback used less.

## Overview

| Scenario | Cost | Mean latency | P95 latency | Failed calls | Simulated correctness | Routes changed |
|---|---:|---:|---:|---:|---:|---:|
| Stable world (control) | +0.0% | +0.0% | +0.0% | +0.0 | +0.0 pts | 0.0 of 300 |
| Large model rate limited, then restored | -2.2% | -17.7% | -53.1% | -19.4 | -0.1 pts | 20.6 of 300 |
| Medium model slows down under a 4 s latency budget | -1.2% | -23.3% | -23.6% | +0.0 | +0.3 pts | 32.8 of 300 |
| Small model gets worse at easy queries, then recovers | -0.7% | -3.1% | +0.0% | +0.0 | +0.0 pts | 55.2 of 300 |
| Noisy confidence signals in a stable world | +0.2% | +0.2% | +0.0% | +0.0 | +0.0 pts | 2.0 of 300 |
| Medium model becomes expensive; opt-in exploration | -6.4% | -2.2% | +0.7% | +0.0 | +0.0 pts | 17.8 of 300 |

## Overhead of the feedback layer (real time, not simulated)

Mean 0.452 ms per query across scenarios; largest single value 1.945 ms. This covers the history look-up, the second planning pass when an adjustment is suggested, the safety check and the recording. It makes no model call and loads no model.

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
| Total cost | $0.1457 | $0.1423 | -2.2% |
| Mean latency | 920 ms | 757 ms | -17.7% |
| P95 latency | 3820 ms | 1791 ms | -53.1% |
| Tokens | 129,323 | 129,256 | -0.1% |
| Failed model calls | 30.6 | 11.2 | -19.4 |
| Escalations | 8.2 | 8.2 | +0.0 |
| Fallbacks | 30.6 | 11.2 | -19.4 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 97.4% | 97.3% | -0.1 pts |
| Simulated correctness (ground truth) | 97.4% | 97.3% | -0.1 pts |
| Queries whose route feedback changed | 0 | 20.6 |  |

Range over seeds: cost -8.8% to +0.0%, mean latency -21.7% to -15.9%, simulated correctness -0.3 pts to +0.0 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 pts | 0.0 | none | none |
| outage | +0.0% | -34.7% | -19.4 | +0.0 | +0.0 pts | 18.6 | query 10 | query 95 |
| after | -4.7% | -0.6% | +0.0 | +0.0 | -0.4 pts | 2.0 | query 1 | query 10 |

Adjustments per run, by kind: deprioritized model 20.6.

## Medium model slows down under a 4 s latency budget

Every request carries a 4 s latency budget. From query 100 to 199 the medium model is 8 times slower than the planner assumes. It is normal again from 200.

*Expected:* Static routing keeps planning with the published speed and overruns the budget. Feedback should correct the latency estimate from measured calls, so the planner's own latency rules pick routes that fit. Fewer answers may be verified or come from the medium model while it is slow.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1123 | $0.1109 | -1.2% |
| Mean latency | 996 ms | 764 ms | -23.3% |
| P95 latency | 4840 ms | 3691 ms | -23.6% |
| Tokens | 104,595 | 107,977 | +3.2% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 8.8 | 16.2 | +7.4 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 27.4 | 12.6 | -14.8 |
| Accepted by the confidence check (heuristic) | 98.8% | 99.1% | +0.3 pts |
| Simulated correctness (ground truth) | 98.8% | 99.1% | +0.3 pts |
| Queries whose route feedback changed | 0 | 32.8 |  |

Range over seeds: cost -2.1% to +0.8%, mean latency -26.3% to -20.2%, simulated correctness +0.0 pts to +0.3 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 pts | 0.0 | none | none |
| slow | -1.6% | -35.7% | +0.0 | -14.8 | +0.8 pts | 24.0 | query 25 | query 98 |
| after | -1.7% | -1.9% | +0.0 | +0.0 | +0.0 pts | 8.8 | query 1 | query 36 |

Adjustments per run, by kind: latency estimate 31.6, start model 1.2.

## Small model gets worse at easy queries, then recovers

From query 100 to 199 the small model answers easy queries correctly only 25% of the time (and reports low confidence when wrong), so most first attempts are escalated. It recovers from query 200.

*Expected:* Static routing pays for a wasted first attempt on most easy queries. Feedback should start those queries on the medium model once enough escalations are seen, and return to the small model after re-checks show it has recovered.

Mean of 5 seeds, 300 queries each. Simulated.

| Measure | Static | Feedback | Change |
|---|---:|---:|---:|
| Total cost | $0.1190 | $0.1182 | -0.7% |
| Mean latency | 615 ms | 596 ms | -3.1% |
| P95 latency | 1647 ms | 1647 ms | +0.0% |
| Tokens | 126,111 | 115,512 | -8.4% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 52.8 | 29.8 | -23.0 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 99.6% | 99.6% | +0.0 pts |
| Simulated correctness (ground truth) | 99.6% | 99.6% | +0.0 pts |
| Queries whose route feedback changed | 0 | 55.2 |  |

Range over seeds: cost -1.8% to +0.1%, mean latency -4.9% to -1.8%, simulated correctness +0.0 pts to +0.0 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | +0.0% | +0.0 | +0.0 | +0.0 pts | 0.0 | none | none |
| drift | -4.8% | -11.5% | +0.0 | +0.0 | +0.0 pts | 30.4 | query 25 | query 98 |
| after | +3.8% | +6.5% | +0.0 | +0.0 | +0.0 pts | 24.8 | query 1 | query 66 |

Adjustments per run, by kind: start model 55.2.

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
| Total cost | $0.1493 | $0.1397 | -6.4% |
| Mean latency | 809 ms | 790 ms | -2.2% |
| P95 latency | 2146 ms | 2161 ms | +0.7% |
| Tokens | 147,633 | 147,312 | -0.2% |
| Failed model calls | 0.0 | 0.0 | +0.0 |
| Escalations | 8.2 | 9.4 | +1.2 |
| Fallbacks | 0.0 | 0.0 | +0.0 |
| Over the latency budget | 0.0 | 0.0 | +0.0 |
| Accepted by the confidence check (heuristic) | 99.6% | 99.6% | +0.0 pts |
| Simulated correctness (ground truth) | 99.0% | 99.0% | +0.0 pts |
| Queries whose route feedback changed | 0 | 17.8 |  |

Range over seeds: cost -10.6% to -4.8%, mean latency -10.2% to +2.8%, simulated correctness +0.0 pts to +0.0 pts.

By phase (feedback against static). The last two columns say how many queries into the phase the first and the last route change happened (mean over the seeds in which the phase had any).

| Phase | Cost | Mean latency | Failed calls | Over budget | Simulated correctness | Routes changed | First change | Last change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | +0.0% | -0.0% | +0.0 | +0.0 | +0.0 pts | 0.6 | query 51 | query 51 |
| expensive | -7.8% | -2.5% | +0.0 | +0.0 | +0.0 pts | 17.2 | query 18 | query 226 |

Adjustments per run, by kind: exploration 12.8, start model 5.0.
