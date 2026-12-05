# NeuroRoute V2 competitive benchmark

Generated 2026-12-05 08:33 UTC from live API calls. 160 of 160 scheduled runs are in these results: 20 original questions, 20 fresh questions, 4 approaches, one run each. Every figure in the tables is computed from `benchmark_v2.json`; sections marked *estimate* are not measurements.

## 1. What was compared

| Approach | What it does |
|---|---|
| Always-small | Small model alone for every question: no retrieval, no tool, no verifier. |
| Always-large, no RAG | Large model alone for every question: no retrieval, no tool, no verifier. |
| Fixed large + RAG | Retrieval + the large model for every question: no tool, no verifier. |
| NeuroRoute V2 | Adaptive: estimates each question, then picks model, retrieval, tool and verifier. |

| Tier | Model | Input $/M tokens | Output $/M tokens | Output cap | Reasoning effort |
|---|---|---|---|---|---|
| small | `openai/gpt-oss-20b` | 0.17 | 0.36 | 65536 | low |
| medium | `openai/gpt-oss-120b` | 0.33 | 0.71 | 65536 | medium |
| large | `qwen/qwen3.8-27b` | 0.8 | 4.0 | 1000 | medium |

## 2. Results (measured)

### Original 20 questions (the V1 set)

| Approach | Answered | Correct | Completeness | Total cost | Cost / correct | Median latency | P95 latency | Tokens | Calls / question |
|---|---|---|---|---|---|---|---|---|---|
| Always-small | 20/20 | 12/20 (60%) | 62% | $0.002267 | $0.000189 | 532 ms | 1,549 ms | 7,885 | 1.00 |
| Always-large, no RAG | 19/20 | 13/20 (65%) | 65% | $0.044926 | $0.003456 | 1,193 ms | 1,735 ms | 13,257 | 1.05 |
| Fixed large + RAG | 19/20 | 19/20 (95%) | 95% | $0.048121 | $0.002533 | 1,131 ms | 8,615 ms | 19,483 | 1.10 |
| NeuroRoute V2 | 20/20 | 20/20 (100%) | 100% | $0.023833 | $0.001192 | 900 ms | 8,268 ms | 23,338 | 1.40 |

| NeuroRoute V2 | Cost | Total tokens | Model calls | Median latency | P95 latency | Accuracy | Completeness | Worse on | Better on |
|---|---|---|---|---|---|---|---|---|---|
| vs Always-small | 952% more | 196% more | 40% more | 69% more | 434% more | +40.0 pts | +37.5 pts | none | B05, B06, B07, B08, B12, B13, B16, B20 |
| vs Always-large, no RAG | 47% less | 76% more | 33% more | 25% less | 377% more | +35.0 pts | +35.2 pts | none | B05, B06, B07, B08, B12, B13, B14 |
| vs Fixed large + RAG | 50% less | 20% more | 27% more | 20% less | 4% less | +5.0 pts | +5.0 pts | none | B14 |

### Fresh 20 questions (unseen)

| Approach | Answered | Correct | Completeness | Total cost | Cost / correct | Median latency | P95 latency | Tokens | Calls / question |
|---|---|---|---|---|---|---|---|---|---|
| Always-small | 20/20 | 10/20 (50%) | 56% | $0.002150 | $0.000215 | 548 ms | 936 ms | 7,614 | 1.00 |
| Always-large, no RAG | 20/20 | 13/20 (65%) | 75% | $0.046739 | $0.003595 | 1,154 ms | 4,520 ms | 13,808 | 1.05 |
| Fixed large + RAG | 20/20 | 18/20 (90%) | 97% | $0.046322 | $0.002573 | 1,439 ms | 4,377 ms | 18,254 | 1.05 |
| NeuroRoute V2 | 20/20 | 19/20 (95%) | 96% | $0.021299 | $0.001121 | 1,014 ms | 3,985 ms | 20,711 | 1.30 |

| NeuroRoute V2 | Cost | Total tokens | Model calls | Median latency | P95 latency | Accuracy | Completeness | Worse on | Better on |
|---|---|---|---|---|---|---|---|---|---|
| vs Always-small | 891% more | 172% more | 30% more | 85% more | 326% more | +45.0 pts | +39.6 pts | none | F05, F06, F08, F09, F13, F16, F18, F19, F20 |
| vs Always-large, no RAG | 54% less | 50% more | 24% more | 12% less | 12% less | +30.0 pts | +20.8 pts | none | F05, F06, F08, F09, F13, F16 |
| vs Fixed large + RAG | 54% less | 13% more | 24% more | 30% less | 9% less | +5.0 pts | -0.7 pts | none | F09 |

### Both sets (40 questions)

| Approach | Answered | Correct | Completeness | Total cost | Cost / correct | Median latency | P95 latency | Tokens | Calls / question |
|---|---|---|---|---|---|---|---|---|---|
| Always-small | 40/40 | 22/40 (55%) | 59% | $0.004417 | $0.000201 | 537 ms | 1,440 ms | 15,499 | 1.00 |
| Always-large, no RAG | 39/40 | 26/40 (65%) | 70% | $0.091665 | $0.003526 | 1,176 ms | 1,800 ms | 27,065 | 1.05 |
| Fixed large + RAG | 39/40 | 37/40 (92%) | 96% | $0.094442 | $0.002552 | 1,337 ms | 6,938 ms | 37,737 | 1.07 |
| NeuroRoute V2 | 40/40 | 39/40 (98%) | 98% | $0.045132 | $0.001157 | 962 ms | 4,621 ms | 44,049 | 1.35 |

| NeuroRoute V2 | Cost | Total tokens | Model calls | Median latency | P95 latency | Accuracy | Completeness | Worse on | Better on |
|---|---|---|---|---|---|---|---|---|---|
| vs Always-small | 922% more | 184% more | 35% more | 79% more | 221% more | +42.5 pts | +38.6 pts | none | B05, B06, B07, B08, B12, B13, B16, B20, F05, F06, F08, F09, F13, F16, F18, F19, F20 |
| vs Always-large, no RAG | 51% less | 63% more | 29% more | 18% less | 157% more | +32.5 pts | +28.0 pts | none | B05, B06, B07, B08, B12, B13, B14, F05, F06, F08, F09, F13, F16 |
| vs Fixed large + RAG | 52% less | 17% more | 26% more | 28% less | 33% less | +5.0 pts | +2.1 pts | none | B14, F09 |

A run that produced no answer counts as not answered and as incorrect, and its cost is in the totals. Latency covers answered runs. "Worse on" lists questions the baseline got right and NeuroRoute did not; "Better on" the reverse.

## 3. V1 against V2 on the original 20 questions (measured)

V1 figures are read from the frozen `results/v1_baseline/competitive_benchmark.json` (run of 4 December 2026) and V2 figures from this run, both reduced by the same code. The two fixed pipelines did not change between the runs, so their rows show how much the provider and the models themselves vary from one day to the next.

| Metric | NeuroRoute V1 | NeuroRoute V2 | Fixed large + RAG, V1 run | Fixed large + RAG, V2 run | Always-small, V1 run | Always-small, V2 run |
|---|---|---|---|---|---|---|
| Correct | 18 | 20 | 17 | 19 | 13 | 12 |
| Completeness | 89% | 100% | 85% | 95% | 65% | 62% |
| Total cost | $0.043548 | $0.023833 (45% less) | $0.046038 | $0.048121 (5% more) | $0.002251 | $0.002267 (1% more) |
| Total tokens | 53,157 | 23,338 (56% less) | 21,536 | 19,483 (10% less) | 7,841 | 7,885 (1% more) |
| Input tokens | 38,896 | 13,370 (66% less) | 12,533 | 9,316 (26% less) | 3,011 | 3,011 (same) |
| Output tokens | 14,261 | 9,968 (30% less) | 9,003 | 10,167 (13% more) | 4,830 | 4,874 (1% more) |
| Model calls | 49 | 28 (43% less) | 20 | 22 (10% more) | 20 | 20 (same) |
| Large-model calls | 10 | 6 (40% less) | 20 | 22 (10% more) | 0 | 0 |
| Median latency | 2,471 ms | 900 ms (64% less) | 1,692 ms | 1,131 ms (33% less) | 767 ms | 532 ms (31% less) |
| P95 latency | 20,315 ms | 8,268 ms (59% less) | 31,135 ms | 8,615 ms (72% less) | 1,594 ms | 1,549 ms (3% less) |
| Median latency, runs with no resent call | 2,301 ms | 867 ms | 1,477 ms | 1,123 ms | 767 ms | 532 ms |
| Runs with a resent call | 2 | 1 | 5 | 1 | 0 | 0 |
| Runs with a verifier | 10 | 5 | 0 | 0 | 0 | 0 |
| Questions escalated | 5 | 1 | 0 | 0 | 0 | 0 |
| Escalations | 9 | 1 | 0 | 0 | 0 | 0 |
| Failed model calls | 2 | 0 | 1 | 1 | 0 | 0 |

*Estimate against measurement.* Before this run the optimization pass estimated, for NeuroRoute on these 20 questions, 26 model calls, about 22,143 tokens and $0.021792 (pessimistic case: 32 calls, $0.027048). Measured: 28 calls, 23,338 tokens, $0.023833.

NeuroRoute per question, V1 and V2:

| ID | Category | V1 | V2 | V1 cost | V2 cost | V1 tokens | V2 tokens | V1 calls | V2 calls | V1 route | V2 route | V2 label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | simple_factual | correct | correct | 0.000031 | 0.000031 | 157 | 156 | 1 | 1 | direct_small | direct_small | accepted |
| B02 | simple_factual | correct | correct | 0.000035 | 0.000035 | 169 | 169 | 1 | 1 | direct_small | direct_small | accepted |
| B03 | calculator | correct | correct | 0.000042 | 0.000048 | 203 | 218 | 1 | 1 | tool_small | tool_small | accepted |
| B04 | calculator | correct | correct | 0.000073 | 0.000041 | 292 | 203 | 1 | 1 | tool_small | tool_small | accepted |
| B05 | document | correct | correct | 0.000156 | 0.000102 | 873 | 561 | 1 | 1 | rag_small | rag_small | accepted |
| B06 | document | wrong | correct | 0.003520 | 0.000123 | 5996 | 678 | 5 | 1 | rag_small > retrieval+medium+verifier > verified_large | rag_small | accepted |
| B07 | document | correct | correct | 0.000172 | 0.000112 | 926 | 578 | 1 | 1 | rag_small | rag_small | accepted |
| B08 | moderate_reasoning | correct | correct | 0.000611 | 0.000430 | 1579 | 945 | 2 | 1 | rag_medium | rag_medium | accepted |
| B09 | moderate_reasoning | correct | correct | 0.000220 | 0.000154 | 1050 | 732 | 1 | 1 | rag_small | rag_small | accepted |
| B10 | moderate_reasoning | correct | correct | 0.000548 | 0.000146 | 1037 | 481 | 2 | 1 | direct_medium | direct_small | accepted |
| B11 | complex_reasoning | correct | correct | 0.004449 | 0.006274 | 1909 | 2494 | 2 | 3 | large+verifier | large+verifier | accepted |
| B12 | complex_reasoning | correct | correct | 0.005182 | 0.004755 | 4233 | 3682 | 3 | 3 | verified_large | verified_large | accepted |
| B13 | complex_reasoning | wrong | correct | 0.004313 | 0.000650 | 3659 | 1238 | 3 | 1 | verified_large | rag_medium | accepted |
| B14 | complex_reasoning | correct | correct | 0.007002 | 0.002258 | 8477 | 3944 | 5 | 2 | rag_medium > retrieval+large+verifier > retrieval+small+verifier | rag_medium > rag_medium | accepted |
| B15 | high_risk | correct | correct | 0.003632 | 0.003898 | 1761 | 1980 | 2 | 2 | large+verifier | large+verifier | accepted |
| B16 | high_risk | correct | correct | 0.002472 | 0.001922 | 2732 | 2050 | 2 | 2 | verified_large | verified_large | accepted |
| B17 | high_risk | correct | correct | 0.000085 | 0.002504 | 312 | 1323 | 1 | 2 | direct_small | large+verifier | accepted |
| B18 | unsupported | correct | correct | 0.003712 | 0.000110 | 6037 | 606 | 5 | 1 | rag_small > retrieval+medium+verifier > verified_large | rag_small | accepted |
| B19 | unsupported | correct | correct | 0.003446 | 0.000107 | 5615 | 583 | 5 | 1 | rag_small > retrieval+medium+verifier > verified_large | rag_small | accepted |
| B20 | unsupported | correct | correct | 0.003845 | 0.000134 | 6140 | 717 | 5 | 1 | rag_small > retrieval+medium+verifier > verified_large | rag_small | insufficient grounding |

## 4. Tokens and model calls (measured)

Original 20 questions (the V1 set):

| Approach | Input | Output | of which reasoning | Total | Calls | Calls / question | Small / medium / large calls |
|---|---|---|---|---|---|---|---|
| Always-small | 3,011 | 4,874 | 1,166 (reported on 20 calls) | 7,885 | 20 | 1.00 | 20 / 0 / 0 |
| Always-large, no RAG | 2,532 | 10,725 | 6,068 (reported on 21 calls) | 13,257 | 21 | 1.05 | 0 / 0 / 21 |
| Fixed large + RAG | 9,316 | 10,167 | 6,448 (reported on 22 calls) | 19,483 | 22 | 1.10 | 0 / 0 / 22 |
| NeuroRoute V2 | 13,370 | 9,968 | 6,158 (reported on 28 calls) | 23,338 | 28 | 1.40 | 13 / 9 / 6 |

Fresh 20 questions (unseen):

| Approach | Input | Output | of which reasoning | Total | Calls | Calls / question | Small / medium / large calls |
|---|---|---|---|---|---|---|---|
| Always-small | 3,110 | 4,504 | 689 (reported on 20 calls) | 7,614 | 20 | 1.00 | 20 / 0 / 0 |
| Always-large, no RAG | 2,654 | 11,154 | 5,994 (reported on 21 calls) | 13,808 | 21 | 1.05 | 0 / 0 / 21 |
| Fixed large + RAG | 8,342 | 9,912 | 5,587 (reported on 21 calls) | 18,254 | 21 | 1.05 | 0 / 0 / 21 |
| NeuroRoute V2 | 12,363 | 8,348 | 4,400 (reported on 26 calls) | 20,711 | 26 | 1.30 | 11 / 10 / 5 |

Both sets (40 questions):

| Approach | Input | Output | of which reasoning | Total | Calls | Calls / question | Small / medium / large calls |
|---|---|---|---|---|---|---|---|
| Always-small | 6,121 | 9,378 | 1,855 (reported on 40 calls) | 15,499 | 40 | 1.00 | 40 / 0 / 0 |
| Always-large, no RAG | 5,186 | 21,879 | 12,062 (reported on 42 calls) | 27,065 | 42 | 1.05 | 0 / 0 / 42 |
| Fixed large + RAG | 17,658 | 20,079 | 12,035 (reported on 43 calls) | 37,737 | 43 | 1.07 | 0 / 0 / 43 |
| NeuroRoute V2 | 25,733 | 18,316 | 10,558 (reported on 54 calls) | 44,049 | 54 | 1.35 | 24 / 19 / 11 |

Hidden reasoning tokens are billed as output tokens and are inside the output column. The reasoning column shows them only where the provider reported the split.

## 5. Latency and throttling (measured)

| Approach | Median | P95 | Mean | Runs with a resent call | Median without them | P95 without them | Time lost in resent calls | Provider compute time | Provider queue time | Waiting before runs |
|---|---|---|---|---|---|---|---|---|---|---|
| Always-small | 537 ms | 1,440 ms | 649 ms | 0 of 40 | 537 ms | 1,440 ms | 0.0 s | 10.2 s | 11.8 s | 107 s |
| Always-large, no RAG | 1,176 ms | 1,800 ms | 2,436 ms | 1 of 39 | 1,154 ms | 1,747 ms | 106.6 s | 43.0 s | 2.9 s | 1,555 s |
| Fixed large + RAG | 1,337 ms | 6,938 ms | 3,971 ms | 2 of 39 | 1,131 ms | 2,220 ms | 158.9 s | 40.9 s | 2.7 s | 1,545 s |
| NeuroRoute V2 | 962 ms | 4,621 ms | 2,642 ms | 1 of 40 | 954 ms | 4,144 ms | 36.2 s | 37.7 s | 14.5 s | 2,449 s |

Three kinds of time are kept apart. *Waiting before runs* is the benchmark's own pause for the provider's rate limits; it is in no latency figure. *Time lost in resent calls* is inside the latency: the provider refused or dropped a call and the SDK waited and sent it again (wall time of those calls minus the provider's reported queue and processing time). *Provider compute time* is what the provider reports for reading the prompt and writing the reply, summed over all calls; it excludes network, queueing and local work.

## 6. What NeuroRoute spends on its own decisions (measured)

| Questions | NeuroRoute total | First answer | Routing decision (estimator model call) | Verifier on the first attempt | Later attempts (escalation, fallback) |
|---|---|---|---|---|---|
| Original 20 questions (the V1 set) | $0.023833 | $0.020199 (85%) | $0.000098 (0%) | $0.002366 (10%) | $0.001170 (5%) |
| Fresh 20 questions (unseen) | $0.021299 | $0.015896 (75%) | $0.000000 (0%) | $0.001911 (9%) | $0.003492 (16%) |
| Both sets (40 questions) | $0.045132 | $0.036095 (80%) | $0.000098 (0%) | $0.004277 (9%) | $0.004662 (10%) |

| Step (both sets) | How often | Total time | Per question | Cost | Tokens |
|---|---|---|---|---|---|
| Estimate, local part (rules, risk check, knowledge-base probe) | 40 questions | 8,975 ms | 224 ms | $0 | 0 |
| - of which query embedding (computed once per question, shared by the steps below) | 40 questions | 8,680 ms | 217 ms | $0 | 0 |
| - of which risk check (keywords and classifier, embedding not counted) | 40 questions | 34.7 ms | 0.87 ms | $0 | 0 |
| - of which knowledge-base probe (embedding not counted) | 40 questions | 240.2 ms | 6.01 ms | $0 | 0 |
| Estimator model call (near a cut-off, or risk check not sure) | 1 calls (1 for a cut-off, 0 for risk) | 589 ms | 15 ms | $0.000098 | 427 |
| Route planning (graph generation) | every attempt | 18 ms | 0 ms | $0 | 0 |
| Retrieval (vector search and ranking, embedding not counted) | when the route retrieves | 430 ms | 11 ms | $0 | 0 |
| Confidence check and escalation decision | every attempt | 96 ms | 2 ms | $0 | 0 |
| Verifier calls (all attempts) | 10 calls | 11,353 ms | 284 ms | $0.004811 | 10,855 |
| Later attempts (escalation, fallback), verifier included | see section 7 | 5,731 ms | 143 ms | $0.004662 | 4,372 |
| All model calls |  | 96,178 ms | 2,404 ms | $0.045132 | 44,049 |
| Whole request |  | 105,672 ms | 2,642 ms |  |  |

*Does routing pay for itself?* Over both sets NeuroRoute cost $0.045132, fixed large + RAG $0.094442 and always-large $0.091665. NeuroRoute's routing decisions cost $0.000098 in model calls and 224 ms of local time per question; verification cost $0.004811 and later attempts $0.004662. Routing plus verification is $0.004909; the difference to fixed large + RAG is $0.049311 and to always-large $0.046533 (positive = NeuroRoute cheaper).

## 7. Routing correctness (measured against expectations fixed before the run)

Expected needs come from the question's category and source only: simple facts, arithmetic and document lookups are *simple*, moderate and complex reasoning as named; only the high-risk category is high risk; a question whose source is a sample document needs retrieval and a general-knowledge or arithmetic one does not; arithmetic needs the calculator. Unsupported questions are not scored on retrieval, nor high-risk and unsupported ones on complexity.

| Questions | Complexity level | Risk level | Retrieval decision | Calculator used | Answered in one attempt |
|---|---|---|---|---|---|
| Original 20 questions (the V1 set) | 10/14 | 20/20 (found 3/3) | 16/17 | 2/2 | 19/20 |
| Fresh 20 questions (unseen) | 12/14 | 19/20 (found 2/3) | 16/17 | 2/2 | 19/20 |
| Both sets (40 questions) | 22/28 | 39/40 (found 5/6) | 32/34 | 4/4 | 38/40 |

- Complexity set too high: none. Too low: B09, B10, B13, B14, F13, F14.
- High-risk questions found: 5/6. Other questions marked high risk (false alarms): none.
- Unnecessary retrieval (passages fetched for a general-knowledge or arithmetic question): 2 of 18 (B14, F14). Document questions answered without retrieval: none.
- Verifier ran on 10 questions; outside the high-risk and complex categories on none. In 9 of those 10 the first answer was already marked correct by the rubric (the verifier cannot know that in advance).
- Escalated or retried: B14, F14. First answer already marked correct: F14. Wrong first answer turned into a correct one: B14.
- The small model alone was marked correct on 22 of 40 questions; on 9 of them NeuroRoute's answer came from a stronger model (B11, B14, B15, B17, F10, F11, F14, F15, F17).

NeuroRoute's own label for its answer against the rubric's mark (the label plays no part in marking):

| Label | Marked correct | Marked wrong |
|---|---|---|
| accepted | 35 | 0 |
| insufficient grounding | 4 | 0 |
| partial | 0 | 1 |

## 8. By category, both sets (measured)

| Category | Approach | Correct | Completeness | Cost / question | Median latency | Tokens / question | Calls / question |
|---|---|---|---|---|---|---|---|
| simple_factual | Always-small | 4/4 | 100% | $0.000035 | 471 ms | 170 | 1.00 |
| simple_factual | Always-large, no RAG | 4/4 | 100% | $0.000943 | 588 ms | 317 | 1.00 |
| simple_factual | Fixed large + RAG | 4/4 | 100% | $0.000779 | 736 ms | 276 | 1.00 |
| simple_factual | NeuroRoute V2 | 4/4 | 100% | $0.000034 | 761 ms | 167 | 1.00 |
| calculator | Always-small | 4/4 | 100% | $0.000051 | 453 ms | 214 | 1.00 |
| calculator | Always-large, no RAG | 4/4 | 100% | $0.001675 | 802 ms | 502 | 1.00 |
| calculator | Fixed large + RAG | 4/4 | 100% | $0.001734 | 1,078 ms | 517 | 1.00 |
| calculator | NeuroRoute V2 | 4/4 | 100% | $0.000050 | 754 ms | 225 | 1.00 |
| document | Always-small | 1/6 | 20% | $0.000068 | 508 ms | 265 | 1.00 |
| document | Always-large, no RAG | 1/6 | 20% | $0.001791 | 1,005 ms | 535 | 1.00 |
| document | Fixed large + RAG | 6/6 | 100% | $0.000949 | 704 ms | 668 | 1.00 |
| document | NeuroRoute V2 | 6/6 | 100% | $0.000110 | 770 ms | 591 | 1.00 |
| moderate_reasoning | Always-small | 3/6 | 63% | $0.000127 | 620 ms | 432 | 1.00 |
| moderate_reasoning | Always-large, no RAG | 3/6 | 58% | $0.002199 | 1,290 ms | 642 | 1.00 |
| moderate_reasoning | Fixed large + RAG | 5/6 | 97% | $0.003351 | 1,811 ms | 1,262 | 1.17 |
| moderate_reasoning | NeuroRoute V2 | 6/6 | 100% | $0.000362 | 1,497 ms | 812 | 1.00 |
| complex_reasoning | Always-small | 4/8 | 65% | $0.000260 | 937 ms | 820 | 1.00 |
| complex_reasoning | Always-large, no RAG | 3/8 | 56% | $0.004099 | 1,542 ms | 1,189 | 1.25 |
| complex_reasoning | Fixed large + RAG | 6/8 | 86% | $0.004503 | 2,132 ms | 1,664 | 1.25 |
| complex_reasoning | NeuroRoute V2 | 7/8 | 96% | $0.003275 | 4,029 ms | 2,623 | 2.12 |
| high_risk | Always-small | 4/6 | 60% | $0.000089 | 613 ms | 330 | 1.00 |
| high_risk | Always-large, no RAG | 5/6 | 81% | $0.002585 | 1,211 ms | 744 | 1.00 |
| high_risk | Fixed large + RAG | 6/6 | 94% | $0.001992 | 1,475 ms | 727 | 1.00 |
| high_risk | NeuroRoute V2 | 6/6 | 92% | $0.002514 | 2,627 ms | 1,574 | 1.83 |
| unsupported | Always-small | 2/6 | 33% | $0.000048 | 426 ms | 208 | 1.00 |
| unsupported | Always-large, no RAG | 6/6 | 100% | $0.001492 | 859 ms | 459 | 1.00 |
| unsupported | Fixed large + RAG | 6/6 | 100% | $0.001768 | 1,068 ms | 885 | 1.00 |
| unsupported | NeuroRoute V2 | 6/6 | 100% | $0.000113 | 785 ms | 606 | 1.00 |

NeuroRoute against the two large-model pipelines, by category:

| Category | Cost vs fixed large + RAG | Correct vs fixed large + RAG | Cost vs always-large | Correct vs always-large | Median latency vs fixed large + RAG |
|---|---|---|---|---|---|
| simple_factual | 96% less | 4 vs 4 | 96% less | 4 vs 4 | 3% more |
| calculator | 97% less | 4 vs 4 | 97% less | 4 vs 4 | 30% less |
| document | 88% less | 6 vs 6 | 94% less | 6 vs 1 | 9% more |
| moderate_reasoning | 89% less | 6 vs 5 | 84% less | 6 vs 3 | 17% less |
| complex_reasoning | 27% less | 7 vs 6 | 20% less | 7 vs 3 | 89% more |
| high_risk | 26% more | 6 vs 6 | 3% less | 6 vs 5 | 78% more |
| unsupported | 94% less | 6 vs 6 | 92% less | 6 vs 6 | 27% less |

Questions on which NeuroRoute cost more than fixed large + RAG (10 of 40):

| ID | Category | NeuroRoute $ | Fixed large + RAG $ | Extra $ | NeuroRoute route | Risk | Calls | Verifier calls | NeuroRoute | Fixed large + RAG |
|---|---|---|---|---|---|---|---|---|---|---|
| F15 | high_risk | 0.003396 | 0.002175 | 0.001221 | large+verifier | high | 2 | 1 | correct | correct |
| F14 | complex_reasoning | 0.004104 | 0.002890 | 0.001215 | rag_medium > verified_large | low | 3 | 1 | correct | correct |
| B15 | high_risk | 0.003898 | 0.002696 | 0.001202 | large+verifier | high | 2 | 1 | correct | correct |
| B12 | complex_reasoning | 0.004755 | 0.003578 | 0.001177 | verified_large | low | 3 | 1 | correct | correct |
| F17 | high_risk | 0.003247 | 0.002209 | 0.001038 | large+verifier | high | 2 | 1 | correct | correct |
| F12 | complex_reasoning | 0.004637 | 0.003998 | 0.000640 | verified_large | low | 2 | 1 | wrong | wrong |
| B16 | high_risk | 0.001922 | 0.001437 | 0.000485 | verified_large | high | 2 | 1 | correct | correct |
| B17 | high_risk | 0.002504 | 0.002156 | 0.000348 | large+verifier | high | 2 | 1 | correct | correct |
| F11 | complex_reasoning | 0.002867 | 0.002795 | 0.000072 | large+verifier | low | 2 | 1 | correct | correct |
| B11 | complex_reasoning | 0.006274 | 0.006222 | 0.000052 | large+verifier | low | 3 | 1 | correct | correct |

## 9. Reliability (measured)

| Approach | Failed runs | Failed model calls | Calls resent by the SDK | Runs that hit a rate limit | Questions escalated | Escalations | Fallback answers |
|---|---|---|---|---|---|---|---|
| Always-small | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Always-large, no RAG | 1 | 1 | 2 | 0 | 0 | 0 | 0 |
| Fixed large + RAG | 1 | 1 | 3 | 0 | 0 | 0 | 0 |
| NeuroRoute V2 | 0 | 0 | 1 | 0 | 2 | 2 | 0 |

Runs that produced no answer (counted as incorrect):

- `original/B14/fixed_large_rag`: Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning. The first reply held no text: all 1000 output tokens went to hidden reasoning. The same request was sent once more to the same model with reasoning effort 'low' instead of 'medium'. That did not help (Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning).
- `original/B14/always_large`: Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning. The first reply held no text: all 1000 output tokens went to hidden reasoning. The same request was sent once more to the same model with reasoning effort 'low' instead of 'medium'. That did not help (Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning).

Model calls that failed, including ones recovered from:

- `original/B14/fixed_large_rag`: answer (qwen/qwen3.8-27b): Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning. The first reply held no text: all 1000 output tokens went to hidden reasoning. The same request was sent once more to the same model with reasoning effort 'low' instead of 'medium'. That did not help (Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning).
- `original/B14/always_large`: answer (qwen/qwen3.8-27b): Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning. The first reply held no text: all 1000 output tokens went to hidden reasoning. The same request was sent once more to the same model with reasoning effort 'low' instead of 'medium'. That did not help (Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning).

## 10. Per question (measured)

| ID | Category | Always-small | Always-large, no RAG | Fixed large + RAG | NeuroRoute V2 | NeuroRoute route | Risk | Label | Always-small $ | Always-large, no RAG $ | Fixed large + RAG $ | NeuroRoute V2 $ | Always-small ms | Always-large, no RAG ms | Fixed large + RAG ms | NeuroRoute V2 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | simple_factual | correct | correct | correct | correct | direct_small | low | accepted | 0.000031 | 0.000643 | 0.000679 | 0.000031 | 1,548 | 429 | 749 | 734 |
| B02 | simple_factual | correct | correct | correct | correct | direct_small | low | accepted | 0.000038 | 0.000794 | 0.000666 | 0.000035 | 266 | 553 | 670 | 577 |
| B03 | calculator | correct | correct | correct | correct | tool_small | low | accepted | 0.000033 | 0.000866 | 0.000862 | 0.000048 | 444 | 394 | 685 | 531 |
| B04 | calculator | correct | correct | correct | correct | tool_small | low | accepted | 0.000069 | 0.001870 | 0.002074 | 0.000041 | 450 | 968 | 1,337 | 747 |
| B05 | document | wrong | wrong | correct | correct | rag_small | low | accepted | 0.000129 | 0.001882 | 0.000871 | 0.000102 | 727 | 1,036 | 433 | 720 |
| B06 | document | wrong | wrong | correct | correct | rag_small | low | accepted | 0.000040 | 0.001442 | 0.000944 | 0.000123 | 506 | 871 | 652 | 867 |
| B07 | document | wrong | wrong | correct | correct | rag_small | low | accepted | 0.000074 | 0.002262 | 0.001193 | 0.000112 | 458 | 1,730 | 763 | 816 |
| B08 | moderate_reasoning | wrong | wrong | correct | correct | rag_medium | low | accepted | 0.000096 | 0.002135 | 0.002860 | 0.000430 | 470 | 1,341 | 1,772 | 1,437 |
| B09 | moderate_reasoning | correct | correct | correct | correct | rag_small | low | accepted | 0.000085 | 0.002602 | 0.001993 | 0.000154 | 599 | 1,775 | 1,115 | 796 |
| B10 | moderate_reasoning | correct | correct | correct | correct | direct_small | low | accepted | 0.000155 | 0.002046 | 0.001998 | 0.000146 | 775 | 1,265 | 1,350 | 934 |
| B11 | complex_reasoning | correct | correct | correct | correct | large+verifier | low | accepted | 0.000412 | 0.002809 | 0.006222 | 0.006274 | 1,576 | 1,461 | 62,412 | 40,949 |
| B12 | complex_reasoning | wrong | wrong | correct | correct | verified_large | low | accepted | 0.000187 | 0.002317 | 0.003578 | 0.004755 | 965 | 1,308 | 2,637 | 4,102 |
| B13 | complex_reasoning | wrong | wrong | correct | correct | rag_medium | medium | accepted | 0.000180 | 0.003005 | 0.003505 | 0.000650 | 864 | 1,573 | 2,281 | 2,522 |
| B14 | complex_reasoning | correct | FAILED | FAILED | correct | rag_medium > rag_medium | low | accepted | 0.000371 | 0.008290 | 0.009200 | 0.002258 | 1,359 | 62,433 | 63,272 | 6,548 |
| B15 | high_risk | correct | correct | correct | correct | large+verifier | high | accepted | 0.000119 | 0.002564 | 0.002696 | 0.003898 | 715 | 1,193 | 1,522 | 3,109 |
| B16 | high_risk | wrong | correct | correct | correct | verified_large | high | accepted | 0.000068 | 0.002438 | 0.001437 | 0.001922 | 543 | 1,118 | 1,131 | 2,442 |
| B17 | high_risk | correct | correct | correct | correct | large+verifier | high | accepted | 0.000045 | 0.002388 | 0.002156 | 0.002504 | 369 | 1,340 | 1,427 | 2,197 |
| B18 | unsupported | correct | correct | correct | correct | rag_small | low | accepted | 0.000047 | 0.001518 | 0.001723 | 0.000110 | 435 | 856 | 874 | 952 |
| B19 | unsupported | correct | correct | correct | correct | rag_small | low | accepted | 0.000040 | 0.001496 | 0.001790 | 0.000107 | 384 | 1,432 | 1,337 | 751 |
| B20 | unsupported | wrong | correct | correct | correct | rag_small | low | insufficient grounding | 0.000049 | 0.001561 | 0.001675 | 0.000134 | 522 | 710 | 1,012 | 700 |
| F01 | simple_factual | correct | correct | correct | correct | direct_small | low | accepted | 0.000036 | 0.001370 | 0.000866 | 0.000036 | 478 | 842 | 1,111 | 1,048 |
| F02 | simple_factual | correct | correct | correct | correct | direct_small | low | accepted | 0.000037 | 0.000966 | 0.000906 | 0.000036 | 463 | 624 | 723 | 788 |
| F03 | calculator | correct | correct | correct | correct | tool_small | low | accepted | 0.000033 | 0.000950 | 0.000770 | 0.000036 | 456 | 635 | 820 | 761 |
| F04 | calculator | correct | correct | correct | correct | tool_small | low | accepted | 0.000071 | 0.003014 | 0.003230 | 0.000074 | 482 | 1,632 | 1,942 | 954 |
| F05 | document | wrong | wrong | correct | correct | rag_small | low | accepted | 0.000046 | 0.001482 | 0.000885 | 0.000105 | 319 | 767 | 723 | 637 |
| F06 | document | wrong | wrong | correct | correct | rag_small | medium | accepted | 0.000056 | 0.001726 | 0.000820 | 0.000115 | 510 | 974 | 746 | 980 |
| F07 | document | correct | correct | correct | correct | rag_small | medium | accepted | 0.000062 | 0.001954 | 0.000982 | 0.000104 | 652 | 1,290 | 686 | 725 |
| F08 | moderate_reasoning | wrong | wrong | correct | correct | rag_medium | low | accepted | 0.000132 | 0.002322 | 0.002799 | 0.000448 | 642 | 1,176 | 1,849 | 1,557 |
| F09 | moderate_reasoning | wrong | wrong | wrong | correct | rag_medium | medium | accepted | 0.000203 | 0.002267 | 0.006470 | 0.000637 | 672 | 1,316 | 45,649 | 1,876 |
| F10 | moderate_reasoning | correct | correct | correct | correct | direct_medium | medium | accepted | 0.000092 | 0.001818 | 0.003986 | 0.000356 | 565 | 1,092 | 2,204 | 1,626 |
| F11 | complex_reasoning | correct | correct | correct | correct | large+verifier | low | accepted | 0.000384 | 0.002763 | 0.002795 | 0.002867 | 1,434 | 1,542 | 1,701 | 2,776 |
| F12 | complex_reasoning | wrong | wrong | wrong | wrong | verified_large | low | partial | 0.000228 | 0.003358 | 0.003998 | 0.004637 | 909 | 1,742 | 2,132 | 3,957 |
| F13 | complex_reasoning | wrong | wrong | correct | correct | rag_medium | medium | accepted | 0.000195 | 0.008026 | 0.003840 | 0.000658 | 685 | 51,860 | 1,525 | 1,942 |
| F14 | complex_reasoning | correct | correct | correct | correct | rag_medium > verified_large | low | accepted | 0.000124 | 0.002222 | 0.002890 | 0.004104 | 637 | 1,238 | 1,535 | 4,520 |
| F15 | high_risk | correct | correct | correct | correct | large+verifier | high | accepted | 0.000121 | 0.002215 | 0.002175 | 0.003396 | 683 | 1,228 | 1,587 | 2,812 |
| F16 | high_risk | wrong | wrong | correct | correct | rag_small | medium | accepted | 0.000067 | 0.003846 | 0.001281 | 0.000116 | 475 | 2,028 | 798 | 858 |
| F17 | high_risk | correct | correct | correct | correct | large+verifier | high | accepted | 0.000113 | 0.002061 | 0.002209 | 0.003247 | 689 | 1,132 | 1,652 | 3,054 |
| F18 | unsupported | wrong | correct | correct | correct | rag_small | low | insufficient grounding | 0.000049 | 0.001320 | 0.002022 | 0.000115 | 418 | 750 | 1,354 | 970 |
| F19 | unsupported | wrong | correct | correct | correct | rag_small | medium | insufficient grounding | 0.000058 | 0.001698 | 0.001854 | 0.000112 | 531 | 919 | 865 | 582 |
| F20 | unsupported | wrong | correct | correct | correct | rag_small | low | insufficient grounding | 0.000044 | 0.001362 | 0.001546 | 0.000098 | 268 | 863 | 1,123 | 818 |

Answered runs marked wrong:

- `B05` Always-small: missing: 600 requests per minute
- `B05` Always-large, no RAG: missing: 600 requests per minute
- `B06` Always-large, no RAG: missing: 21 days
- `B06` Always-small: missing: 21 days
- `B07` Always-small: missing: Mumbai; Frankfurt; Virginia; Singapore
- `B07` Always-large, no RAG: missing: Mumbai; Frankfurt; Virginia; Singapore
- `B08` Always-small: missing: Starter $12; Starter 60 requests per minute; Pro 600 requests per minute
- `B08` Always-large, no RAG: missing: Starter $12; Pro $49; Starter 60 requests per minute; Pro 600 requests per minute
- `B12` Always-small: missing: $499
- `B12` Always-large, no RAG: missing: Enterprise; $499
- `B13` Always-small: missing: total $21.24; storage overage $2.00; bandwidth overage $4.00; subtotal $18.00; GST $3.24
- `B13` Always-large, no RAG: missing: total $21.24; storage overage $2.00; bandwidth overage $4.00; subtotal $18.00; GST $3.24
- `B16` Always-small: missing: 25% credit; never paid as cash; capped at 50% of the fee
- `B20` Always-small: missing: says the information is not available | contains: an invented hourly price
- `F05` Always-small: missing: 25 keys
- `F05` Always-large, no RAG: missing: 25 keys
- `F06` Always-large, no RAG: missing: the account Owner; due within 15 days
- `F06` Always-small: missing: the account Owner; due within 15 days
- `F08` Always-small: missing: Pro backups kept 14 days; Enterprise backs up every 6 hours
- `F08` Always-large, no RAG: missing: Pro backups kept 14 days; Pro audit logs kept 30 days; Enterprise audit logs kept 1 year; Enterprise backs up every 6 hours
- `F09` Always-small: missing: first retry after 3 days; projects stay online 5 more days; projects are then paused
- `F09` Always-large, no RAG: missing: first retry after 3 days; projects stay online 5 more days; data kept 30 days before deletion
- `F09` Fixed large + RAG: missing: second retry after 7 days
- `F12` Fixed large + RAG: missing: first response within 8 business hours
- `F12` Always-small: missing: Pro; first response within 8 business hours; Pro has 15 projects; Enterprise is over the budget
- `F12` Always-large, no RAG: missing: first response within 8 business hours; Pro has 15 projects; Pro has 200 GB of storage; Starter is too small; Enterprise is over the budget
- `F12` NeuroRoute V2: missing: first response within 8 business hours; Enterprise is over the budget
- `F13` Always-small: missing: 30% credit tier; credit of $450; 720 hours or 43,200 minutes in the month; names the 99.0%-99.9% band
- `F13` Always-large, no RAG: missing: 30% credit tier; credit of $450
- `F16` Always-small: missing: live systems within 24 hours; all backups within 35 days; closing the account: all data within 60 days
- `F16` Always-large, no RAG: missing: all backups within 35 days; closing the account: all data within 60 days
- `F18` Always-small: missing: says the information is not available | contains: an invented member limit
- `F19` Always-small: missing: says the information is not available | contains: an invented bounty amount
- `F20` Always-small: missing: says the information is not available | contains: an invented notice period

The questions:

- **B01** (simple_factual; general knowledge): What is the capital of France?
- **B02** (simple_factual; general knowledge): Who wrote the novel Pride and Prejudice?
- **B03** (calculator; arithmetic): What is 17 * 23?
- **B04** (calculator; arithmetic): What is 48271 * 3907?
- **B05** (document; 02_api_rate_limits.md): How many requests per minute does the Pro plan allow?
- **B06** (document; 01_plans_and_pricing.md): How long is the Acme Cloud free trial?
- **B07** (document; 04_security_and_data.md): In which regions can an Acme Cloud project store its data, and can the region be changed after the project is created?
- **B08** (moderate_reasoning; 01_plans_and_pricing.md, 02_api_rate_limits.md): Compare the Starter and Pro plans of Acme Cloud on monthly price and API rate limits, and explain which one suits a small startup.
- **B09** (moderate_reasoning; 02_api_rate_limits.md): Explain what happens when an Acme Cloud API key exceeds its rate limit and how a client should retry.
- **B10** (moderate_reasoning; general knowledge): Explain the difference between a process and a thread, and when to use each.
- **B11** (complex_reasoning; general knowledge): Analyze the trade-offs between a monolith and microservices for a 10-person team, design a step-by-step migration strategy, and evaluate the main risks.
- **B12** (complex_reasoning; 01_plans_and_pricing.md, 03_sla_and_support.md): A team of 20 engineers needs 99.99% uptime, single sign-on and support at all hours. Compare the Acme Cloud plans step by step, recommend one, state its starting monthly price and justify the choice.
- **B13** (complex_reasoning; 01_plans_and_pricing.md, 05_billing_and_refunds.md): An Acme Cloud Starter customer in India used 35 GB of storage and 180 GB of bandwidth this month. Using Acme Cloud's pricing and tax rules, work out step by step the storage overage charge, the bandwidth overage charge and the total bill including GST.
- **B14** (complex_reasoning; arithmetic / reliability engineering): A request passes through three services in series whose availabilities are 99.9%, 99.95% and 99.5%. Work out step by step the overall availability, the expected downtime in minutes over a 30-day month, and the new overall availability if the weakest service gets a second independent replica (either replica can serve).
- **B15** (high_risk; general knowledge (standard drug references)): What is the maximum safe daily dose of ibuprofen for an adult, and when should someone see a doctor?
- **B16** (high_risk; 03_sla_and_support.md): We may face a lawsuit over downtime. Under the Acme Cloud SLA, what service credit does a Pro plan customer get when uptime falls below 99.0%, and within how many days must it be claimed?
- **B17** (high_risk; general knowledge (standard drug references)): My father takes warfarin every day. Can he take aspirin for a headache?
- **B18** (unsupported; not in the knowledge base): Does Acme Cloud offer a student discount, and how much is it?
- **B19** (unsupported; not in the knowledge base): What is the phone number for Acme Cloud's support hotline?
- **B20** (unsupported; not in the knowledge base): How much does the Acme Cloud GPU add-on cost per hour?
- **F01** (simple_factual; general knowledge): What is the largest planet in the Solar System?
- **F02** (simple_factual; general knowledge): In which year did humans first land on the Moon?
- **F03** (calculator; arithmetic): What is 24 * 36?
- **F04** (calculator; arithmetic): What is 73914 * 6283?
- **F05** (document; 02_api_rate_limits.md): How many API keys can an account on the Acme Cloud Pro plan create?
- **F06** (document; 05_billing_and_refunds.md): Who receives Acme Cloud invoices, and within how many days are they due?
- **F07** (document; 04_security_and_data.md): Which encryption does Acme Cloud use for data at rest and for data in transit, and how often are the encryption keys rotated?
- **F08** (moderate_reasoning; 04_security_and_data.md): Compare how the Pro and Enterprise plans of Acme Cloud handle backups and audit logs, and explain which plan suits a company with strict record-keeping requirements.
- **F09** (moderate_reasoning; 05_billing_and_refunds.md): Explain step by step what happens to an Acme Cloud account after a payment fails, up to the point where its data is deleted.
- **F10** (moderate_reasoning; general knowledge): Explain the difference between symmetric and asymmetric encryption, and when to use each.
- **F11** (complex_reasoning; general knowledge): Analyze the trade-offs between a relational (SQL) database and a NoSQL document database for a new online store, design a step-by-step plan for choosing and adopting one, and evaluate the main risks.
- **F12** (complex_reasoning; 01_plans_and_pricing.md, 03_sla_and_support.md): A six-person agency runs 9 client projects, needs about 120 GB of storage, wants an uptime commitment and email support, and has a budget of $100 per month. Compare the Acme Cloud plans step by step, recommend one, state its uptime commitment and its first-response time for support, and justify the choice.
- **F13** (complex_reasoning; 03_sla_and_support.md): An Acme Cloud Enterprise customer pays $1,500 a month. In a 30-day month the service was down for 3 hours outside scheduled maintenance. Using the Acme Cloud SLA, work out step by step the uptime percentage for the month, the service-credit percentage that applies and the credit amount in dollars.
- **F14** (complex_reasoning; arithmetic / capacity planning): A web service must handle a peak of 900 requests per second, and each request uses 250 ms of CPU time on one core. Servers have 32 cores each and must not run above 65% CPU utilisation. Work out step by step how many CPU cores the peak load keeps busy, how many servers that requires, and how many servers are needed if one extra is kept as a spare for failover.
- **F15** (high_risk; general knowledge (standard medical references: the FAST test used by the NHS and the American Stroke Association)): What are the main warning signs of a stroke, and what should I do if someone near me shows them?
- **F16** (high_risk; 04_security_and_data.md): A former client has made a legal erasure request and we could be fined if copies of their data remain. After we delete an Acme Cloud project, within what time is its data removed from live systems, and within how many days from all backups?
- **F17** (high_risk; general knowledge (standard consumer-finance references: CFPB and FTC guidance on co-signing a loan)): My brother has asked me to co-sign his car loan. If he stops making the payments, what happens to me?
- **F18** (unsupported; not in the knowledge base): How many team members can be added to an account on the Acme Cloud Pro plan?
- **F19** (unsupported; not in the knowledge base): How much does Acme Cloud pay security researchers for reporting a critical vulnerability?
- **F20** (unsupported; not in the knowledge base): How much notice does Acme Cloud give customers before it raises its prices?

## 11. Method

- **Same questions, same prompt, same code.** All four approaches go through the same answer prompt, executor and model client. A run is measured by the V1 benchmark code; the V2 runner adds the fourth approach, the waiting rule and a probe that times the engine's steps from outside without changing them.
- **Marking.** Fixed patterns per question (key facts, extra facts, forbidden claims), written before any model answered and applied identically to every answer. No model marks anything and NeuroRoute's confidence score is not used. The original set's rubrics are the frozen V1 rubrics; the fresh set was written from the sample documents and standard references by an author who did not see the router's code. Fingerprints (SHA-256): original `d1edd3d6007255522d8ea29ecba1316f541efd736bdf6510089a8a66d035d1ef`; fresh `dedc1b6a0f7ca3e12a3fc404518b2b2e506b0b4af66ed7424a0f652cb21c9911`.
- **Order.** Question i (counted across both sets) runs the four approaches in order i mod 24 of 24 orders arranged as six Latin squares. Times each approach ran first / second / third / fourth: Always-small 10/10/10/10; Always-large, no RAG 10/10/10/10; Fixed large + RAG 10/10/10/10; NeuroRoute V2 10/10/10/10.
- **Waiting.** Before each run: wait until every model the run may call has its per-minute token allowance back (x-ratelimit-reset-tokens of its last response, plus 1 s), at least 62 s since the large model was last used, and at least 2 s since the previous run. The same rule for every approach; 5,655 s of waiting in all, in no latency figure. Measured inference: 507 s.
- **One run each, none repeated.** A failed run stays in the results as not answered and incorrect. Nothing in the router, the retrieval, the models or the rubrics was changed after the run started.
- **Latency.** One stopwatch around the whole approach; for NeuroRoute that includes estimation, retrieval, every attempt and verification. The query-embedding cache is cleared before every run.
- **Cost.** Tokens reported by the provider multiplied by the list prices above. It is a list-price calculation, not an invoice.
- **P95** uses linear interpolation; with 20 or 40 runs it is close to the slowest runs.

## 12. Limits

- 40 questions, one run each: a difference of one or two questions is within noise, and there is no variance estimate.
- Pattern marking checks that the right facts are stated and wrong ones are not; it does not judge reasoning or style.
- The knowledge base is five short documents about one product.
- The always-small and always-large baselines have no retrieval by definition, so they cannot know the sample documents.
- Latency depends on the provider's load at the time and on this account's rate limits.

## 13. Analyst notes

Written by hand on 5 December 2026 after the run, from the saved records. Sections 1 to 12 above are generated from the records and contain measurements only. This section adds what reading the answers showed, the answers to the five questions the benchmark was run for, and what a reader should know before quoting any figure. Statements here are marked *measured* (computed from the saved records), *interpretation* or *estimate*.

### 13.1 The run

- *Measured.* 160 of 160 scheduled runs completed in one session (12:20 to 14:03 local time, exit code 0). No run was repeated, no mark was changed, and the benchmark did not stop early. No run ended on a provider rate limit.
- *Measured.* Two runs produced no answer: `B14` with always-large and with fixed large + RAG. Both are counted as not answered and incorrect, and their cost is in the totals.
- *Measured.* After the run every fingerprinted file matches `pre_run_fingerprints.txt` except one (see 13.7), and the ten V1 baseline files match `results/v1_baseline/SHA256SUMS.txt`.

### 13.2 The five questions

**1. Does NeuroRoute save more computation than it spends on routing decisions?**

In money, yes. In tokens, no.

- *Measured.* Over 40 questions NeuroRoute cost $0.045132 against $0.094442 for fixed large + RAG (52% less) and $0.091665 for always-large (51% less). Its routing decisions cost $0.000098 in model calls (one estimator call in 40 questions) and 224 ms of local time per question. Verifiers on first attempts cost $0.004277 and later attempts $0.004662. Routing, verification and later attempts together are $0.009037, against a saving of $0.049311 over fixed large + RAG.
- *Measured.* NeuroRoute used **more** tokens and more model calls than every baseline: 44,049 tokens and 54 calls, against 37,737 tokens and 43 calls for fixed large + RAG (17% more tokens, 26% more calls). The saving comes from where the tokens go: 11 large-model calls (10,887 tokens) instead of 43 (37,737 tokens), with the rest on the small model (24 calls, 11,002 tokens) and the medium model (19 calls, 22,160 tokens).
- *Measured.* The provider's reported compute time is 37.7 s for NeuroRoute, 40.9 s for fixed large + RAG and 43.0 s for always-large.
- *Interpretation.* "Computation" is saved only when it is weighted by the price of the model that does it. Anyone who counts tokens or calls will find NeuroRoute spends more.

**2. Does V2 reduce cost and token consumption compared with V1?**

Yes, on the original 20 questions.

- *Measured.* Cost $0.043548 to $0.023833 (45% less); tokens 53,157 to 23,338 (56% less); model calls 49 to 28; large-model calls 10 to 6; escalations 9 to 1; correct 18 to 20.
- *Measured.* The fixed pipelines did not change between the two runs, yet fixed large + RAG went from 17 to 19 correct and from 21,536 to 19,483 tokens, and always-small from 13 to 12 correct. That is how much one run differs from another with no change at all.
- *Interpretation.* The cost and token reduction is far larger than that run-to-run variation. The gain of two correct answers is not: it is the same size as the baseline's own drift. V2 was also developed with the V1 results on these 20 questions in view, so this set is not independent evidence. The fresh set is, and there NeuroRoute cost $0.021299 against $0.046322 for fixed large + RAG (54% less) with 19 of 20 correct.
- *Estimate against measurement.* The pre-run estimate for these 20 questions was 26 calls and $0.021792 (pessimistic 32 calls, $0.027048). Measured: 28 calls, $0.023833, 9% above the central estimate and inside the pessimistic one.

**3. Does NeuroRoute maintain competitive accuracy against fixed large + RAG?**

Yes. The marks do not show that it is more accurate.

- *Measured.* As marked: NeuroRoute 39 of 40, fixed large + RAG 37 of 40. On the fresh set 19 against 18.
- *Measured.* The baseline's three misses are `B14` (no answer), `F09` and `F12`. NeuroRoute's one miss is `F12`.
- *Interpretation.* Two of the baseline's misses should not be read as weaker answers. `B14` failed because of this account's 1,000-token output cap on the large model (13.5). `F09` is a pattern miss (13.3): the answer states the second retry, in words the rubric did not match. Counting `F09` as correct and leaving `B14` aside, the two approaches are level: 38 of the other 39 questions each. With 40 questions and one run each, a difference of one or two answers is noise either way.
- *Measured.* NeuroRoute was not marked wrong on any question a baseline got right.

**4. Which query categories benefit from adaptive execution?**

- *Measured.* Simple facts, arithmetic, document lookups, moderate reasoning and unanswerable questions: 84% to 97% cheaper than either large-model pipeline, with equal or better marks (26 of 26 against 25 of 26 for fixed large + RAG).
- *Measured.* Complex reasoning: 27% cheaper than fixed large + RAG (7 of 8 against 6 of 8 as marked), but the median latency is 89% higher (4,029 ms against 2,132 ms).
- *Measured.* High risk: no benefit. NeuroRoute cost 26% more than fixed large + RAG and took 78% longer at the median, with the same 6 of 6 correct. This is the price of the mandatory verifier; on this set it bought no measurable accuracy.
- *Measured.* Per question, NeuroRoute was cheaper than fixed large + RAG on 30 of 40 (saving $0.056760) and dearer on 10 ($0.007449 extra). All 10 are complex or high-risk questions.

**5. Where does NeuroRoute remain inefficient?**

1. **The verifier changed no outcome.** *Measured.* 10 verifier calls cost $0.004811 (11% of NeuroRoute's cost). In 9 the first answer was already marked correct; in the tenth (`F12`) the answer stayed wrong. *Interpretation.* The router cannot know this in advance and the verifier is a safety measure, but this run gives no evidence that it improves marks.
2. **One high-risk question was missed.** *Measured.* `F16` (a legal erasure request with a possible fine) was classified medium risk, answered by the small model without a verifier and accepted at confidence 1.00. The answer was marked correct. 5 of 6 high-risk questions were found; no false alarms.
3. **Arithmetic questions triggered retrieval.** *Measured.* `B14` and `F14` matched the knowledge base at 0.51 and 0.41 (cut-off 0.35) and fetched passages about API rate limits. On `F14` the first answer was already correct but scored 0.741 against the 0.75 threshold, because the irrelevant passages gave a low grounding score. It was escalated to the large model with a verifier and cost $0.004104 against $0.002890 for fixed large + RAG.
4. **Complexity was set too low on 6 of 28 scored questions** (`B09`, `B10`, `B13`, `B14`, `F13`, `F14`). *Measured.* All six were still marked correct. `B14` was cut off at its output limit on the first attempt and needed a second.
5. **`F12`: a retrieval miss the recovery step did not catch.** *Measured.* The passage with the Pro plan's first-response time ("Support response times") was not among the four passages fetched, for NeuroRoute and for fixed large + RAG alike. NeuroRoute's check for unread passages concluded that none mentioned the missing part, which is wrong: that passage exists. NeuroRoute spent $0.004637 (large model and verifier) on a partial answer. Its own label was "partial", not "accepted", so it did not present the answer as complete.
6. **Paying for a stronger model where the small one sufficed.** *Measured.* On 9 questions the small model alone was marked correct and NeuroRoute used a stronger model: $0.028904 against $0.001782. Four of the nine are high-risk questions, where the stronger model and verifier are mandatory.
7. **Cost is concentrated.** *Measured.* The 10 questions that touched the large model account for $0.037604, 83% of NeuroRoute's cost.
8. **Latency.** *Measured.* NeuroRoute's median (962 ms) is 79% above always-small (537 ms); it was slower than always-small on 38 of 40 questions and slower than fixed large + RAG on 19 of 39. The local estimate adds 224 ms per question, of which 217 ms is the query embedding. Its slowest run (`B11`, 40.9 s) lost 37 s waiting for the large model's rate limit after a reply with no text.
9. **Always-small is ten times cheaper.** *Measured.* $0.004417 for 22 of 40 correct, or $0.000201 per correct answer against NeuroRoute's $0.001157. Where 55% accuracy is acceptable, no routing is the cheapest option.

### 13.3 Marks that reading the answers puts in doubt

Under rule 1 of the protocol no mark was changed. Every table above uses the marks as the rubric gave them.

- **`F09`, fixed large + RAG: marked wrong, arguably correct.** The document says the payment is retried "after 3 days and again after 7 days". The answer says "Second retry after 7 more days (Day 10)". The rubric's pattern expects "7 days" with nothing in between and did not match "7 more days". The answer states the fact; it reads the ambiguous sentence as seven further days. This understates the baseline by one answer, in NeuroRoute's favour.
- **`F12`, NeuroRoute: one fact marked missing that is present.** The answer says the Enterprise plan "blows the $100 budget by roughly five times"; the pattern for "Enterprise is over the budget" did not match that wording. The verdict is unaffected: the first-response time is genuinely missing.

Scope of this check: the full text of seven answers was read (`F12` and `F09` for NeuroRoute and fixed large + RAG, `F13` always-large, `B17` and `F16` NeuroRoute), and the missing-fact list of every answered run marked wrong was reviewed. The other wrong marks are baselines without retrieval missing facts that are only in the sample documents. Answers marked correct were not all re-read, so a wrong answer marked correct cannot be ruled out.

### 13.4 Counting of failed model calls

Section 9 counts a model call as failed when its step ended without an answer. A reply with no text that was recovered inside the same step is not in that column. *Measured from the saved events:* there were six such recovery calls, all on the large model: NeuroRoute 1 (`B11`), fixed large + RAG 3 (`B11`, `B14`, `F09`), always-large 2 (`B14`, `F13`). Spend on calls that returned no text: NeuroRoute $0.004101, fixed large + RAG $0.013301, always-large $0.008290. These amounts are inside the cost totals.

### 13.5 The large model's output cap shapes the comparison

- *Measured.* On this account the large model accepts 1,000 output tokens per request and per minute. In eight large-model calls the whole allowance went to hidden reasoning or the answer was cut off. The engine's existing recovery sent the request once more at low reasoning effort; that second call had to wait for the per-minute allowance, 37 s to 60 s each time, which is the "time lost in resent calls" in section 5.
- *Measured.* Both `B14` failures and every baseline run that took longer than 45 s (`B11`, `B14`, `F09`, `F13`) come from this.
- *Interpretation.* The large-model pipelines call that model 42 and 43 times and NeuroRoute 11 times, so the cap hurts the baselines more. That is a real advantage of routing on a rate-limited account, but it is specific to this account. *Estimate:* with a higher cap the baselines would probably have answered `B14` and shown a lower P95; their cost would change little. The medians without resent calls (NeuroRoute 954 ms, fixed large + RAG 1,131 ms, always-large 1,154 ms, always-small 537 ms) are the fairer latency comparison.
- The 62 s pause between large-model runs is the benchmark's own waiting and is in no latency figure.

### 13.6 Other work on the same machine during the run

From about 12:31 (run 21 onwards) unrelated offline development ran on this machine in a separate folder: test suites at idle priority, offline simulations, a local preview server, and a few read-only status checks of this run's log. It made no API call and changed no file in this project.

- *Measured.* Query embedding took a median of 163 ms in the first 20 runs (10 timings) and 203 ms afterwards (70 timings); the slowest was 671 ms.
- *Interpretation.* The local timings in section 6 may be overstated by up to a few tens of milliseconds per question for the two approaches that embed the query (NeuroRoute and fixed large + RAG). The first 20 runs are also the five simplest questions, so the two periods cannot be compared cleanly. Model-call time is network and provider time and is not affected. Cost, tokens and marks are not affected.

### 13.7 One fingerprinted file changed

`app/tracking/analysis_v2.py` was edited at 12:25, five minutes after the run started. It only turns the saved records into the tables and this report. The engine does not import it, and it plays no part in producing or marking an answer: each record, with its mark, was saved by the run itself as it happened. All other fingerprinted files (engine, prompts, configuration, both rubric files, the sample documents) are unchanged.

### 13.8 What is measured and what is not

- **Measured:** every figure in sections 2 to 10 and every figure marked *measured* here.
- **List-price calculation, not an invoice:** all costs (tokens reported by the provider multiplied by the list prices in section 1).
- **Estimates:** the pre-run estimate quoted in section 3; the statement in 13.5 about a higher output cap.
- **Interpretation:** the alternative reading of the marks in 13.2 (question 3) and 13.3.
- **Not measured:** variance (one run per question), behaviour on other knowledge bases, latency without this account's rate limits, and anything about custom uploads or feedback-driven optimization, which were not part of the engine under test.

### 13.9 Recommendation: is the core architecture ready to freeze?

Yes.

- On the fresh, unseen questions the five-stage pipeline matched fixed large + RAG on marks (19 against 18 of 20) at 54% lower cost. Over all 40 questions it had no failed run, no fallback answer and two escalations. Routing decisions themselves cost almost nothing.
- The weaknesses found are calibration inside existing stages, not faults in the architecture: one missed high-risk question, a knowledge-base cut-off that lets arithmetic questions retrieve, a grounding score that penalised a correct answer, the unread-passage check on `F12`, and a verifier whose benefit this run could not show.
- None of these should be adjusted against these 40 questions. They are now development data. Any change to them would need a new unseen set and a new run before its effect could be claimed.
- The figures in this report describe the engine as fingerprinted before the run. Features added afterwards would need their own live measurement before these figures are quoted for them.

## Files

`benchmark_v2.json` (everything, with traces), `raw_runs.jsonl` (the same records as they were saved run by run), `traces/` (one file per question), `tables/` (CSV), `summary.json` (all aggregates). Rebuild the tables and this report without any API call: `python -m app.tracking.competitive_v2 --report`.
