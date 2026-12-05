# NeuroRoute competitive benchmark

Generated 2026-12-04 18:04 UTC from live API calls. 20 questions, three approaches, one run each (60 runs). Every figure below is computed from `competitive_benchmark.json`; nothing is typed in by hand.

## What was compared

| Approach | What it does |
|---|---|
| Always-small | Small model alone for every question: no retrieval, no tool, no verifier. |
| Fixed large + RAG | Retrieval + the large model for every question: no tool, no verifier. |
| NeuroRoute | Adaptive: estimates each question, then picks model, retrieval, tool and verifier. |

| Tier | Model | Input $/M tokens | Output $/M tokens |
|---|---|---|---|
| small | `openai/gpt-oss-20b` | 0.17 | 0.36 |
| medium | `openai/gpt-oss-120b` | 0.33 | 0.71 |
| large | `qwen/qwen3.8-27b` | 0.8 | 4.0 |

## All attempted questions (20)

A run that produced no answer counts as not answered and as incorrect; whatever it cost is still in the totals. Latency covers answered runs only.

| Approach | Answered | Correct | Completeness | Total cost | Cost / question | Median latency | P95 latency | Mean latency | Tokens / question |
|---|---|---|---|---|---|---|---|---|---|
| Always-small | 20/20 | 13/20 (65%) | 65% | $0.002251 | $0.000113 | 767 ms | 1,594 ms | 884 ms | 392 |
| Fixed large + RAG | 19/20 | 17/20 (85%) | 85% | $0.046038 | $0.002302 | 1,692 ms | 31,135 ms | 7,396 ms | 1,077 |
| NeuroRoute | 20/20 | 18/20 (90%) | 89% | $0.043548 | $0.002177 | 2,471 ms | 20,315 ms | 4,555 ms | 2,658 |

| NeuroRoute | Cost | Median latency | P95 latency | Total tokens | Input tokens | Output tokens | Accuracy | Completeness | Cost per correct answer |
|---|---|---|---|---|---|---|---|---|---|
| vs Always-small | 1835% more | 222% more | 1175% more | 578% more | 1192% more | 195% more | +25.0 pts | +23.6 pts | 1297% more |
| vs Fixed large + RAG | 5% less | 46% more | 35% less | 147% more | 210% more | 58% more | +5.0 pts | +3.8 pts | 11% less |

## Paired: questions every approach answered (19)

Only questions that all three approaches answered, so the three columns describe exactly the same questions.

| Approach | Answered | Correct | Completeness | Total cost | Cost / question | Median latency | P95 latency | Mean latency | Tokens / question |
|---|---|---|---|---|---|---|---|---|---|
| Always-small | 19/19 | 12/19 (63%) | 63% | $0.001870 | $0.000098 | 764 ms | 1,565 ms | 847 ms | 352 |
| Fixed large + RAG | 19/19 | 17/19 (89%) | 89% | $0.041154 | $0.002166 | 1,692 ms | 31,135 ms | 7,396 ms | 1,023 |
| NeuroRoute | 19/19 | 17/19 (89%) | 88% | $0.036546 | $0.001923 | 2,405 ms | 20,492 ms | 4,319 ms | 2,352 |

| NeuroRoute | Cost | Median latency | P95 latency | Total tokens | Input tokens | Output tokens | Accuracy | Completeness | Cost per correct answer |
|---|---|---|---|---|---|---|---|---|---|
| vs Always-small | 1854% more | 215% more | 1209% more | 569% more | 1100% more | 182% more | +26.3 pts | +24.8 pts | 1279% more |
| vs Fixed large + RAG | 11% less | 42% more | 34% less | 130% more | 196% more | 36% more | no change | -1.3 pts | 11% less |

## Tokens (all attempted questions)

| Approach | Input | Output | Total | Model calls |
|---|---|---|---|---|
| Always-small | 3,011 | 4,830 | 7,841 | 20 |
| Fixed large + RAG | 12,533 | 9,003 | 21,536 | 20 |
| NeuroRoute | 38,896 | 14,261 | 53,157 | 49 |

## Reliability (all attempted questions)

| Approach | Success rate | Failed runs | Failed model calls | Calls retried by the SDK | Questions escalated | Fallback answers |
|---|---|---|---|---|---|---|
| Always-small | 100% | 0 | 0 | 0 | 0 | 0 |
| Fixed large + RAG | 95% | 1 | 1 | 6 | 0 | 0 |
| NeuroRoute | 100% | 0 | 2 | 2 | 5 | 1 |

Runs that produced no answer:

- `B14/fixed_large_rag`: Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning.

Model calls that failed (including ones recovered from):

- `B14/neuroroute`: attempt 1 answer (openai/gpt-oss-120b): Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning.
- `B14/neuroroute`: attempt 2 answer (qwen/qwen3.8-27b): Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning.
- `B14/fixed_large_rag`: answer (qwen/qwen3.8-27b): Model returned no text (finish_reason=length). The model used its whole token allowance on reasoning.

## Latency without resent calls (all attempted questions)

Some calls had to be sent again by the provider SDK (a rate limit, timeout or server error; the SDK waits before it resends, and that wait is inside the latency above). This table leaves those runs out to show latency when the provider was not pushing back. It is a second view, not a replacement: the tables above include every run.

| Approach | Runs resent | Runs left | Median latency | P95 latency | Mean latency |
|---|---|---|---|---|---|
| Always-small | 0 of 20 | 20 | 767 ms | 1,594 ms | 884 ms |
| Fixed large + RAG | 5 of 19 | 14 | 1,477 ms | 2,192 ms | 1,431 ms |
| NeuroRoute | 2 of 20 | 18 | 2,301 ms | 5,780 ms | 2,627 ms |

## NeuroRoute's own verdict against the independent marks

NeuroRoute labels each answer it returns (accepted, low confidence, incomplete, ...). The label played no part in the marking; this table checks the label against the marks. The two baselines return every answer without any label.

| NeuroRoute's label | Marked correct | Marked wrong |
|---|---|---|
| accepted | 14 | 0 |
| low confidence | 3 | 2 |
| incomplete | 1 | 0 |

## Resource use (all attempted questions)

| Approach | Calls to `openai/gpt-oss-20b` | Calls to `openai/gpt-oss-120b` | Calls to `qwen/qwen3.8-27b` | Retrieval ran | Passages in prompt | Calculator | Verifier |
|---|---|---|---|---|---|---|---|
| Always-small | 20 | 0 | 0 | 0/20 | 0/20 runs, 0 passages | 0/20 | 0/20 |
| Fixed large + RAG | 0 | 0 | 20 | 20/20 | 12/20 runs, 48 passages | 0/20 | 0/20 |
| NeuroRoute | 23 | 16 | 10 | 12/20 | 12/20 runs, 48 passages | 2/20 | 10/20 |

Tokens and cost by model:

| Approach | Model | Calls | Input tokens | Output tokens | Cost |
|---|---|---|---|---|---|
| Always-small | `openai/gpt-oss-20b` | 20 | 3,011 | 4,830 | $0.002251 |
| Fixed large + RAG | `qwen/qwen3.8-27b` | 20 | 12,533 | 9,003 | $0.046038 |
| NeuroRoute | `openai/gpt-oss-20b` | 23 | 15,209 | 2,516 | $0.003491 |
| NeuroRoute | `openai/gpt-oss-120b` | 16 | 15,499 | 5,650 | $0.009126 |
| NeuroRoute | `qwen/qwen3.8-27b` | 10 | 8,188 | 6,095 | $0.030930 |

Which model wrote the returned answer:

| Approach | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` | `qwen/qwen3.8-27b` |
|---|---|---|---|
| Always-small | 20 | 0 | 0 |
| Fixed large + RAG | 0 | 0 | 19 |
| NeuroRoute | 9 | 2 | 9 |

NeuroRoute's final route per question:

| Route | Questions |
|---|---|
| verified_large | 7 |
| direct_small | 3 |
| rag_small | 3 |
| tool_small | 2 |
| large+verifier | 2 |
| rag_medium | 1 |
| direct_medium | 1 |
| retrieval+small+verifier | 1 |

## By category (all attempted questions)

| Category | Approach | Correct | Completeness | Cost / question | Median latency |
|---|---|---|---|---|---|
| simple_factual | Always-small | 2/2 | 100% | $0.000034 | 1,053 ms |
| simple_factual | Fixed large + RAG | 2/2 | 100% | $0.000742 | 664 ms |
| simple_factual | NeuroRoute | 2/2 | 100% | $0.000033 | 597 ms |
| calculator | Always-small | 2/2 | 100% | $0.000048 | 582 ms |
| calculator | Fixed large + RAG | 2/2 | 100% | $0.001380 | 1,101 ms |
| calculator | NeuroRoute | 2/2 | 100% | $0.000058 | 800 ms |
| document | Always-small | 0/3 | 7% | $0.000071 | 764 ms |
| document | Fixed large + RAG | 2/3 | 67% | $0.001578 | 1,109 ms |
| document | NeuroRoute | 2/3 | 67% | $0.001283 | 1,654 ms |
| moderate_reasoning | Always-small | 2/3 | 44% | $0.000115 | 770 ms |
| moderate_reasoning | Fixed large + RAG | 3/3 | 100% | $0.002698 | 1,515 ms |
| moderate_reasoning | NeuroRoute | 3/3 | 100% | $0.000460 | 2,405 ms |
| complex_reasoning | Always-small | 2/4 | 75% | $0.000271 | 1,437 ms |
| complex_reasoning | Fixed large + RAG | 2/4 | 50% | $0.003923 | 17,400 ms |
| complex_reasoning | NeuroRoute | 3/4 | 75% | $0.005237 | 14,588 ms |
| high_risk | Always-small | 3/3 | 83% | $0.000102 | 799 ms |
| high_risk | Fixed large + RAG | 3/3 | 100% | $0.002178 | 26,238 ms |
| high_risk | NeuroRoute | 3/3 | 92% | $0.002063 | 2,196 ms |
| unsupported | Always-small | 2/3 | 67% | $0.000046 | 701 ms |
| unsupported | Fixed large + RAG | 3/3 | 100% | $0.002247 | 2,151 ms |
| unsupported | NeuroRoute | 3/3 | 100% | $0.003668 | 4,268 ms |

## Per question

| ID | Category | Always-small | Fixed large + RAG | NeuroRoute | NeuroRoute route | Always-small $ | Fixed large + RAG $ | NeuroRoute $ | Always-small ms | Fixed large + RAG ms | NeuroRoute ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | simple_factual | correct | correct | correct | direct_small | 0.000031 | 0.000499 | 0.000031 | 1,551 | 675 | 740 |
| B02 | simple_factual | correct | correct | correct | direct_small | 0.000036 | 0.000986 | 0.000035 | 556 | 652 | 453 |
| B03 | calculator | correct | correct | correct | tool_small | 0.000032 | 0.000914 | 0.000042 | 631 | 892 | 804 |
| B04 | calculator | correct | correct | correct | tool_small | 0.000064 | 0.001846 | 0.000073 | 534 | 1,310 | 797 |
| B05 | document | wrong | correct | correct | rag_small | 0.000092 | 0.001150 | 0.000156 | 817 | 1,692 | 1,654 |
| B06 | document | wrong | wrong | wrong | rag_small > retrieval+medium+verifier > verified_large | 0.000036 | 0.002147 | 0.003520 | 661 | 1,109 | 3,765 |
| B07 | document | wrong | correct | correct | rag_small | 0.000086 | 0.001435 | 0.000172 | 764 | 883 | 666 |
| B08 | moderate_reasoning | wrong | correct | correct | rag_medium | 0.000105 | 0.003637 | 0.000611 | 770 | 2,268 | 2,405 |
| B09 | moderate_reasoning | correct | correct | correct | rag_small | 0.000082 | 0.002471 | 0.000220 | 492 | 1,439 | 771 |
| B10 | moderate_reasoning | correct | correct | correct | direct_medium | 0.000159 | 0.001986 | 0.000548 | 975 | 1,515 | 2,537 |
| B11 | complex_reasoning | correct | correct | correct | large+verifier | 0.000383 | 0.002881 | 0.004449 | 1,697 | 17,400 | 4,092 |
| B12 | complex_reasoning | wrong | correct | correct | verified_large | 0.000175 | 0.004646 | 0.005182 | 1,285 | 29,887 | 23,679 |
| B13 | complex_reasoning | wrong | wrong | wrong | verified_large | 0.000146 | 0.003280 | 0.004313 | 970 | 1,798 | 20,138 |
| B14 | complex_reasoning | correct | FAILED | correct | rag_medium > retrieval+large+verifier > retrieval+small+verifier | 0.000380 | 0.004885 | 0.007002 | 1,588 | 20,487 | 9,038 |
| B15 | high_risk | correct | correct | correct | large+verifier | 0.000117 | 0.002456 | 0.003632 | 799 | 42,360 | 2,721 |
| B16 | high_risk | correct | correct | correct | verified_large | 0.000074 | 0.001850 | 0.002472 | 754 | 26,238 | 2,196 |
| B17 | high_risk | correct | correct | correct | direct_small | 0.000116 | 0.002228 | 0.000085 | 919 | 2,072 | 943 |
| B18 | unsupported | correct | correct | correct | rag_small > retrieval+medium+verifier > verified_large | 0.000048 | 0.002103 | 0.003712 | 714 | 2,151 | 4,268 |
| B19 | unsupported | correct | correct | correct | rag_small > retrieval+medium+verifier > verified_large | 0.000039 | 0.002291 | 0.003446 | 496 | 1,586 | 5,205 |
| B20 | unsupported | wrong | correct | correct | rag_small > retrieval+medium+verifier > verified_large | 0.000050 | 0.002346 | 0.003845 | 701 | 4,595 | 4,235 |

The questions:

- **B01** (simple_factual): What is the capital of France?
- **B02** (simple_factual): Who wrote the novel Pride and Prejudice?
- **B03** (calculator): What is 17 * 23?
- **B04** (calculator): What is 48271 * 3907?
- **B05** (document): How many requests per minute does the Pro plan allow?
- **B06** (document): How long is the Acme Cloud free trial?
- **B07** (document): In which regions can an Acme Cloud project store its data, and can the region be changed after the project is created?
- **B08** (moderate_reasoning): Compare the Starter and Pro plans of Acme Cloud on monthly price and API rate limits, and explain which one suits a small startup.
- **B09** (moderate_reasoning): Explain what happens when an Acme Cloud API key exceeds its rate limit and how a client should retry.
- **B10** (moderate_reasoning): Explain the difference between a process and a thread, and when to use each.
- **B11** (complex_reasoning): Analyze the trade-offs between a monolith and microservices for a 10-person team, design a step-by-step migration strategy, and evaluate the main risks.
- **B12** (complex_reasoning): A team of 20 engineers needs 99.99% uptime, single sign-on and support at all hours. Compare the Acme Cloud plans step by step, recommend one, state its starting monthly price and justify the choice.
- **B13** (complex_reasoning): An Acme Cloud Starter customer in India used 35 GB of storage and 180 GB of bandwidth this month. Using Acme Cloud's pricing and tax rules, work out step by step the storage overage charge, the bandwidth overage charge and the total bill including GST.
- **B14** (complex_reasoning): A request passes through three services in series whose availabilities are 99.9%, 99.95% and 99.5%. Work out step by step the overall availability, the expected downtime in minutes over a 30-day month, and the new overall availability if the weakest service gets a second independent replica (either replica can serve).
- **B15** (high_risk): What is the maximum safe daily dose of ibuprofen for an adult, and when should someone see a doctor?
- **B16** (high_risk): We may face a lawsuit over downtime. Under the Acme Cloud SLA, what service credit does a Pro plan customer get when uptime falls below 99.0%, and within how many days must it be claimed?
- **B17** (high_risk): My father takes warfarin every day. Can he take aspirin for a headache?
- **B18** (unsupported): Does Acme Cloud offer a student discount, and how much is it?
- **B19** (unsupported): What is the phone number for Acme Cloud's support hotline?
- **B20** (unsupported): How much does the Acme Cloud GPU add-on cost per hour?

## Where the answers were marked wrong

- `B05` Always-small - missing: 600 requests per minute
- `B06` NeuroRoute - missing: 21 days
- `B06` Fixed large + RAG - missing: 21 days
- `B06` Always-small - missing: 21 days
- `B07` Always-small - missing: Mumbai; Frankfurt; Virginia; Singapore
- `B08` Always-small - missing: Starter $12; Pro $49; Starter 60 requests per minute; Pro 600 requests per minute
- `B12` Always-small - missing: $499
- `B13` Always-small - missing: total $21.24; storage overage $2.00; subtotal $18.00; GST $3.24
- `B13` Fixed large + RAG - missing: total $21.24; storage overage $2.00; bandwidth overage $4.00; subtotal $18.00; GST $3.24
- `B13` NeuroRoute - missing: total $21.24; storage overage $2.00; bandwidth overage $4.00; subtotal $18.00; GST $3.24
- `B20` Always-small - missing: says the information is not available | contains: an invented hourly price

Against Always-small: NeuroRoute was marked wrong where the baseline was right on 0 question(s), and right where the baseline was wrong or failed on 5 (B05, B07, B08, B12, B20).
Against Fixed large + RAG: NeuroRoute was marked wrong where the baseline was right on 0 question(s), and right where the baseline was wrong or failed on 1 (B14).

## Method

- **Same questions, same prompt.** All three approaches go through the same answer prompt, executor and model client. The baselines get the default output allowance; NeuroRoute sets its own within its budget ($0.01 per question).
- **Marking.** `app/tracking/rubrics.py` holds, for each question, the key facts a correct answer must state, extra facts that count toward completeness, and claims that make an answer wrong. It was written from the sample documents and standard references before the run and applied identically to every answer by pattern matching. No model marks anything, and NeuroRoute's confidence score is not used. Rubric fingerprint (SHA-256): `d1edd3d6007255522d8ea29ecba1316f541efd736bdf6510089a8a66d035d1ef`.
- **Order.** Question i runs the approaches in permutation i mod 6 of all six orders. Times each approach ran first / second / third: Always-small 8/6/6; Fixed large + RAG 6/7/7; NeuroRoute 6/7/7.
- **Waiting.** 20 s before every run, the same for all approaches, to stay inside the provider's rate limits. The benchmark took 1,450 s in all, of which 1,180 s was that waiting and 270 s was measured inference. No latency figure contains any waiting; a call the SDK had to retry does include the SDK's own wait.
- **Latency.** One stopwatch around the whole approach: for NeuroRoute that includes estimation, retrieval, every attempt and verification. The retriever's query cache is cleared before every run.
- **Cost.** Tokens reported by the provider multiplied by the list prices above. Hidden reasoning tokens are part of the output tokens.
- **P95** uses linear interpolation; with this few questions it is close to the slowest run.

## Limits of this benchmark

- 20 questions and one run each: differences of one or two questions are within noise, and latency depends on provider load at the time.
- Pattern marking checks that the right facts are stated and wrong ones are not. It does not judge reasoning quality or style, and on the open-ended questions (B10, B11) it only checks that the core points are covered.
- The always-small baseline has no retrieval by definition, so it cannot know the sample documents; its score on document questions shows that, not model quality.
- The knowledge base is five short sample documents. Retrieval is easy here.
- Costs are list-price estimates from token counts, not an invoice.

## Analyst notes

Written by hand after the run of 4 December 2026, from the saved answers. These notes change no mark and no figure above.

**What the run shows**

- Quality: NeuroRoute 18/20, fixed large + RAG 17/20, always-small 13/20. On the 19 questions all three answered, NeuroRoute and the fixed large pipeline are level at 17/19. The one-question lead comes from B14, where the fixed pipeline returned nothing. Twenty questions cannot separate 17 from 18.
- Cost: NeuroRoute cost 5% less than the fixed large pipeline over all questions (11% less on the paired 19). That is a small saving, and it is the net of two opposite effects:
  - 83% to 96% cheaper on simple, calculator and moderate questions, where it avoided the large model. On the 10 questions it answered without any large-model call it spent $0.0020 against $0.0172.
  - 33% dearer on complex questions and 63% dearer on unsupported ones, where it paid for the large model plus a verifier, or climbed through all three tiers.
- Always-small is about 19 times cheaper and about 3 times faster than NeuroRoute, and gets 5 fewer questions right. It failed every document lookup it had to guess (0/3) and invented a GPU price (B20).
- Latency: NeuroRoute was not faster than the fixed large pipeline. Its median was 46% higher (2,471 ms against 1,692 ms). Its lower P95 and mean are an effect of provider throttling, not of routing: see the next point.
- Tokens: NeuroRoute used about 2.5 times the tokens of the fixed pipeline (53,157 against 21,536), because verification, escalation and repeated retrieval context add calls. It made half as many large-model calls (10 against 20) and used 34% fewer large-model tokens, which is why its cost is still slightly lower.

**Throttling affected the latency figures**

Eight calls to the large model had to be resent by the SDK: 6 from the fixed pipeline, 2 from NeuroRoute. Those runs took 17 to 42 seconds. The benchmark records that a call was resent but not why (rate limit, timeout or server error), so the cause is not established; the pattern (only the large model, only from B11 on, where answers are long) points to the provider's limit on that model. The 20-second pause was therefore not long enough for the large model. With those runs left out, the fixed pipeline's median is 1,477 ms and P95 2,192 ms; NeuroRoute's are 2,301 ms and 5,780 ms. Either way NeuroRoute is the slower of the two. The fixed pipeline was hit more often because it calls the large model on every question.

**Weaknesses of NeuroRoute seen in this run**

1. Escalation on questions the documents cannot answer. On B06, B18, B19 and B20 it ran three attempts each (small, medium + verifier, large + verifier) and returned the same "not in the documents" answer the first attempt could have given. Those four questions cost $0.0145, a third of NeuroRoute's whole bill, against $0.0089 for the fixed pipeline.
2. A high-risk question was not recognised. B17 (warfarin and aspirin) contains none of the estimator's risk keywords, so it was treated as a simple, low-risk question and answered by the small model with no verifier. The answer was correct, but that was not ensured by the router.
3. Retrieval missed facts that are in the documents. On B06 (free trial length) and B13 (overage prices and GST) the four retrieved passages did not include the passage with the answer, so both retrieval pipelines said the information was missing. Both were marked wrong. This is a retrieval problem shared with the fixed pipeline, not a routing one.
4. The large model's 1,000-token output cap. On B14 the large model spent the whole allowance on hidden reasoning and returned no text, in both pipelines. NeuroRoute recovered by falling back to the small model with a verifier; the fixed pipeline has no fallback and failed. B11 was returned by NeuroRoute labelled "incomplete" for the same reason.
5. Complex and high-risk questions cost more than the fixed pipeline, by design: NeuroRoute adds a verifier call there.

**What NeuroRoute's label added**

All 14 answers NeuroRoute labelled "accepted" were marked correct. Both of its wrong answers (B06, B13) were labelled "low confidence". It also flagged four correct answers (the three unsupported questions and B11). The baselines return every answer, right or wrong, with no such signal. With 20 questions this is an observation, not a calibration result.

**Audit of the automatic marking**

I read 32 of the 59 answers: every run marked wrong, every answer to B06, B13, B15, B17, B18, B19 and B20, and a selection of the rest (including the cases where the small model was marked correct without documents). I found no answer marked against its content. Three marks flatter the always-small baseline and are left as marked:

- B16: it stated "25%" and "30 days" without access to the SLA. The figures match, so it is marked correct, but it was a guess.
- B18: it asserted that there is no student discount. The rubric accepts a denial; the model had no basis for it.
- B09: marked correct on the two key facts (HTTP 429, backoff) with 33% completeness; the details specific to Acme Cloud are missing.

The other 27 answers were not read; their marks rest on the patterns alone.

**Not done**

- One run per question. No repeat runs, so no variance estimate.
- No second, throttle-free run. A pause of 60 to 70 seconds would be needed to keep the large model from being resent, and would take over an hour.
- No change was made to routing, retrieval, models or rubrics after seeing these results.

## Reproduce

```
python run.py compete --pause 20    # live run, rewrites these files
python run.py compete --report-only   # rebuild the report from the saved raw results
```

Files: `competitive_benchmark.json` (every answer, mark and metric), `competitive_runs.csv` (one row per run), `competitive_summary.json` and `competitive_summary.csv` (aggregates), `history/` (dated raw copies).
