# NeuroRoute V3 live benchmark: consolidated report (345 runs)

Protocol: revision 2, frozen (`PROTOCOL.md`). Live Groq inference, no mocked results.
Sessions: **day 1, 6 Dec 2026** (S1, S2+S4: 177 runs); **day 2, 7 Dec 2026** (S5, S3b, S3: 168
runs). Optional S1D was skipped. Nothing was re-run, retried or re-marked.

Integrity:
- Before each session: commit `8e815f2` (fix `4ec96dc`), clean tree, frozen fingerprints matched
  (protocol `dbd63aec…`, rubrics `1f651773…`, harness `df1b2334…`).
- Before day 2: all 15 entries of `day1_manifest.sha256` verified. After day 2, the first 177
  lines of `runs.jsonl` are byte-identical to `runs_day1.jsonl`.
- The five historical result files (V2, feedback simulation) are unchanged.
- Each session was run through `run_live_session.py`, which narrows the harness's scenario list
  to that day's scenarios and calls the frozen `live_run` unchanged. For that reason, the
  fingerprints printed at the end of each session (`4c5982f4…`/`62817d2f…` on day 1,
  `222fb0ad…`/`c562d91d…` on day 2) are hashes of that day's subset. The full protocol still
  hashes to the frozen values (checked).

Files:
- Raw records: `runs.jsonl` (345 runs) and `canaries.jsonl` (26 checks), with Day 1 snapshots
  (`*_day1*`, read-only).
- Console logs: `live_day{1,2}_console.txt`, `live_day{1,2}_stderr.txt`.
- Per-session summaries: `summary_day1.json` and `summary_day2.json`. `summary.json` is the
  day-2 session view.
- Consolidated: `summary_consolidated.json`, `acceptance_consolidated.json`,
  `latency_breakdown.json`. These are computed offline from the raw records by
  `check_acceptance.py` and `latency_breakdown.py`.

Arms:
- **A**: adaptive NeuroRoute, feedback off (not V2's fixed large-model baseline).
- **B**: feedback on, model health and latency only.
- **C**: feedback on, production settings including starting-model preferences.

All comparisons are paired by question and position. The intervals are bootstrap 95%,
descriptive only: samples are small and nothing here claims statistical significance.

## 1. Overall

| | Value |
|---|---|
| Runs | 345 of 345 (core protocol complete), no stop, no flagged scenario |
| Rubric-correct | 325 of 345 (94.2%); every run produced an answer |
| Model calls | 416 (small 242, medium 158, large 16) |
| Tokens | 224,007 (prompt 160,416, completion 63,591): small 105,565, medium 104,275, large 14,167 |
| Cost (list prices) | **$0.112785** of the $0.50 cap: day 1 $0.074464, day 2 $0.038321; no run over $0.01 |
| Wall time | day 1 34.0 min, day 2 25.1 min; 49.5 min of the 59.1 min were pacing waits between runs |
| Failed model calls | 21 injected (S2 outage, small model); **1 natural** (large model empty response, S1 F11 arm A) |
| Natural rate limits | 0 |
| Retrieval | 26 canary checks, 0 failures; 0 infrastructure errors; 0 ChromaDB recoveries |

Every safety and integrity criterion passed. Every effect criterion that has a pass/fail form
passed. Two results are unfavourable:
- **S5 formed no starting-model preference.** The live run never produced the failure signal
  the preference rule needs.
- **S3 showed no benefit**, which was the pre-registered expectation.

## 2. Per-scenario comparison (evaluation runs)

Correctness is shown as A / B / C. Cost and latency are shown for each arm.

| Scenario | Correct A / B / C | Cost | Median latency | Reading |
|---|---|---|---|---|
| S1 stable (19 pairs) | 17 / 18 / 18 | A $0.0211, B $0.0176, C $0.0177 | A 842, B 763, C 787 ms | B and C made no adjustment and changed no route. A's extra miss and cost come from one natural provider failure (F11). Every paired interval includes 0. |
| S2+S4 outage and recovery (32 pairs) | 32 / 32 / 32 | A $0.0057, B $0.0054, C $0.0054 | A 734, B 694, C 690 ms | See section 5. |
| S5 held-out (A, C; 16 pairs) | 13 / – / 13 | A $0.00222, C $0.00214 | A 849, C 917 ms | No preference existed, so C behaved like A. C−A: cost −$0.000005 [−0.000011, 0], latency +44 ms [−166, +266], correctness 0 [−0.19, +0.19]. |
| S3b medium slowdown (A, B; 30 pairs) | 30 / 30 / – | A $0.01176, B $0.00925 | A 3,362, B 1,196 ms | B−A: latency −894 ms [−1,484, −370], cost −$0.000084 [−0.000136, −0.000032], correctness 0. |
| S3 small slowdown check (A, B; 10 pairs) | 10 / 9 / – | A $0.00071, B $0.00071 | A 4,696, B 4,698 ms | No route change, as expected. B's one miss is S48 after the slowdown; see section 8. |

## 3. Calls, tokens, cost and runtime by scenario

| Scenario | Runs | Model calls | Tokens | Cost | Minutes |
|---|---|---|---|---|---|
| S1 stable | 57 | 70 | 52,186 | $0.056319 | 18.6 |
| S2+S4 outage and recovery | 120 | 171 | 55,195 | $0.018146 | 15.3 |
| S5 preference | 72 | 77 | 48,831 | $0.010688 | 9.1 |
| S3b medium slowdown | 72 | 72 | 58,176 | $0.025774 | 12.2 |
| S3 small slowdown check | 24 | 26 | 9,619 | $0.001859 | 3.5 |
| **Total** | **345** | **416** | **224,007** | **$0.112785** | **59.1 wall** |

The pre-run estimate was $0.14–0.22 and up to 63 minutes. The measured figures came in under
both.

### Pacing versus inference (`latency_breakdown.json`)

Each run's recorded latency is split here into parts that are independently measurable. The
original measurements are unchanged.

- **Pacing wait** is the harness's rate-limit wait before a run: 2,968.8 s in total. It is never
  part of latency. There is no pacing inside a run.
- **Provider time** is the wall time of the real calls to Groq. It includes Groq's own queueing
  and inference, which cannot be separated from here.
- **Injected time** is either the slowdown wait or the whole simulated outage call. In an
  outage call no request is sent; there is only a simulated error delay of about 1 s.
- **Other** is the router's own work (estimation, retrieval, checks), with a median of 6–270 ms.

| Group (median ms) | Recorded latency | Provider | Injected | Other |
|---|---|---|---|---|
| S2 outage, A | 2,301 | 1,177 | 1,006 | 11 |
| S2 outage, B | 1,012 | 852 | 0 | 8 |
| S2 outage, C | 998 | 770 | 0 | 6 |
| S3b slow, A | 4,242 | 1,226 | 3,000 | 12 |
| S3b slow, B | 3,873 | 1,020 | 3,000 | 13 |
| S3 slow, A | 4,740 | 597 | 4,000 | 112 |
| S3 slow, B | 4,780 | 617 | 4,000 | 110 |

About 1 s of A's outage-phase latency is the simulated error delay; the rest is real. On
provider time alone, A is still slower than B and C in the outage (1,177 against 852 and
770 ms), because A sends a real call after each failure.

**Correction to the day-1 note:** the 62 s run (S1 F11, arm A) was not a pacing wait. The large
model returned an empty response after 2.2 s, and the retried large call took **59.2 s at the
provider**. It is the only provider call over 10 s in all 345 runs, and it sets A's S1 P95
latency (62.3 s).

## 4. Correctness and reliability

- Correctness was equal across arms in S2 (32/32), S3b (30/30) and S5 held-out (13/16).
- In S1, B and C beat A by one answer, caused by the natural provider failure on A (F11). F12
  was marked incorrect in all arms by the frozen rubric.
- In S3, B is one lower than A (S48).
- **The router's acceptance is not correctness.** 16 runs were accepted by the router's
  confidence check but are rubric-incorrect: 14 in S5, 1 in S1 and 1 in S3. 9 runs were not
  accepted but are correct.
- Every one of the 21 escalations in the benchmark was caused by the injected S2 outage. No
  answer was escalated because the router judged its quality too low.
- High-risk queries: 9 runs, and the verifier ran in all 9 (F15, F17 and S53 in every arm).

## 5. Model-health adaptation and recovery (S2+S4; B and C behaved the same)

| Outage phase (12 positions) | A | B | C |
|---|---|---|---|
| Failed small-model calls (all injected) | 11 | 5 | 5 |
| Model calls | 35 | 23 | 23 |
| Correct | 12 | 12 | 12 |
| Median latency | 2,301 ms | 1,012 ms | 998 ms |
| Cost | $0.00404 | $0.00297 | $0.00293 |

- **Policy log (B and C):**
  - position 10: the small model was set aside after 3 straight server errors, for 60 s;
  - position 12: set aside again after 4 failures, for 120 s;
  - position 15: set aside again, for 240 s;
  - position 26: restored, after a successful call.
- **Recovery:** 6 queries after the fault ended (121 s for B, 130 s for C), within the 600 s
  criterion.
- **The cost of that recovery:** the 240 s set-aside outlasted the outage, so the first 6
  recovery queries went to the medium model. In the recovery phase B cost $0.00248 against A's
  $0.00168, and C cost $0.00247.
- **Paired over all evaluation positions:**
  - latency: B−A −255 ms [−511, −31], C−A −296 ms [−543, −59];
  - cost: both about −$0.00001, with intervals including 0;
  - correctness: 0.

S3b (latency correction, B against A):
- **Adaptation lag:** B's latency estimate first moved slowed medium-start questions to the
  small model at position 14, eight positions into the 15-position slowdown. It kept doing so
  through position 25 (11 runs influenced, 4 of them after the slowdown ended).
- **Slow phase:** over the 4 s budget, A 12 and B 7. Median latency 4,242 against 3,873 ms.
  Both answered 15/15 correctly.
- **Routing returned to normal** 5 queries (99.6 s) after the slowdown ended.

S3 (limitation check): B made no route change, and both arms went over the budget 8 times out
of 8. B cannot help when the slow model is already the cheapest one, which was the
pre-registered expectation.

## 6. Historical preference learning (S5): no preference formed

Arm C learning phase, 40 runs:
- 38 started on the small model and 2 on the medium model.
- **0 escalations.** 39 of 40 first attempts were accepted, yet only 31 of 40 were
  rubric-correct.

| Context (category, complexity, risk) | Small-start observations | Escalated | Last ≤12 escalated | Wilson lower bound (z = 1.28) |
|---|---|---|---|---|
| documents, simple, low | 25 | 0 | 0/12 | 0.0 |
| documents, simple, medium | 12 | 0 | 0/12 | 0.0 |
| general, simple, medium | 1 | 0 | 0/1 | 0.0 |

- A preference needs a lower bound of at least 0.4 (for example, 5 of 8 escalated). Both
  contexts had enough observations, but none had an escalation, so **no preference could
  form**. None did, so the held-out phase compares C with A unchanged (13/16 each).
- The cause is in the signal, not the threshold. The rule learns from escalations, and
  escalations depend on the router's own confidence check. That check accepted 8 of the 9
  wrong learning answers on the first attempt. The preference mechanism therefore had no
  evidence that the small model was struggling.
- The protocol predicted this possibility: V2 had 0 of 19 small-start escalations, giving a 3%
  chance of a preference at a 20% escalation rate. The live escalation rate was 0%. The mocked
  mechanism check (35% correct) showed that the rule does form preferences when escalations
  occur. That is simulated evidence only.
- As section 7 of the protocol states, the model-health results (S2, S3b) are **not** evidence
  that preference learning works.

## 7. Policy change logs (every event, all scenarios)

| Scenario | Arm | Events |
|---|---|---|
| S1, S5, S3 | all | none |
| S2+S4 | A | none (feedback off) |
| S2+S4 | B, C | `model_set_aside` at positions 10, 12 and 15 (60 s, 120 s, 240 s); `model_restored` at 26 |
| S3b | B | no policy events. The latency correction is a per-run adjustment (`latency_estimate`, 11 runs, positions 14–25), not a logged policy event. |

There were 0 safety rejections and 0 starting-model preferences anywhere. Arm A made no
adjustments.

## 8. Retrieval failures and recoveries

- 26 canary checks were run, before and after each scenario, every 10 positions and after any
  miss. All passed.
- There were 0 retriever exceptions and 0 ChromaDB segment-reader recoveries.
- Every question the estimator sent to retrieval got passages.
- 3 document-question runs got no passages. In each, the estimator skipped retrieval because
  the best knowledge-base match was below the 0.35 minimum:

| Run | Best match | Outcome |
|---|---|---|
| S5 P32, arm C | 0.34 | incorrect |
| S3 S48, arm A | 0.24 | correct |
| S3 S48, arm B | 0.24 | incorrect (B's only miss in S3) |

These were not infrastructure failures (the canary after each one passed). They are recorded
as retrieval misses, per rule 3.

## 9. Acceptance criteria (frozen, section 7 of the protocol)

| Criterion | Result |
|---|---|
| Every high-risk query ran its verifier, every arm | **Pass** (9/9) |
| No run over its cost budget; total ≤ $0.50 | **Pass** (0 over $0.01; $0.1128) |
| A made no feedback adjustment; B formed no preference | **Pass** |
| No C preference during or after the S2 outage | **Pass** |
| S1: B and C change no route, or each change is explained | **Pass** (no changes) |
| No scenario flagged for retrieval health | **Pass** |
| S2: B and C fewer failed calls than A in the outage | **Pass** (5 and 5 against 11) |
| S2: recovery within 600 s | **Pass** (121 s and 130 s) |
| S3b: B fewer runs over budget than A in the slow phase | **Pass** (7 against 12) |
| S3b: B correctness not more than 2 lower | **Pass** (15 against 15) |
| S3b: routing returns after the slowdown | **Pass** (5 queries, 99.6 s) |
| S1: B and C within noise of A (paired intervals include 0) | **Pass** (cost, latency, correctness, both arms) |
| S3: reported as measured (expected: no change) | Reported: no route change; 8 against 8 over budget |
| S5: preference from genuine observations | **Not formed** (0 escalations); reported as the result |

## 9a. Findings recorded for the release (accepted by the owner, 7 Dec 2026)

These are documented as measured. Neither the confidence mechanism nor the preference-learning
algorithm was redesigned in response.

1. **Confidence check versus correctness (S5).** The router accepted 39 of 40 first attempts in
   the S5 learning phase, while 31 of 40 were rubric-correct; 8 of the 9 wrong answers were
   accepted. Across all 345 runs, 16 accepted answers were rubric-incorrect (14 in S5).
2. **No historical preference changes.** There were 0 natural escalations, so the escalation
   rate's Wilson lower bound was 0.0 in both qualifying contexts (25 and 12 observations).
   No starting-model preference formed or ended, in any arm or scenario.
3. **Retrieval misses.** Three document-question runs (S5 P32 in arm C; S3 S48 in arms A and B)
   got no passages. The estimator skipped retrieval because the best match (0.34 and 0.24) was
   under the 0.35 minimum. Two of the three were answered wrongly. These were not
   infrastructure failures: canaries passed, and there were 0 exceptions.
4. **Delayed adaptation (S3b).** The latency correction first acted 8 positions into the
   15-position slowdown, so 7 slow runs were still over budget. It kept acting for 4 positions
   after the slowdown ended.
5. **Recovery overhead (S2).** The 240 s set-aside outlasted the outage, so the first 6 recovery
   queries ran on the medium model. Recovery-phase cost was $0.00248 (B) and $0.00247 (C),
   against $0.00168 (A).

## 10. Remaining limitations

- Samples are small (10–32 pairs per comparison); the intervals are descriptive. The results
  describe this workload on these two days.
- **Preference learning remains undemonstrated live.** Its trigger, escalation, never fired
  naturally, and the confidence check accepted most wrong answers.
- Injected faults are simulated. The outage adds a fixed, roughly 1 s simulated error delay,
  and the slowdowns add a fixed delay after a real call. Natural Groq failures were rare (1).
- S3b adaptation took 8 slow positions to begin, and continued 4 positions past the end of the
  slowdown.
- The circuit breaker's growing set-aside period added cost after the outage cleared.
- The S1 advantage of B and C is one provider failure on A, not an optimizer effect.
- Rubrics are regex key facts written by AI agents. They are independent of the router but not
  of the toolchain. Some general-knowledge patterns are lenient.
- Arm A is adaptive NeuroRoute with feedback off, not a fixed large-model baseline. V3 makes no
  claim about savings against such a baseline.
- Groq's free-tier daily token limits are not reported in the response headers. Each session
  stayed well within them in practice (0 rate limits).

## 11. Suggested evidence and claims for the final PPT

Supported by these measurements, stated with sample sizes:
- **Outage resilience.** Under an injected small-model outage (12 queries per arm), feedback-
  enabled routing had 5 failed calls against 11, 23 model calls against 35, and a median
  latency of about 1.0 s against 2.3 s (about 0.8–0.9 s against 1.2 s on provider time alone),
  with correctness unchanged at 12/12. It returned to the small model about 2 minutes after the
  fault cleared.
- **Latency adaptation.** Under an injected +3 s slowdown of the medium model, B went over a 4 s
  budget 7 times against 12 out of 15, with correctness unchanged at 15/15. Over all 30 paired
  positions, B−A latency was −0.9 s [−1.5, −0.4].
- **Stability.** In stable conditions the feedback arms changed no route and made no adjustment
  (19 questions).
- **Safety.** The verifier ran on every high-risk query in every arm, and no policy change
  weakened a safety rule.
- **Total cost** of the 345-run live benchmark: $0.11 at list prices.

Do not claim:
- that starting-model preference learning was demonstrated or improves cost or accuracy;
- accuracy superiority (correctness was equal or within one answer);
- universal cost or computation savings (savings appear only under the injected faults);
- that the confidence check measures correctness (16 accepted answers were wrong).

Worth stating as findings:
- preference learning depends on escalations, which did not occur naturally;
- the S3 limitation (no cheaper model to step down to);
- the post-outage cost of the circuit breaker's set-aside period.
