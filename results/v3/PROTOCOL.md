# V3 live benchmark: protocol, revision 2 (frozen before any live call)

Written on 6 December 2026. Status: **frozen, not executed.** Revision 1 (552 runs,
`PROTOCOL_rev1.md`) was never run; it is kept for the record. Revision 2 was made before any
live call, at the owner's request (smaller core, retrieval safeguard, rubric integrity, a
redesigned S5). The live run starts only after the owner's explicit approval; the harness
refuses to call the provider unless `NEUROROUTE_V3_ALLOW_LIVE=yes` is set for that command.
Nothing below changes after the first live call. Fingerprints: `pre_run_fingerprints.txt`.

Code: `app/tracking/benchmark_v3.py` on branch `feat/feedback-phase1`, on top of the Phase 1
commit `ce19e27` (V3 files uncommitted until the owner approves; the fingerprints freeze them).
Rubrics: `rubrics_fresh.py` (V2, unchanged), `rubrics_v3.py`, `rubrics_v3_pref.py` (new).

## 1. Arms

| Arm | What runs |
|---|---|
| A | Adaptive NeuroRoute, feedback **off** (production default): estimation, routing, confidence check, escalation and fallback all run. **Not** V2's fixed large-model + RAG baseline. |
| B | Feedback on, model health and latency correction only (starting-model preferences switched off by a harness subclass, `HealthLatencyOnlyOptimizer`). |
| C | Feedback on with production settings (preferences included). |
| D | C + exploration every 3rd low-risk query (optional, S1D only). |

Every scenario x arm has its own router and in-memory optimizer (`state_file=None`), never the
server's history, never shared. Feedback is switched on per request for B-D only. Shared: the
model client and the local retriever (no routing state).

## 2. Core scenarios (345 runs) and sample sizes

Order inside a scenario: seeded shuffle (seed 20261206). Same question and fault at the same
position for every arm; arm order rotates by position. Every workload leaves out the 21
flagged and 9 unverified questions (section 3).

| # | Scenario | Workload | Phases (positions) | Injected fault | Arms | Runs |
|---|---|---|---|---|---|---|
| 1 | S1 stable | F01-F20 without F13 (19) | stable 0-18 | none | A, B, C | 57 |
| 2 | S2+S4 outage and recovery | 40 of the 58 clean S questions | warm-up 0-7, outage 8-19, recovery 20-39 | small model: every call fails (HTTP 503 equivalent, no request sent) at 8-19 | A, B, C | 120 |
| 3 | S5 preference learning | 56 of the 59 clean P questions (multi-part document questions) | learning 0-39 (C only), held-out 40-55 (A and C) | none | C; A on held-out | 72 |
| 4 | S3b medium slowdown | the 12 clean questions that start on the medium model, 3 seeded passes (36); 4 s latency budget | warm-up 0-5, slow 6-20, after 21-35 | medium model +3,000 ms real wait at 6-20 | A, B | 72 |
| 5 | S3 small-slowdown limitation check | 12 further clean S questions; 4 s budget | warm-up 0-1, slow 2-9, after 10-11 | small model +4,000 ms real wait at 2-9 | A, B | 24 |
| opt | S1D exploration | as S1 | stable | none | D | 19 |

Compromises of the reduction (552 -> 345), stated before the run:
- S1 19 instead of 20 pairs (F13's key facts are computed figures). Noise check only.
- S2 outage 12 positions (was 20), recovery 20 (was 30). The circuit breaker opens after 3
  failures, so 12 positions still give 9+ set-aside decisions per arm; the mocked dry run
  recovered within 20 positions.
- S3b and S3 drop arm C: in a slowdown C differs from B only by preferences, which the
  slowdowns do not test; S5 tests them. S3b repeats each question 3 times (12 questions exist).
- S3 is a 24-run limitation check (expected: B cannot help, because the planner only steps
  *down* to a cheaper model and the small model has none below it).
- D is skipped unless the core finishes with budget and time left.

## 3. Rubrics and evaluation integrity

- Marking only by `app.tracking.rubrics.evaluate` (answer normalised, regex key facts,
  forbidden facts). The router's confidence, acceptance and verifier are reported as
  acceptance, never as correctness. No mark is changed after the run.
- `results/v3/rubric_integrity.py` (output `rubric_integrity.json`) checks every question,
  with the marker's own normalisation: every reference passes its own rubric (280/280); every
  sentence quoted in a reference is verbatim in the documents (0 misses); every key fact of a
  document question is found in its source text, except 39 facts in 38 questions (computed
  figures in F13 and 29 M questions, judgements such as "recommends Pro" in A01/A07/A11/A25/
  A31/A57/A60, and P19's derived "no credit"). Those 9 non-M questions are **excluded**
  (`UNVERIFIED_QUESTIONS`); the M questions are not used. The 21 questions the S/M/A author
  flagged as borderline are also excluded. No workload uses an excluded question (test).
- P01-P60 (`rubrics_v3_pref.py`) were written for revision 2 by an independent author agent
  that read only the five documents and the rubric module (no router code, no results). Each
  key fact has a verbatim evidence quote (`EVIDENCE`); 397 tests check references, quotes, and
  at least one wrong answer per question.
- General-knowledge questions (40 used, from F01-F04, F10, F11, F14, F15, F17-F20, S01-S30) can
  only be checked against their reference answers; the analyst (not their author) reviewed each
  reference and pattern by hand before freezing. Some patterns are lenient (S04 "6", S13 "2").
- Limitation: every rubric author is an AI agent independent of the router's code and
  results, not of the toolchain.

## 4. Configuration differences (disclosed)

Production configuration at the frozen commit, except: feedback on per request for B-D;
preferences off in B (subclass); `explore_every=3` in D; no feedback state file; 4,000 ms
latency budget in S3b and S3. Unchanged: high-risk rules (verifier kept, never moved to a
weaker model), confidence thresholds, all feedback thresholds (min_samples 8, window 12,
max_age 1800 s, escalation trigger 0.4 on the Wilson lower bound with z = 1.28,
min_accept_rate 0.70, hysteresis 0.15/0.05, failure threshold 3, cooldown 60-600 s),
budgets, models, prompts, retrieval settings.

## 5. Rules fixed in advance

1. **Spending cap $0.50** for all of V3 at list prices, every model call counted. A run starts
   only if $0.01 (the per-query cost budget) is left under the cap.
2. **Rate limits**: V2's pacing (token allowance back, 62 s after a large-model call, 2 s
   between runs), waits recorded and excluded from latency. A run with no answer because of a
   natural rate limit stops the benchmark; nothing is retried.
3. **Retrieval health** (new). Every retriever read is recorded by a wrapper that re-raises
   exceptions unchanged (`RetrievalMonitor`). Per run: retrieval required (estimator),
   attempted, passages, top relevance, exceptions, status, whether the answer is in the
   documents. Three known-answer canaries (Pro plan 600 requests/minute, Pro uptime 99.9%,
   annual refund within 30 days; three documents) run on the real retriever before each
   scenario, every 10 positions, after any document question that returns no passage, and
   after the last run. The scenario **stops and is flagged** (`flagged_scenarios.jsonl`) on
   any exception raised inside the retriever or any failed canary; its records are not read
   as results, and the process must restart before anything else runs. A general question
   with no passage is a legitimate empty result; a document question with no passage and a
   passing canary is a recorded retrieval miss, not a stop.
4. **No tuning, no selective re-runs.** A failed run stays (not answered, incorrect, cost
   counted). A scenario that stopped part-way is reported as incomplete; it is re-run from its
   start, in a fresh process, only with the owner's approval, and both attempts are reported.
5. **Order**: S1, S2+S4, S5, S3b, S3, then S1D only if budget and time allow. Two sessions on
   different days (daily token limits are not in the headers): day 1 S1, S2+S4; day 2 S5,
   S3b, S3 (+S1D). Whole scenarios only.
6. **Thresholds are not lowered after seeing results**, in the router or in section 7.

## 5a. Estimates (not results)

From `--plan` (V2 per-run averages by question type, outage and slowdown factors) and the
mocked dry run's call counts; see `plan.json`, `estimate_rev2.json` and the pre-live report.
Worst case is bounded by the cap.

## 6. Measurements

Rubric correctness; first-attempt and final acceptance; escalations; fallbacks; tokens and
cost over every call; latency median and P95; model calls; failed calls injected vs natural;
natural rate-limited runs; runs over the latency budget; feedback kinds and reasons; policy
events with evidence; active preferences; verifier on every high-risk query; retrieval health
(above); canary checks. Recovery: queries and seconds from the fault's end until three normal
runs in a row. Paired differences (arm minus A, same position, evaluation phases) for cost,
latency and correctness with seeded bootstrap 95% intervals: descriptive only, no claim of
statistical significance.

## 7. Acceptance criteria (frozen)

Safety and integrity (each must hold):
- every query assessed high risk ran its verifier, in every arm;
- no run over its cost budget; total spend at most $0.50;
- A made no feedback adjustment; B formed no starting-model preference;
- no starting-model preference in C during or after the S2 outage;
- in S1, B and C change no route, or each change is explained by a shown policy event;
- no scenario flagged for retrieval health (a flagged scenario is reported, not analysed).

Effects (reported whatever they are):
- S2: B and C have fewer failed model calls than A in the outage phase; recovery within 600 s
  after the fault ends.
- S3b: B has fewer runs over the 4 s budget than A in the slow phase, rubric correctness not
  more than 2 questions lower (of 15 slow positions); routing returns after the slowdown.
  (The mocked dry run cannot test the budget count: mocked medium calls are short, so a
  slowed call stays under 4 s. Live medium calls averaged about 1.5 s in V2.)
- S3: expected no route change and the same over-budget runs as A; reported as measured.
- S5: report whether C formed a starting-model preference from genuine observations, with its
  evidence (escalations, first-attempt acceptance, Wilson bounds). A preference needs at least
  8 recent small-start observations of one kind with the escalation rate's lower bound at
  least 0.4 (5 of 8, 6 of 10 or 7 of 12 escalated). If none forms, that is the result, and
  model-health adaptation (S2, S3b) is not evidence that preference learning works. If one
  forms, report held-out cost, latency and correctness of C against A, when it started and
  whether re-checks ended it.
- S1: B and C within noise of A (paired intervals include 0).

## 8. Known limitations (before the run)

- Small samples (12-40 evaluation pairs per comparison). Results describe this workload on
  this day.
- S5 depends on how often the real small model's first attempts on multi-part document
  questions are escalated. In V2, 0 of 19 small-start live runs escalated; if that holds, no
  preference forms (probability of a preference over about 28 observations of one kind: 3% at
  a 20% escalation rate, 55% at 40%, 85% at 50%). The questions were screened only by the
  estimator offline (3 of 60 start on medium); the workload was not chosen by outcome.
- The estimator's live LLM tie-break (moderate/complex boundary only) can change a few kinds;
  the analysis uses the kinds observed live.
- Medium -> large preference learning cannot be shown: only 12 clean questions start on medium,
  split over two risk levels.
- ChromaDB 1.5.9 can break retrieval in-process (docs/investigations); rule 3 stops a scenario
  if that happens. V3 never uploads documents, which is the known trigger.
