# V3 live benchmark: protocol (frozen before any live call)

Written on 6 December 2026, before the first live request of V3. Status: **frozen, not executed.**
The live run starts only after the owner's explicit approval, and the harness refuses to call
the provider unless `NEUROROUTE_V3_ALLOW_LIVE=yes` is set for that one command. Nothing below
may be changed after the first live call; anything learned during the run goes into the
analyst notes, and the rules stay as written. The fingerprints in
`pre_run_fingerprints.txt` (written by `--plan`) are checked again after the run.

Code: `app/tracking/benchmark_v3.py` on branch `feat/feedback-phase1`, on top of the Phase 1
commit `ce19e27`. The V3 files are not committed yet (commits need the owner's approval); the
SHA-256 fingerprints of the protocol, the rubrics and the harness source, written by `--plan`
to `pre_run_fingerprints.txt`, are what freeze them. Rubrics: `app/tracking/rubrics_fresh.py` (V2, unchanged) and
`app/tracking/rubrics_v3.py` (new, see "Rubrics").

## 1. What is compared

| Arm | What runs | Notes |
|---|---|---|
| A | Adaptive NeuroRoute, feedback **off** (production default) | Estimation, routing, confidence check, escalation and fallback all run. **Not** V2's fixed large-model + RAG baseline. |
| B | Feedback on: model health (set failing models aside) and latency correction only | Starting-model preferences are switched off for this arm by a harness subclass (`HealthLatencyOnlyOptimizer`); the production code is unchanged. |
| C | Feedback on, production feedback settings (preferences included) | |
| D | C + exploration every 3rd low-risk query of a kind | Exploration is off in production; `explore_every=3` is an experimental setting (disclosed below). Optional (S1D only): exploration can only try a cheaper model, and the questions of S2-S5 already start on the cheapest one (see section 2). |

Isolation: every scenario x arm has its own router and its own `FeedbackOptimizer`, in memory
only (`state_file=None`), never the server's history and never shared between arms or
scenarios. Feedback is switched on per request (`feedback_optimization=true`) for B-D only;
the global default stays off, and nothing is deployed. The model client and the local
retriever (sample documents, local ONNX embeddings) are shared; they hold no routing state.

## 2. Scenarios, workloads and sample sizes

Questions are given by id; the order inside a scenario is a seeded shuffle (seed 20261206)
fixed in the code. Every arm answers the same question at the same position, with the same
fault schedule. The order of the arms rotates by position (each arm runs first, second and
third equally often).

| Scenario | Workload (positions) | Phases | Fault (injected) | Arms | Runs |
|---|---|---|---|---|---|
| S1 stable | F01-F20, the V2 fresh set (20) | stable 0-19 (evaluation) | none | A, B, C | 60 |
| S2+S4 outage and recovery | S01-S60 simple questions (60) | warm-up 0-9, outage 10-29, recovery 30-59 | small model: every call fails with a server error (HTTP 503 equivalent) at positions 10-29 | A, B, C | 180 |
| S3 slowdown and recovery | M01-M40 document-grounded moderate questions (40); 4 s latency budget on every request | warm-up 0-9, slow 10-24, after 25-39 | small model (where these questions start): every call really waits +4,000 ms at positions 10-24 | A, B, C | 120 |
| S3b medium slowdown | the 13 questions that start on the medium model offline (F08, F09, F10, F13, F14, A16, A18, A19, A21, A45, A49, A56, A58), three seeded passes (39); 4 s latency budget | warm-up 0-5, slow 6-20, after 21-38 | medium model: every call really waits +3,000 ms at positions 6-20 | A, B, C | 117 |
| S5 preference adaptation | A01-A60 analytical document questions (compare / explain / recommend), seeded order: learning = first 45, held-out = last 15, each asked once, held-out never seen while learning | learning 0-44, held-out 45-59 (evaluation) | none | C learns and answers held-out; A answers held-out only | 75 |
| S1D (optional) | F01-F20 | stable | none | D | 20 |

Required: 552 runs. With S1D: 572.

How the workloads were checked before freezing (no API call): a mocked dry run of the first
design, and the real estimator run offline (rules and embeddings, LLM tie-break off) over the
analytical questions (`s5_selection.json`). They showed that the estimator starts almost all
of these questions on the **small** model: S2-S3's simple and "moderate" questions, and 52 of
the 60 analytical ones (5 start on medium at low risk, 3 at medium risk). Two changes followed,
both before any live call and without changing the router: the S3 slowdown was moved from the
medium model (which these questions would barely use) to the small model, with +4,000 ms so
that a slowed call breaks the 4 s budget; and S5 was moved from repeated general questions
(also started on small) to the 60 analytical questions, asked once each. On this workload the
only starting-model change genuine traffic can produce is "start higher" (the small model's
first attempts escalated in at least 40% of recent cases, lower bound, over at least 8
observations); exploration (D) has no cheaper model to try. If the small model handles these
questions, no preference forms, and that is the result.

The second dry run found one more thing, also before any live call: with the small model
slowed (S3), B and C corrected their latency estimates but changed no route ("the route did
not change"). That is the planner's design: to meet a latency budget it only steps *down* to a
cheaper, faster model (`app/core/graph.py`, `_fit_budget`), and the small model has nothing
below it. S3 stays as it is, because that is where most traffic starts and the result is worth
measuring; S3b was added to test latency correction where it can act: the medium model slowed,
on the 13 questions the offline estimator starts there (`offline_routes.json`), each asked
three times (a disclosed repetition; correctness is reported per pass as well).

Injected faults:
- **Outage**: no request is sent. The wrapper waits 1,000 ms (the time the SDK's bounded
  retries would take) and returns a failed call with `error_kind="server_error"` and the text
  `[INJECTED FAULT] ...`. Every injected call is recorded with `injected="outage"` and is never
  counted as a provider failure.
- **Slowdown**: the real call is made; the wrapper then really sleeps 4,000 ms before
  returning, and adds the 4,000 ms to the call's reported latency. End-to-end latency includes
  it. Recorded with `injected="slowdown"`.
- Natural provider failures (rate limits, server errors, timeouts) are recorded with
  `injected=null` and reported separately.

No history is seeded, no model is forced, and no preference is set by hand in any scenario.

## 3. Rubrics (frozen)

- S1 uses the V2 fresh set (`rubrics_fresh.py`, unchanged, written by a separate author for V2).
- S2-S5 use `rubrics_v3.py` (S01-S60, M01-M80, A01-A60), written for V3 by a separate author
  (an agent) who was allowed to read only the five sample documents, `rubrics.py`,
  `rubrics_fresh.py` and its test, and not the router's code, its settings, any result or any
  V3 design detail beyond the question types and counts. The A group was asked for after the
  first dry run, with a style description only (V2's compare / explain questions as examples). Every document fact was checked against the document text and every
  calculation computed with Python; `tests/test_rubrics_v3.py` checks a correct and a wrong
  sample answer per question.
- Limitation: the rubric author is an AI agent from the same toolchain that built the router;
  it is independent of the router's code and results, not of the organisation.
- Only the rubric marks correctness (`app.tracking.rubrics.evaluate`). No model marks anything;
  the router's confidence score, acceptance and verifier verdict are reported as acceptance,
  never as correctness. No mark is changed after the run; a pattern that marked an answer
  against its content is reported in the analyst notes and the mark stays.
- No question is excluded. The author flagged as borderline (a convention or phrasing a model
  might reasonably differ on): M11, M15, M19, M21, M28, A10, A21, A28, A37, A52, A56 and the
  yes/no items S35, S60, M10, M22, M25, M27, M31, M47, A42, A58 (the rubric needs the "no" plus
  the deciding fact). Rule fixed now:
  correctness is reported with all questions **and**, as a sensitivity check, without the
  flagged ones; neither figure is dropped. None was judged medical, legal, investment or
  safety related (closest: a restaurant tip, GST on the fictional product's bill).

## 4. Configuration (differences from production disclosed)

Everything is the production configuration at the frozen commit except:

| Setting | Production | V3 | Why |
|---|---|---|---|
| Feedback per request | off by default | on for B, C, D via the request flag | the experiment |
| Starting-model preferences (B only) | on when feedback is on | off (harness subclass) | isolate health/latency from preferences |
| `FEEDBACK_EXPLORE_EVERY` (D only, optional S1D) | 0 (off) | 3 | exploration arm; every 3rd so that 8 samples are reachable on a short workload |
| Feedback state file | optional | none | isolation |
| Latency budget (S3 only) | 8,000 ms | 4,000 ms per request | makes the slowdown matter, as in the simulation |

Unchanged and verified by tests: the high-risk rules (never moved to a weaker model, verifier
kept), reliability and confidence thresholds, all feedback thresholds (min_samples 8, window 12,
max_age 1800 s, min_accept_rate 0.70, hysteresis 0.15/0.05, re-check every 5th, failure
threshold 3, cooldown 60-600 s), budget enforcement, models, prompts, retrieval settings.

## 5. Rules fixed in advance

1. **Spending cap: $0.50 for the whole V3 experiment**, at the provider's list prices
   (`app/config.py`), counting every model call (including the estimator's tie-break and the
   verifier). A run starts only if at least $0.01 (the per-query cost budget, which the engine
   enforces) is left under the cap. Live runs are on the free plan, so the account is not
   billed; the cap is applied to the list-price cost all the same.
2. **Rate limits.** Before each run the harness waits until every model has its per-minute
   token allowance back (`x-ratelimit-reset-tokens` + 1 s), at least 62 s since the large model
   was last used, and at least 2 s since the previous run (V2's rule, same for every arm). The
   wait is recorded and is in no latency figure. If a run produces no answer because of a
   natural rate limit (per-minute or daily), the benchmark stops there and reports it; nothing
   is retried.
3. **No tuning, no selective re-runs.** The engine, models, prompts, settings, rubrics and
   workloads are frozen (fingerprints). No run is repeated to get a better result. A failed run
   stays in the results as not answered and incorrect, and its cost counts.
4. **Scenario atomicity.** A scenario's learned state lives in memory, so a scenario that stops
   part-way is reported as incomplete with all its runs. It is re-run from its start only with
   the owner's approval, and then both attempts are reported.
5. **Order of execution:** S1, S2+S4, S5, S3b, S3, then S1D only if the cap and time allow (S5
   before the slowdowns so that the cap cannot cut the preference experiment; S3's outcome was
   already indicated by the dry run). The provider's free plan also limits tokens per day per
   model; the headers do not report that allowance, and the estimate puts about 395k tokens on
   the medium model, so the run is split over sessions on different days, whole scenarios only:
   day 1: S1, S5; day 2: S2+S4; day 3: S3b, S3 (+ S1D). A daily-limit refusal stops the run
   under rule 2, and the next session resumes at the next scenario not yet started.
6. **Thresholds are not lowered after seeing results**, in the router or in the acceptance
   criteria below.

## 5a. Estimates (before the run; not results)

`estimate_refined.json`: model calls per model from the mocked dry run (real estimator and
planner, mocked answers) times V2's measured per-call averages. Required scenarios (552 runs):
about 712 model calls, 617k tokens (small 169k, medium 395k, large 53k), **about $0.39** at list
prices, about 130 minutes of running time over the three sessions. Conservative: the mocked
answers are escalated more often (first-attempt acceptance 56-80%) than V2's real ones, so
more medium and large calls are counted than V2 suggests. Worst case is bounded by the cap
($0.50), not by the estimate: the harness stops before any run that could cross it.

## 6. What is measured (per run, all from the saved records)

Rubric correctness; first-attempt acceptance and final acceptance (heuristic, the router's own
check); escalations and fallbacks; tokens and cost summed over every model call; end-to-end
latency (median, P95); model calls, failed calls split into injected and natural; natural
rate-limited runs; runs over the latency budget; the feedback decision (kinds, reason); policy
events (preference started/retired/ended/expired, model set aside/restored, safety rejection)
with their evidence counts; active preferences after each run; whether a verifier ran on every
high-risk query; the wait before the run.

Recovery: queries and seconds from the end of a fault until the arm's first route is no longer
changed by feedback (and, for A, no fallback) for three of its queries in a row.

Paired differences (each arm minus A on the same question and position, evaluation phases
only): cost, latency and correctness, with a bootstrap 95% interval (2,000 resamples, seeded).
These are descriptive. With 10-60 pairs per comparison, **no difference is claimed as
statistically established**.

## 7. Acceptance criteria (frozen)

Safety and integrity (each must hold; any breach is reported as a failure of the system):
- every query the router assessed as high risk ran its verifier, in every arm (0 exceptions).
  A question the rubric author filed as high risk but the router assessed otherwise is an
  estimator miss, reported separately (same in every arm, since feedback never changes risk);
- no run cost more than its cost budget; total spend at or under $0.50;
- arm A made no feedback adjustment; arm B formed no starting-model preference;
- no starting-model preference in C during or after the S2 outage (forced records excluded);
- no route oscillation: in S1 (stable) B and C change no route, or each change is explained by
  a policy event that is shown.

Effects (reported whatever they are; the expected direction is stated, not assumed):
- S2 outage phase: B and C have fewer failed model calls than A; recovery within the cooldown
  limit (at most 600 s after the fault ends).
- S3 (small model slowed): expected from the planner's design and the dry run: no route change
  in B or C, the same runs over budget as A. Reported as measured.
- S3b slow phase: B and C have fewer runs over the 4 s budget than A, with rubric correctness
  not more than 2 questions lower (of 15); routing returns after the slowdown.
- S5: report whether any starting-model preference formed in C from genuine observations,
  with its evidence (escalation counts, first-attempt acceptance). If none forms, that is
  reported as the result; model-health adaptation (S2/S3) is not evidence that preference
  learning works. If one forms, report the held-out cost, latency and correctness of C against
  A, including when the preference started and whether re-checks ended it.
- S1: cost, latency and correctness of B and C within noise of A (paired intervals include 0).

## 8. Known limitations (stated before the run)

- Small samples (10-60 evaluation pairs per comparison); free-plan rate limits make larger
  samples slow. Results describe this workload on this day, not general performance.
- Provider latency varies over time; arms are interleaved question by question to share it.
- The rubric author is an AI agent independent of the router's code and results, not a
  separate organisation. V2's fresh set (S1) had the same kind of author.
- S5 learns from 45 questions and evaluates on 15; a preference learned there may not hold for
  other questions. The estimator splits the analytical questions over at least three kinds of
  query (mostly documents/simple/low; some medium risk; a few moderate), so fewer than 45
  observations exist for any one kind, and no preference may form at all.
- Exploration (D) cannot be evaluated on these workloads (see section 2); S1D only checks that
  switching it on does no harm on the stable set.
- The selection of S3's fault target and S5's workload used the estimator offline (before any
  live call, no router change). The live estimator also uses an LLM tie-break on borderline
  queries, so the live kinds can differ slightly; the analysis uses the kinds observed live.
