# V2 competitive benchmark: protocol

Written on 5 December 2026, before the first live request of the run. Nothing below was
changed afterwards; the results are in `benchmark_report.md`.

## What is run

- Four configurations on every question: always-small, always-large without retrieval,
  fixed large + retrieval, and NeuroRoute V2 (the engine as it stood after the reliability
  pass, unchanged).
- Two question sets, 20 questions each:
  - `original`: the V1 questions and rubrics (`app/tracking/rubrics.py`, unchanged), for a
    direct V1 to V2 comparison.
  - `fresh`: `app/tracking/rubrics_fresh.py`. Written from the five sample documents and
    standard references by a separate author who was allowed to read only those documents
    and `rubrics.py` (for the rubric format and to avoid repeating a question), not the
    router's code, its keyword lists, its examples or any result. Each rubric was checked
    with sample correct and wrong answers (`tests/test_rubrics_fresh.py`) before the run.
    No version of the router was developed against these questions.
- One run per configuration per question: 160 runs. The original set runs first.

## Rules fixed in advance

1. **Marking.** Only the rubrics mark an answer (key facts all present, no forbidden
   claim). No model marks anything; NeuroRoute's confidence score and labels are not used.
   No mark is changed after the run. If reading the answers shows that a pattern marked an
   answer against its content, that is reported in the analyst notes and the mark stays.
2. **No tuning, no selective re-runs.** The engine, the retrieval settings, the models, the
   prompts and both rubric files are frozen for the run (fingerprints in
   `pre_run_fingerprints.txt`, checked again after the run). No run is repeated to get a
   better result. A failed run stays in the results as not answered and incorrect, and its
   cost is counted.
3. **Order.** Question *i* (counted across both sets) runs the four configurations in order
   *i* mod 24 of 24 orders arranged as six Latin squares, so over each set of 20 questions
   every configuration runs first, second, third and fourth five times.
4. **Rate limits.** Before each run the benchmark waits until every model the run may call
   has its per-minute token allowance back (the provider's `x-ratelimit-reset-tokens`
   header plus 1 s), at least 62 s since the large model was last used (this account may
   ask it for 1,000 output tokens per minute), and at least 2 s since the previous run. The
   rule is the same for every configuration. This waiting is recorded per run and is in no
   latency figure.
5. **Throttling inside a run.** The provider SDK may resend a refused or failed call at
   most twice (the engine's existing setting). Such calls are counted, and the time they
   lost is reported separately from inference time.
6. **Stopping.** If a run produces no answer because the provider's rate limit was reached
   even after the SDK's retries, the benchmark stops and the situation is reported. That
   run is kept as a failure. Continuing later picks up at the next scheduled run; it does
   not repeat the failed one.
7. **Measured against estimated.** Every table in the report is computed from the saved
   records. Anything that is an estimate or an interpretation is labelled as such.

## Expectations used for "routing correctness"

Fixed before the run, from each question's category and source only:

| Category | Expected complexity | High risk | Retrieval | Calculator |
|---|---|---|---|---|
| simple_factual | simple | no | no | not scored |
| calculator | simple | no | no | yes |
| document | simple | no | yes | not scored |
| moderate_reasoning | moderate | no | yes if the source is a sample document, else no | not scored |
| complex_reasoning | complex | no | yes if the source is a sample document, else no | not scored |
| high_risk | not scored | yes | yes if the source is a sample document, else no | not scored |
| unsupported | not scored | no | not scored | not scored |

"Unnecessary retrieval" means passages were fetched for a question whose source is general
knowledge or arithmetic. "Unnecessary verification" is reported in two ways: verifier calls
on questions outside the high-risk and complex categories, and verifier calls on answers
the rubric already marked correct (which the router cannot know in advance).

## What is recorded per run

The answer and its mark; cost, tokens and latency as measured by the V1 benchmark code; the
provider's own usage report for every model call (input, output and reasoning tokens where
reported, queue and processing time); HTTP attempts and rate-limit headers; timings of the
query embedding, the risk check, the knowledge-base probe, retrieval, route planning, the
confidence check and the escalation decision; the wait before the run; and the complete
response (NeuroRoute: estimate, every attempt, every decision; fixed configurations: the
graph and its execution).
