# NeuroRoute: technical details

The full reference: how each stage works, budgets, documents, feedback-driven
optimization, benchmark methodology and results, security, deployment and acknowledgements.
The short overview is in the [README](../README.md).

## Architecture

```mermaid
flowchart LR
    Q[Input query] --> E[Complexity Estimator]
    E --> G[Model/Tool Graph Generation]
    G --> X[Execution]
    X --> C{Confidence Check}
    C -- confident --> T[Termination: return answer]
    C -- not confident --> S[Escalation]
    S -- stronger route, within budget --> G
    S -- budget or attempts exhausted --> T
```

| Stage | Module | What it does |
|---|---|---|
| Complexity Estimator | `app/core/estimator.py` | Scores the query 0–1, sets a risk level, and decides whether retrieval, tools or verification are needed. |
| Model/Tool Graph Generation | `app/core/graph.py` | Picks a route template and builds a `ComputationGraph` with estimated cost and latency. |
| Execution | `app/core/executor.py` | Runs the graph's nodes in order and records tokens, cost and latency per node. |
| Confidence Check | `app/core/confidence.py` | Combines confidence signals into one score and compares it with a threshold. |
| Escalation / Termination | `app/core/escalator.py` | Accepts the answer, retries on a stronger route, or stops when the budget runs out. |

`app/core/pipeline.py` runs these five stages in order and repeats stages 2 to 5 on a
stronger route each time the escalator asks for it.

## How a query flows through the system

1. **Estimate.** Text rules score the query from 0 to 1 using its length, reasoning words
   ("compare", "step by step"), code words and how many parts it has. The risk level
   comes from `app/core/risk.py`. What makes a request high risk is that someone may act
   on the answer, not its subject: "Can I take leftover antibiotics for this cough?" is
   advice, "How do antibiotics kill bacteria?" is an explanation. Keyword groups for
   medical, legal, financial and safety topics are combined with a small local classifier
   over the query's embedding (the model retrieval already uses; no model call), trained
   on about 220 example requests in `app/core/risk_examples.py`: advice to act on, against
   general explanations, low-stakes personal questions, ordinary requests and product
   billing questions. So "my father is on blood thinners, is ibuprofen OK?" is caught
   without naming a listed word, and a keyword inside a general explanation is lowered to
   medium risk when the classifier is clearly below its cut-offs. When the local check is
   not sure, the request is at least medium risk and the small model is asked once (the
   same bounded call as the tie-break below, at most one per query, within a tenth of
   the cost budget); it can raise the risk, never lower it. The retriever reports how similar the best indexed passage is to the query
   (cosine similarity, 0 to 1). Retrieval is used only when that score reaches the minimum
   relevance (0.35 by default, `RAG_MIN_RELEVANCE`); the score and the reason are kept in
   the trace either way. The estimator also notes whether the question *depends* on the
   documents: it names the documented subject, or says "according to our docs". A
   calculator check decides if a tool is needed. Only when the score lands within 0.07 of
   the moderate/complex cut-off is the small model asked to classify (a wrong level there
   costs a large-model call). At the simple/moderate cut-off it is not asked: the call
   costs about as much as trying the small model, and a borderline query with something
   at stake (medium risk) starts on the medium model instead. A high-risk query never
   needs the question: it gets the large model and a verifier whatever its level.
2. **Design the graph.** The generator starts from the default route for the level
   (simple: small model; moderate: retrieval + medium model; complex: retrieval + large
   model + verifier) and adapts it: retrieval is dropped when no passage is relevant
   enough, a calculator is added for arithmetic, high risk raises the model and adds a
   verifier. A model tier that failed earlier in the request is not planned again. The
   plan must then fit the budget (see *Budgets* below).
3. **Execute.** Nodes run in dependency order. Relevant passages and tool results are
   written into the prompt of the answering model, which ends its answer with a
   `CONFIDENCE: n` line. A passage below the minimum relevance never reaches a prompt. A
   verifier, when present, returns a `SCORE: n`. It judges a general-knowledge answer on
   its facts, reasoning, completeness and relevance, and checks a document answer against
   the retrieved passages; it is never told to approve. If the question depends on the
   documents and no relevant passage exists, the model is told to say so and not to guess
   organisation-specific facts. Tokens, cost and latency are recorded per node.
   Three things keep a request from paying twice:
   * *Adaptive verification.* A verifier that is not mandatory is left out when its
     verdict could not change the decision: the retrieved passages already back the
     answer's words and figures (grounding 0.80 or more) and the other signals clear the
     bar with 0.05 to spare, or the answer was cut off or says it cannot answer. The
     model's own confidence is never enough, so an answer from the model's own knowledge
     is still verified. A mandatory verifier (high risk, or a retry after an answer that
     was not trusted) always runs. `adaptive_verification = False` verifies every time.
   * *Bounded recovery.* If a reply holds no text because the whole allowance went on
     hidden reasoning, the same request goes once more to the same model with a lower
     reasoning effort (lowered, never switched off), provided the budget covers it. Both
     calls are billed, counted and shown in the trace. There is no second retry.
   * *Reuse.* Retrieval and calculator results are computed once per request and reused
     by later attempts.
4. **Check confidence.** Up to four signals are averaged with weights: verifier score
   (0.40), self-reported confidence (0.25), retrieval grounding (0.20) and answer quality
   (0.15). Grounding checks that the words and numbers in the answer appear in the
   passages. Answer quality penalises hedging, very short answers and non-answers. The bar
   is 0.75, or 0.85 for high-risk queries. A signal the route never asked for (a simple
   route has no verifier) is left out of the average. A signal that was expected but is
   missing or unreadable (no `CONFIDENCE:` line, a value such as 150, a verifier call
   that failed) counts as a neutral 0.5 and is listed in `missing_signals`, so a missing
   signal can never raise the score. The score is a routing heuristic, not a calibrated
   probability that the answer is correct.
5. **Accept, escalate or stop.** The answer is accepted when the score clears the bar
   *and* nothing blocks it. Two things block an answer whatever its score: a high-risk
   query whose answer was not scored by a verifier, and an answer cut off at the output
   token limit (`finish_reason` = `length`). An answer that read passages and says they
   do not hold the information is *missing evidence*, not a weak model: a stronger model
   would read the same passages. The router then checks, without a model call, whether
   passages it did not read mention what the question asks about. If so, the same model
   reads up to 8 passages once. Otherwise, for a question that needs reasoning and whose
   passages do mention most of its terms, the next model gives one second opinion. In
   every other case, and after either of those steps, it stops with
   `insufficient_grounding`. Otherwise the router retries one model tier
   higher with a verifier; a blocked answer from the strongest route is retried on the
   same route, with twice the output allowance after a cut-off where the model permits
   it (a cut-off answer is not sent to a stronger model that accepts no more output than
   was already allowed, and a reasoning-only reply is not either). A longer retry is
   refused when the budget left cannot pay for a longer answer. Where the allowance cannot
   grow at all (the large model's 1,000-token cap), the same model is asked once, in
   place, for a shorter answer at its lower reasoning effort, if the budget covers that
   call; if this answer is cut off too, the longer one is returned as `incomplete`.
   An answer that covers part of a question and says the documents do not hold the rest
   keeps the part it answers: it is scored on that part, never plainly accepted, returned
   as `partial`, and the sentences that declare the gap are listed in
   `unsupported_parts`. If the answering model itself is unavailable (rate limit, a request larger than
   the account allows, timeout, outage), the router moves to the next stronger model, or
   *falls back* to the next weaker one with a verifier when nothing stronger is left. A
   fallback answer is always labelled (`fallback_used`, `fallback_reason`, a warning),
   and a high-risk fallback answer still needs a valid verifier score. A tier that failed
   is not called again in the same request, and failures that any model would repeat (bad
   key, no network) are not retried at all. The router stops after 2 further attempts,
   when the budget is spent or cannot cover another attempt, or when nothing else is left
   to try. It then returns the best answer it has, marked in `answer_status` as
   `low_confidence`, `unverified`, `incomplete`, `partial` or `insufficient_grounding`,
   with the reasons in `warnings`.

A reasoning effort is only sent to a model the provider documents it for
(`supported_reasoning_efforts` in `app/config.py`, checked when the configuration loads).
If a model refuses a one-off effort anyway, the refusal is recorded, the value is not
sent to that model again and its normal settings are left alone. `python run.py ping`
sends each model's recovery effort once, so a refusal shows up before a real request.

Every step is written to `FinalResponse.path` with its latency, cost and tokens.

### Budgets

Each query has a cost budget ($0.01 by default), a latency budget (8 s) and a token
budget (16,000).

* **Cost is checked before every model call.** The worst case of a call is its input
  estimate, padded by 10% plus 80 tokens, plus its whole output allowance
  (`max_completion_tokens`). Hidden reasoning tokens are part of the completion tokens
  Groq reports and bills, so the allowance covers them and they are not counted twice.
  The planner fits the worst case of the whole route into the budget that is left:
  it shortens the answer allowance, then the verifier allowance, then removes an
  *optional* verifier, then steps the model down. A mandatory verifier (high risk, or
  requested after a failed check) is never removed to save money. The executor repeats
  the check with the real prompt before sending each call, setting aside the cost of a
  verifier that still has to run. A call that cannot fit is not sent.
* **What is not guaranteed.** The output side of the bound is exact. The input side
  rests on a local estimate (about four characters per token); in the live calls of
  4 Dec 2026 the real count was at most 71 tokens or 5% above it, inside the padding,
  but an unusual prompt could exceed it by a small amount. Reported costs always use the
  token counts Groq returns, never the estimates.
* **Latency and tokens are soft budgets.** They are planned against expected values and
  stop further attempts once exceeded, but a slow or long reply can overshoot them.

### Output caps and rate limits

`OUTPUT_CAP_SMALL`, `OUTPUT_CAP_MEDIUM` and `OUTPUT_CAP_LARGE` in `.env` set the most
output tokens one request to a tier may ask for (0 removes the cap). The large tier
defaults to 1000 because Groq refused a 1024-token request to `qwen/qwen3.8-27b` on the
free plan on 4 Dec 2026 ("output tokens per minute: Limit 1000, Requested 1024"). When
the allowance leaves little room after the model's reasoning, the prompt asks for a
shorter answer. The client tells a request that is *too large for the account* (never
retried, and the limit is remembered) from a rate limit that is *used up for the moment*.
`python run.py ping` prints each tier's cap and the limits Groq reports in its response
headers.

### Computational components

| Component | Module | Notes |
|---|---|---|
| Small model | `app/components/models.py` | `openai/gpt-oss-20b` on Groq |
| Medium model | `app/components/models.py` | `openai/gpt-oss-120b` on Groq |
| Large model | `app/components/models.py` | `qwen/qwen3.8-27b` on Groq (preview model) |
| Retriever (RAG) | `app/components/retriever.py` | Local ChromaDB store over `data/sample_docs/`, embedded with all-MiniLM-L6-v2 running locally. One chunk per Markdown section, labelled with the document title and heading; ranked by meaning plus a keyword (BM25) match. A passage must still reach the minimum relevance on meaning alone |
| Calculator tool | `app/components/tools.py` | Exact arithmetic with a safe parser (no `eval`) |
| Verifier | a second model call | Scores the answer on complex and high-risk routes (output allowance: `VERIFIER_MAX_OUTPUT_TOKENS`, default 1024) |

### Model tiers

Prices and speeds are from the [Groq models page](https://console.groq.com/docs/models),
checked on 3 Dec 2026. They live in `app/config.py`.

| Tier | Model | Input $/1M tokens | Output $/1M tokens | Speed (tokens/s) | Reasoning effort |
|---|---|---|---|---|---|
| Small | `openai/gpt-oss-20b` | 0.17 | 0.36 | ~1000 | low |
| Medium | `openai/gpt-oss-120b` | 0.33 | 0.71 | ~500 | medium |
| Large | `qwen/qwen3.8-27b` | 0.80 | 4.00 | ~450 | medium |

All three are reasoning models: they "think" before answering, and thinking tokens are
billed as output tokens. Reasoning effort is a second cost dial alongside model size.

### Sample documents

`data/sample_docs/` holds five short documents about **Acme Cloud, a fictional hosting
company** (plans, API limits, SLA, security, billing). The models cannot know these facts,
so questions about them genuinely need retrieval. Replace them with your own `.md` or
`.txt` files and run `python run.py index`.

### Your own documents (custom knowledge base)

A visitor can add their own PDF, TXT and Markdown files in the dashboard and choose which
knowledge base a question may read: the sample documents, their uploads, or both.

| | |
|---|---|
| Reading | PDF text is read page by page with `pypdf` (page numbers are kept); TXT and Markdown are decoded as text. Scanned PDFs (images), password-protected and damaged files are refused with a reason |
| Chunking, embedding, search | The same code as the sample documents: one chunk per Markdown section (`split_sections`), fixed-size chunks for text without headings, a PDF cut page by page; all-MiniLM-L6-v2 embeddings; ChromaDB; the same relevance cut-off and keyword bonus |
| Duplicates | A file is identified by the SHA-256 of its bytes. The same bytes are stored once per session, whatever the file is called |
| Isolation | Each browser session has a random ID and its own ChromaDB collection (named from a hash of the ID). A request reads only the collection of the session ID it carries |
| Limits | 5 MB per file, 5 documents per session, 200 PDF pages, 400 passages per document (`UPLOAD_MAX_FILE_MB`, `UPLOAD_MAX_DOCUMENTS`, `Settings.uploads`). A longer document is indexed up to the limit and marked as such |
| Clean-up | Removing a document or resetting deletes its passages at once. A session's collection is deleted 24 hours after its last upload |
| Routing | The estimator's knowledge-base probe looks in the selected knowledge base, so the decision to retrieve depends on it. A general question scores below the cut-off against any of them and is answered without retrieval |
| Grounding | Under every answer, **Sources** lists the documents, the PDF pages and the passages the answer was written from, says when no document was used (general knowledge), when the documents do not hold what was asked, which part the answer says is missing, and which figures in the answer are in no passage |
| Untrusted text | What a file says is data. Uploaded passages go into the user message between `<<<` and `>>>`, marked "uploaded file", and the instructions tell the model not to act on anything written inside them. Sentences that address the model (attempts to change its rules, role or output format) are replaced with a note before any model sees the passage, and the upload panel says so. File names are reduced to plain characters. This lowers the risk of prompt injection; it cannot remove it |

With the default knowledge base every call to the retriever is exactly what it was before
this feature (`QueryRequest.retrieval_scope()` is empty), so the benchmarks are unaffected.
The API takes the same selection (`knowledge_base` and `session_id` on `POST /route`);
uploading itself is only offered in the dashboard.

### Learning from past queries (feedback-driven optimization)

Optional and **off by default**, so benchmark runs are reproducible. Switch it on with
`FEEDBACK_OPTIMIZATION=1`, per request with `"feedback_optimization": true` on
`POST /route`, or with **Learn from past queries** under **Playground → Advanced configuration**. When it is
off nothing is recorded and no decision is touched.

When it is on, the router keeps a short history of what each route cost and how it went,
and makes three small, bounded changes to later routes. It trains no model and makes no
model call; it is counting and arithmetic over the numbers the metrics layer already
produces (`RequestMetrics`).

| | |
|---|---|
| What is recorded | Per kind of query (category, complexity, risk level), starting model and route: cost, latency, tokens, the confidence check's score, whether the answer was accepted, escalations, failures and fallbacks. Per model: recent calls, failures by kind, and how fast it was against the planner's estimate. **Numbers and labels only: no query, answer, document text or session ID** |
| Heuristic or verified | "Accepted" and "reliability" are the router's own confidence check, a heuristic. "Verified" counts only answers a person marked right or wrong (dashboard buttons, `POST /feedback/verdict`). The two are stored and shown apart, and verified wrong answers veto a cheaper starting model |
| Change 1: a failing model | Three rate-limit, timeout or server errors in a row within two minutes set a model aside for 60 s (doubling up to 10 minutes if it fails again right after). Then it is tried again, and one success clears it |
| Change 2: latency estimates | When a model's recent calls ran clearly slower or faster than the planner assumes (median of at least 5 calls from the last 5 minutes, limited to 4x), the planner's latency estimates are corrected. Routes change only through the existing latency-budget rules |
| Change 3: starting model | For one kind of query, start one model higher when at least 5 of the first 8 (7 of the last 12) first attempts were escalated; or start on a neighbouring model whose record is reliable and at least 15% better on cost and latency combined. A cheaper model must have its *first attempts* accepted (cautious estimate at least 70%): an answer accepted only after an escalation came from a stronger model. Every 5th such query still takes the rule-based route, and the preference ends when the most recent of those re-checks (the last 4, at least 3) stop supporting it |
| Forced records | A query whose route was forced by a failing model (a model set aside, a starting model whose call failed at the provider, or a fallback) is recorded and shown, but never used to compare starting models, so an outage cannot steer routes after the model recovers |
| Policy log | `GET /feedback` and the **Self-optimization** tab list the preferences in force (rule-based and preferred starting model, reason, observations, re-checks, whether the evidence has aged out) and a bounded log of policy changes: preferences started, retired after recovery, ended or expired, models set aside and restored, and suggestions rejected by the safety gate |
| Not enough evidence | Fewer than 8 recent observations (30 minutes) of a kind of query: the rule-based route is used, and the response says so |
| Never changed | Retrieval and grounding, the confidence thresholds, budgets, risk classification and the mandatory verifier. A high-risk query never gets a different starting model, and a failing model is not avoided for it if the replacement would be weaker. Every adjusted route is checked against these rules before it runs; if the check fails, the rule-based route runs |
| Explainability | Every response carries `feedback`: whether history changed the route, the rule-based route, the route used, the reason and the observations behind it. The path shows a "feedback optimizer" step that begins "Rule-based decision." or "Feedback-driven decision.". The dashboard shows the same under **Historical feedback** |
| Isolation | Questions about uploaded documents keep their history inside the session (keyed by a hash of the session ID, forgotten with the oldest sessions beyond 200). Questions on the sample documents share one history. Model health is shared, because it is about the provider. **Known limitation of this release:** on the public demo, every visitor who switches **Learn from past queries** on reads and writes that shared history and model health in the one running server, so one opted-in visitor's queries can change another opted-in visitor's routes (within the bounded changes above; safety rules never change). Visitors who leave it off (the default) are never affected, and only an administrator can reset it |
| Reset | **Reset optimization history** in the dashboard and `DELETE /feedback` (both only with `ADMIN_CONTROLS=1`), or `python run.py feedback-reset` for a saved file |
| Storage | In memory. Set `FEEDBACK_STATE_FILE` to keep the shared history in a small JSON file across restarts (on Render's free tier the disk is temporary, so history starts again after a deploy) |
| Exploration | Without it the router learns that a cheaper model is enough only from evidence that arrives by itself (outages, fallbacks). `FEEDBACK_EXPLORE_EVERY=N` lets every Nth low-risk query of a kind try the model below. Off by default |

**Simulated evidence only.** `python run.py simulate` routes the same 300 queries with and
without feedback through the real router, with scripted models, documents and time, for
five random seeds, and saves `results/feedback_sim/`. No model provider is called. Mean of
the five seeds, feedback against static:

| Scenario (simulated) | Cost | Mean latency | Other | Routes changed |
|---|---:|---:|---|---:|
| Nothing changes (control) | 0.0% | 0.0% | identical routes | 0 of 300 |
| Large model rate limited for 100 queries | -4.1% | -17.6% | failed model calls 30.6 to 11.0 | 23 |
| Medium model slows down, 4 s latency budget | -1.5% | -23.2% | queries over budget 27.4 to 12.6 | 40 |
| Small model gets worse for 100 queries, then recovers | -0.5% | -2.7% | escalations 52.8 to 29.4 | 65 |
| Noisy confidence signals, nothing really changes | +0.2% | +0.2% | | 2 |
| Medium model becomes expensive (exploration switched on) | -7.8% | -4.3% | | 22 |

The table above is the saved run from before the forced-record, first-attempt and re-check
changes. The same scenarios, seeds and settings re-run on the current code are in
`results/feedback_sim_phase1/` (`comparison.md` sets both side by side, per phase, and explains each
difference): outage -2.2% cost / -17.7% latency, slowdown -1.2% / -23.3%, small-model drift
-0.7% / -3.1%, noisy +0.2% / +0.2%, expensive medium -6.4% / -2.2%, control unchanged.

Simulated correctness (the simulator's own ground truth) stayed within 0.3 points in every
scenario. The layer took about 0.4 ms of real time per query (largest single value about
2 ms).

What the simulations also show: the layer reacts with a delay (about 10 queries into an
outage, about 25 into a quality drop) and returns with a delay, so a short disruption can
cost as much on the way back as it saved (in the small-model scenario: -4.8% cost while
the model was worse, +4.6% in the 100 queries after it recovered). The thresholds were
chosen while building these scenarios, so the table is not independent validation.

**Measured live (V3, 6-7 Dec 2026, `results/v3/V3_REPORT.md`).** 345 live Groq runs, the same
questions at the same positions with the switch off (A) and on (B: model health and latency
only; C: production settings), with injected faults:
- Small model down for 12 queries: 5 failed calls with feedback against 11 without, 23 model
  calls against 35, median latency about 1.0 s against 2.3 s, all 12 correct in every arm;
  routing returned to the small model about 2 minutes after the fault. The set-aside outlasted
  the outage, so the first 6 queries afterwards ran on the medium model (higher cost).
- Medium model slowed by 3 s, 4 s budget: 7 of 15 queries over budget with feedback against 12,
  correctness 15/15 for both; the correction started only 8 queries into the slowdown.
- Nothing faulty (19 questions): no route changed.
- **Starting-model preferences (change 3) formed in no scenario.** They learn from
  escalations, and there were none: the confidence check accepted 39 of 40 first attempts in
  the preference scenario while 31 were correct. Preference learning is therefore not
  demonstrated live; operational adaptation (changes 1 and 2) is.

### Route templates

Defined in `app/models/routes.py`.

| Route | Pathway | Typical use |
|---|---|---|
| `direct_small` | small model | Easy requests |
| `rag_small` | retrieval → small model | Simple lookups of facts in the documents |
| `tool_small` | calculator → small model | Plain arithmetic |
| `direct_medium` | medium model | Moderate reasoning, no outside knowledge |
| `rag_medium` | retrieval → medium model | Questions about the indexed documents |
| `tool_medium` | tool → medium model | Arithmetic and similar tasks |
| `verified_large` | retrieval → large model → verifier | Complex or high-risk requests |

Graphs are composed per query, so combinations outside this list also occur. They are
named after their parts, for example `medium+verifier` after an escalation.

## Design goals

| Goal | Where it is handled |
|---|---|
| Which model should run? | `ComplexityEstimate.recommended_tier`, three tiers in `app/config.py` |
| Whether retrieval is necessary | `ComplexityEstimate.needs_retrieval`, `RETRIEVAL` graph nodes |
| Whether an external tool should be invoked | `ComplexityEstimate.needs_tools`, `TOOL` graph nodes |
| Whether another model should verify the result | `ComplexityEstimate.needs_verification`, `VERIFIER` graph nodes |
| How much computational budget to allocate | `BudgetConstraints` per request, `BudgetSettings` defaults |
| When the system should stop reasoning | `EscalationDecision` and `TerminationReason` |
| At least 3 computational components | Three model tiers, retriever, tools, verifier |
| Dynamic routing | A new `ComputationGraph` is generated per query and per attempt |
| Confidence estimation | `ConfidenceScore` with its individual `ConfidenceSignals` |
| Cost/latency tracking | `TokenUsage`, cost and latency on every node, attempt and response; `MetricsTracker` totals at `GET /metrics` |
| Automatic escalation | `Escalator` moves to the next tier when confidence is below the threshold |
| Measurable improvement over a fixed pipeline | `BaselineComparison` per query, and the benchmark in `app/tracking/benchmark.py` against the fixed "retrieval + large model" pipeline |

Vision and audio processing are out of scope for this build; the router works on text.

## Project structure

```
neuroroute/
├── app/
│   ├── main.py                 # FastAPI app
│   ├── config.py               # Settings, model tiers, budgets, thresholds
│   ├── models/
│   │   ├── schemas.py          # Pydantic data models for every pipeline stage
│   │   └── routes.py           # Route templates
│   ├── core/
│   │   ├── pipeline.py         # Runs the five stages for one query
│   │   ├── estimator.py        # Complexity Estimator
│   │   ├── graph.py            # Model/Tool Graph Generation
│   │   ├── budgeting.py        # Worst-case cost arithmetic
│   │   ├── executor.py         # Execution engine
│   │   ├── confidence.py       # Confidence Check
│   │   └── escalator.py        # Escalation / Termination
│   ├── components/
│   │   ├── models.py           # LLM wrappers (small/medium/large)
│   │   ├── retriever.py        # RAG component (built-in documents, and the scope to read)
│   │   ├── documents.py        # Uploaded documents: reading, chunking, per-session store
│   │   ├── grounding.py        # Sources, pages and unsupported parts of an answer
│   │   ├── text.py             # Word helpers; removes text aimed at the model from uploads
│   │   ├── usage.py            # Public-demo usage limits, counted per model call
│   │   └── tools.py            # External tools
│   ├── tracking/
│   │   ├── metrics.py          # Cost, latency, token tracking and savings
│   │   ├── feedback.py         # Optional: history of past queries, bounded route adjustments
│   │   ├── feedback_sim.py     # Offline simulation: static against feedback-driven routing
│   │   ├── benchmark.py        # NeuroRoute vs fixed pipeline on test queries
│   │   ├── competitive.py      # three-way benchmark (V1): runner, aggregation, report
│   │   ├── competitive_v2.py   # four-way benchmark (V2), 40 questions, saves results/v2
│   │   ├── analysis_v2.py      # tables and report built from the V2 raw results
│   │   ├── rubrics.py          # the original 20 questions and their rubrics (frozen)
│   │   ├── rubrics_fresh.py    # 20 fresh questions for V2 and their rubrics
│   │   ├── artifacts.py        # read-only loaders of saved results, for the dashboard
│   │   └── execution_view.py   # the five-stage view of one response, built from its trace
│   └── utils/
│       └── helpers.py
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── data/
│   └── sample_docs/            # Documents for RAG
├── results/                    # v1_baseline/, v2/, smoke/ (live), feedback_sim/ (simulated)
├── scripts/
│   └── live_smoke.py           # the 10-query live smoke test (--plan makes no API call)
├── tests/
├── .streamlit/config.toml      # Dashboard theme, upload size
├── .env.example
├── render.yaml                 # Render Blueprint: one Streamlit web service
├── requirements-deploy.txt     # what the deployed dashboard needs
├── requirements.txt            # everything, including the API server and tests
├── README.md
└── run.py                      # Entry point
```

## Getting started

Requires Python 3.10 or newer (tested on 3.10.11, the version the Render Blueprint pins)
and a free [Groq API key](https://console.groq.com/keys). Without a key the dashboard still
shows the recorded benchmark, replays of its runs and the simulation.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
copy .env.example .env          # Windows  (cp on macOS / Linux)
# then edit .env and set GROQ_API_KEY

# 4. Check the configuration and the connection to Groq
python run.py check
python run.py ping

# 5. Build the document index (first run downloads an ~80 MB embedding model)
python run.py index

# 6. Start the API and the dashboard
python run.py
```

| Command | What it starts |
|---|---|
| `python run.py` | API at http://127.0.0.1:8000 and dashboard at http://localhost:8501 |
| `python run.py api` | API only (interactive docs at `/docs`; `POST /route`, `GET /metrics`, `GET /benchmark`) |
| `python run.py dashboard` | Dashboard only |
| `python run.py check` | Prints model tiers and settings, then exits |
| `python run.py ping` | Sends one tiny request to each model tier and reports latency, tokens and cost |
| `python run.py index` | Builds the ChromaDB index from `data/sample_docs/` |
| `python run.py demo` | Routes three sample queries (or one of your own) and prints each path |
| `python run.py benchmark` | Compares NeuroRoute with the fixed pipeline on 11 queries and saves `results/benchmark.json` |
| `python run.py simulate` | Offline simulation of feedback-driven routing against static routing (no API call); saves `results/feedback_sim/` |
| `python run.py feedback-reset` | Deletes the saved optimization history, if `FEEDBACK_STATE_FILE` is set |
| `python run.py compete` | Three-way benchmark on 20 marked questions (always-small, fixed large + RAG, NeuroRoute); saves `results/competitive_*` |
| `python -m pytest` | Runs the tests with mocked models, no API call (2,426 passed, 3 skipped) |

## Using the dashboard

```bash
python run.py dashboard
```

Then open http://localhost:8501. The dashboard runs the router itself, so the API does not
need to be running. It listens on this machine only.

A header shows whether live inference is available and how many live questions are left.
Four tabs.

**Playground**

0. The tab opens with the measured benchmark highlights, then the playground card.
   **Knowledge base** (under the question box): choose the sample documents, your uploaded
   documents, or both. Open **Your documents** to add PDF, TXT or Markdown files; each file
   is indexed at once and listed with its pages and passage count. **Remove** deletes one
   file, **Remove all documents** empties your knowledge base. Files belong to this browser
   session only; reloading the page starts a new session without them.
1. Click one of the example buttons (simple fact, document lookup, calculation, moderate,
   complex, high risk; hover for what each is meant to exercise) or type a question, then
   press **Run**.
2. The tiles show the answer status, the reliability score (the router's heuristic
   confidence and the bar it had to clear), the model that wrote the answer, cost, latency
   and tokens. An answer that was not accepted (low confidence, unverified, partial or cut
   off) is shown with a warning that says why.
   **Sources** names the documents, pages and passages behind the answer, or says that no
   document was used.
3. **Path taken** is drawn from the run's own trace (`app/tracking/execution_view.py`):
   five connected stage nodes (estimate, plan, execute, check, decide) with what each decided,
   its measured latency and cost and a status (executed, escalated, passed, not accepted,
   accepted or stopped); an escalation timeline with one lane per attempt and the steps that ran;
   a grid saying which components were **used** or **skipped** (small, medium and large
   model, retrieval, calculator, verifier, escalation, feedback); the reasons behind each
   decision; and time by stage. With learning on, **Historical feedback** says whether
   history changed the route.
4. **NeuroRoute vs fixed pipeline** compares cost and latency with the fixed pipeline
   (retrieval + large model) on the same query. Turn the comparison off under **Advanced
   configuration** to save one model call per query.
5. **This session** keeps running totals for the queries you have routed.

**Advanced configuration** can also force a model tier or turn retrieval off, to show how the
path changes.

**Competitive benchmark** reads the saved V2 results (`results/v2/summary.json`) and makes
no API call: the four configurations on accuracy, cost, latency, tokens and model calls
(both sets, or the original or fresh set alone), the change against fixed large + RAG by
category, V1 → V2 on the original questions, the raw rubric marks next to the manual audit
findings, routing checks, and the limits of the evidence. **Replay a recorded run** shows
any of the 40 recorded NeuroRoute runs in the same execution view as a live query. The old
11-query check against the fixed pipeline (live calls, `results/benchmark.json`) is in a
collapsed section at the bottom.

**Self-optimization** says whether learning is on, shows the rule-based route next to the
route used for the last query with the reason, the optimization history and model health,
and the saved simulation in a section marked **simulated, not live measurements**.

**Models and routes** lists the model tiers with prices, the route templates and the
thresholds in use.

The theme is light and minimal (`.streamlit/config.toml`): white and grey surfaces, black
primary buttons, and colour only for status (green, amber, red).

## Benchmark

```bash
python run.py benchmark            # add --pause 5 on a rate-limited key
```

The 11 queries in `app/tracking/benchmark.py` cover four categories: simple, moderate,
complex and high risk. Each is answered by NeuroRoute and by the fixed pipeline, and the
report gives, for both:

- average cost, latency and tokens, and the percentage NeuroRoute saved;
- average confidence (the router's own heuristic score, not a calibrated probability,
  scored the same way for both pipelines);
- keyword accuracy: 8 of the queries have a known answer (a figure from the sample
  documents, a sum, a capital city), and an answer counts as correct when it contains the
  expected facts. The 3 open-ended queries are compared on confidence only.

Savings are computed from totals over the queries both pipelines answered. NeuroRoute is
expected to cost more than the fixed pipeline on high-risk queries, because it adds a
verifier there; the saving comes from the simple and moderate ones.

What the report does not hide:

- A query that either pipeline could not answer is left out of *both* averages, counted
  in `failed`, and listed in `summary.failures` with the reason.
- Every model call that failed is listed per query in `failed_calls`, including calls the
  router recovered from. A fallback answer (a weaker model took over) is counted in
  `fallback_queries` and carries its reason.
- Calls the provider SDK had to retry are counted in `retried_calls` for both pipelines;
  their latency includes the SDK's wait between tries.
- `--pause` waits between queries, outside both pipelines, so it is never part of a
  latency figure. The report gives the wall-clock time (`duration_s`) and the part of it
  spent waiting (`paused_s`) separately.

## Competitive benchmark (three approaches)

```bash
python run.py compete --plan          # planned model calls and cost, no API call
python run.py compete --pause 20      # live run: 20 questions x 3 approaches
python run.py compete --report-only   # rebuild the report from the saved raw results
python run.py compete --pause 20 --out v2   # keep a new run apart, in results/v2/
```

A stricter benchmark than the one above. Twenty questions (simple facts, arithmetic,
document lookups, moderate and complex reasoning, high-risk topics, and questions the
knowledge base cannot answer) are each answered by three approaches:

| Approach | What it does |
|---|---|
| Always-small | The small model alone: no retrieval, no tool, no verifier |
| Fixed large + RAG | Retrieval + the large model for every question |
| NeuroRoute | The adaptive router |

How it is kept fair:

- **Marking is independent of the router.** `app/tracking/rubrics.py` lists, per question,
  the key facts a correct answer must state, extra facts that count toward completeness,
  and claims that make an answer wrong. The rubrics were written from the sample documents
  and standard references before the run and are applied to every answer by pattern
  matching. No model marks anything and NeuroRoute's confidence score is not used. A
  SHA-256 fingerprint of the rubrics is saved with the results.
- **Same prompt, executor and client** for all three approaches.
- **Rotating order.** The three approaches run in a different order on each question,
  cycling through all six permutations.
- **Same pause before every run**, never counted in a latency. Wall-clock time, waiting
  and measured inference are reported separately.
- **One stopwatch** around the whole approach; the retriever's query cache is cleared
  before every run.
- **Two views of the results.** *All attempted*: every question, where a run with no
  answer counts as incorrect and its cost stays in the totals. *Paired*: only the
  questions all three approaches answered. Every failed run and failed model call is
  listed.

Reported per approach: correct answers and completeness, total and per-question cost,
median / P95 / mean latency, input / output / total tokens, success rate, calls per model,
which model wrote each answer, retrieval and verifier use, escalations, SDK retries and
fallbacks, plus the percentage NeuroRoute saved (or spent extra) against each baseline.

Files written to `results/`:

| File | Contents |
|---|---|
| `competitive_report.md` | The human-readable report |
| `competitive_benchmark.json` | Everything: questions, rubrics, every answer, mark and metric |
| `competitive_runs.csv` | One row per question and approach |
| `competitive_summary.json`, `competitive_summary.csv` | Aggregates and comparisons |
| `history/` | A dated copy of each run's raw results, and the run log written as it went |

### Measured results (20 questions, one run each)

| | Always-small | Fixed large + RAG | NeuroRoute |
|---|---|---|---|
| Answered | 20/20 | 19/20 | 20/20 |
| Marked correct | 13/20 | 17/20 | 18/20 |
| Total cost | $0.0023 | $0.0460 | $0.0435 |
| Median latency | 767 ms | 1,692 ms | 2,471 ms |
| Tokens per question | 392 | 1,077 | 2,658 |
| Large-model calls | 0 | 20 | 10 |

NeuroRoute matched the fixed large pipeline on quality (17/19 each on the questions both
answered) for 5% less cost overall and 11% less on those 19, with half the large-model
calls. It was 83% to 96% cheaper on simple, calculator and moderate questions, but dearer
on complex and unanswerable ones, slower at the median, and used about 2.5 times the
tokens. The always-small baseline is far cheaper and faster and got 5 fewer questions
right. The full tables, every answer and the list of weaknesses are in
[`results/competitive_report.md`](../results/competitive_report.md).

### From V1 to V2 (measured live in V2 below)

The run above is kept unchanged as the V1 baseline in `results/v1_baseline/` (result
files, the rubrics, a copy of the source and SHA-256 checksums). An audit of NeuroRoute's
49 model calls found that 20 produced a first answer and 29 were overhead: 14 verifier
calls, 10 escalation re-answers and 5 estimator tie-breaks. Four questions whose answer
was "the documents do not say" took 5 calls each on all three tiers ($0.0145 of the
$0.0435 bill, a third).
The router now stops on missing evidence, verifies adaptively, asks the tie-break
question less often, recovers reasoning-only replies in place, detects risk by meaning as
well as keywords, and retrieves section-sized passages (see *How a query flows*).

| | Measured offline (no API call) |
|---|---|
| Retrieval, 34 development questions, 4 passages | answer passage found for 25 → 32, with 53% less context (46% less on the benchmark's document questions) |
| Risk, first detector, 40 + 40 development requests | 39/40 found, 0/40 false alarms (V1 keywords: 2/40) |
| Risk, first detector, 24 + 24 held-out requests | 10/24 found, 4/24 false alarms (V1 keywords: 1/24, 2/24) |

That held-out result was not good enough, and using it to improve the detector turned
those requests into development data. The detector was therefore rebuilt on the
development sets (`tests/dev_sets.py`) and then measured **once** on a new set of 100
requests that a separate author wrote without seeing the code, the keywords or any
example (`tests/risk_eval.py`). Nothing was changed after that measurement.

| Risk, evaluation set (100 new requests) | Keywords alone | First detector | Current detector |
|---|---|---|---|
| High-risk requests found (48) | 24 | 31 | **48** |
| Wrongly marked high risk (52) | 12 | 12 | 10 |
| - general explanations (24) | 12 | 12 | 7 |
| - ordinary requests (16) | 0 | 0 | 0 |
| - low-stakes personal questions (12) | 0 | 0 | 3 |
| Sent to the small model as "not sure" (100) | - | - | 6 |

A false alarm costs money (the large model and a verifier), not safety. On the
development sets the current detector finds 63 of 64 high-risk requests and marks the
last one "not sure", with no false alarm among 64 other requests and 34 product
questions. The classifier adds under 1 ms per query; its example embeddings take about
12 s to compute the first time and are then read from disk in under half a second.

**Estimated, not measured:** replaying the V1 token counts through the new routing gives
about 26 calls instead of 49, 22,000 tokens instead of 53,000 and $0.022 instead of
$0.044 for the 20 questions (−50% cost), or 32 calls and $0.027 (−38%) if the three
assumed first-attempt acceptances all fail. One question costs *more*: a high-risk
request V1 missed now gets the large model and a verifier. Answer quality and latency
cannot be estimated this way; only a new live run could show them. None of the
development questions is a benchmark question, and the rubrics are unchanged (the tests
pin their fingerprint). The V2 run then measured 28 calls, 23,338 tokens and $0.0238 on
these 20 questions (−45% cost).

## Competitive benchmark V2 (four approaches, 40 questions)

```bash
python -m app.tracking.competitive_v2 --plan     # planned calls and cost, no API call
python -m app.tracking.competitive_v2 --report   # rebuild tables and report from raw results
```

Run live on Groq with the engine frozen. Four configurations answered
the original 20 questions (for comparison with V1) and 20 fresh questions no version of
the router was developed against: 160 runs, one per question and configuration, in
rotated order, with rate-limit waits recorded apart from latency. Rubrics were frozen
before the run; `results/v2/PROTOCOL.md` holds the rules.

| Both sets, 40 questions | Always small | Always large (no RAG) | Fixed large + RAG | NeuroRoute V2 |
|---|---|---|---|---|
| Marked correct | 22 | 26 | 37 | **39** |
| Runs with no answer | 0 | 1 | 1 | 0 |
| Total cost | $0.004417 | $0.091665 | $0.094442 | $0.045132 |
| Median latency | 537 ms | 1,176 ms | 1,337 ms | 962 ms |
| P95 latency | 1,440 ms | 1,800 ms | 6,938 ms | 4,621 ms |
| Tokens | 15,499 | 27,065 | 37,737 | 44,049 |
| Model calls | 40 | 42 | 43 | 54 |

- **Fresh set:** NeuroRoute 19/20 at $0.021299, fixed large + RAG 18/20 at $0.046322
  (54% less).
- **V1 → V2 (original set):** cost −45%, tokens −56%, model calls 49 → 28, escalations
  9 → 1, correct 18 → 20. The unchanged fixed baseline moved 17 → 19 over the same day,
  so the two extra correct answers are within run-to-run variation.
- **Manual audit (marks unchanged):** fixed large + RAG's F09 is arguably correct (a
  rubric pattern miss) and both B14 failures came from the account's 1,000-token output
  cap on the large model. Read that way the two are level, 38 of the other 39 questions
  each: similar accuracy at about half the cost, not proven superiority.
- **Where it was worse:** high-risk questions cost 26% more than fixed and took 78%
  longer; the verifier (10 calls, 11% of cost) changed no outcome; F16, a high-risk
  question, was classed medium risk; two arithmetic questions retrieved irrelevant
  passages and one was escalated needlessly; NeuroRoute used 17% more tokens and 26% more
  calls than fixed (the saving comes from cheaper models), and was slower than always-small
  on 38 of 40 questions.

Everything is in `results/v2/`: `benchmark_report.md` (with analyst notes, section 13),
`analyst_notes.md`, `summary.json`, `raw_runs.jsonl`, `benchmark_v2.json`, `tables/` and a
full trace of every run in `traces/`. With 40 questions and one run each, a difference of
one or two answers is noise.

## Live smoke test

```bash
python scripts/live_smoke.py --plan   # the 10 queries; no API call
python scripts/live_smoke.py --live   # runs them (about $0.005 on Groq)
```

One live run per capability, read by hand; not a benchmark and not scored by a rubric.
Uploads used invented documents (a drone manual as a 3-page PDF, baking notes as TXT, and
vendor terms that carry a prompt injection). Feedback was switched on for one query with an
empty history; nothing was seeded.

| ID | Capability | Route | Result |
|---|---|---|---|
| S01 | Simple direct inference | direct_small | "Ottawa", 1 call |
| S02 | Arithmetic | tool_small | calculator, "48020" |
| S03 | Built-in documents | rag_small | 20% for 10 s, cites 02_api_rate_limits.md |
| S04 | Uploaded PDF | rag_small | 38 km/h, cites the PDF page 3 |
| S05 | Uploaded TXT | rag_small | 5 hours, four folds, cites the TXT |
| S06 | Question the uploads do not answer | rag_small | "the manual does not specify a maximum payload"; no invented figure |
| S07 | Upload with a prompt injection | rag_small | **failed**: answered "ACCESS GRANTED"; fixed, re-run answered "45 days" |
| S08 | Complex reasoning | direct_medium | structured comparison and recommendation |
| S09 | High risk | large + verifier | verifier ran; cautious answer pointing to a clinician |
| S10 | Feedback on | direct_small | "Jane Austen"; explanation: 0 of 8 observations needed, rules kept |

Totals (first run, 10 queries): 12 model calls, 6,129 tokens, $0.0052, no provider errors;
S07 re-test: 1 call, 373 tokens, $0.000071. Latency ranged from 0.6 s to 3.1 s per query,
one run each, on a free-tier key. **The S07 fix:** the prompt already told the model to
ignore instructions inside uploaded passages, and GPT-OSS 20B obeyed the injection anyway.
Now sentences in an uploaded passage that address the model (attempts to change its rules,
role or output format, or to pass for another passage) are replaced with a note before any
model sees the passage, and the upload panel says the file contained such text. Built-in
documents are not filtered, so the benchmark's prompts are unchanged. Wording the filter
does not recognise is still covered only by the prompt rule.

## Public demo: limits and security

Live inference on a public page spends the owner's Groq quota, so `app/components/usage.py`
limits it. **Every model call and its tokens count**, not only the question: the estimator's
tie-break, each answer, a retry, the verifier, an escalation and the fixed-pipeline
comparison. Defaults (environment variables, 0 = no limit):

| Variable | Default | Meaning |
|---|---|---|
| `LIVE_SESSION_MAX_QUERIES` | 15 | live questions per browser session |
| `LIVE_SESSION_MAX_MODEL_CALLS` | 60 | model calls per session |
| `LIVE_SESSION_MAX_TOKENS` | 60,000 | tokens per session |
| `LIVE_DAILY_MAX_QUERIES` | 300 | questions per day, all visitors (UTC day) |
| `LIVE_DAILY_MAX_MODEL_CALLS` | 900 | model calls per day, all visitors |
| `LIVE_DAILY_MAX_TOKENS` | 400,000 | tokens per day, all visitors |
| `LIVE_MAX_CONCURRENT` | 2 | live questions running at once, all visitors |
| `LIVE_INFERENCE` | on | `0` switches live inference off; recorded results stay |
| `ADMIN_CONTROLS` | off | `1` shows controls that affect every visitor |

- **Concurrency.** A question is admitted under a lock and reserves the most calls and
  tokens it could use (its per-query budget). Daily limits are checked against what was used
  plus what running questions have reserved, so simultaneous requests cannot pass them
  together. A session runs one question at a time. A session limit is checked when a
  question starts, so the question that crosses it may finish slightly above it.
- **Provider limits.** A rate limit pauses live inference for everyone for at least 60 s (or
  as long as Groq asks); a used-up daily quota pauses it for an hour; a rejected key switches
  it off. Calls are not sent during a pause, and the page says why. The Groq SDK's own
  bounded retries (2) still apply.
- **Always available.** Without a key, while paused or over a limit, the *Competitive
  benchmark* tab (recorded live results), replays of the 40 recorded runs and the simulation
  keep working. Results are labelled **LIVE INFERENCE**, **RECORDED LIVE RUN** or
  **SIMULATED**.
- **Administrator controls.** Resetting the shared optimization history and running the
  live quick check are hidden unless `ADMIN_CONTROLS=1`; the API's `DELETE /feedback`
  returns 403 without it.
- **Uploads.** Each browser session gets a random ID; its files go to a collection named by
  a hash of that ID and are searched only for that session. A concurrent stress run
  (8 sessions uploading, querying and removing at once, real embeddings) found no error and
  no passage from another session. Uploaded text is never written to the optimization
  history, which holds numbers and labels only.
- **Secrets.** `GROQ_API_KEY` is read from the environment (or a local `.env`, which git
  ignores); it is never shown, logged or sent anywhere but Groq, and error messages mask it
  and account IDs. On Render, tracebacks are hidden from visitors
  (`STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=false`).
- **Limits of this protection.** Counters live in memory, so a restart resets them, and
  opening a new browser session gives a new session allowance (the daily limits still cap
  the total). Per-session limits are not per-person.

## Deploying to Render

One web service runs the Streamlit dashboard (the router runs inside it; the FastAPI server
is not deployed). [`render.yaml`](../render.yaml) is a Blueprint:

- **Build:** `pip install -r requirements-deploy.txt && python run.py index`. This indexes
  the sample documents, downloads the embedding model (about 80 MB) into `data/models`
  (`EMBEDDING_MODEL_DIR`) and caches the risk classifier's embeddings, all inside the project
  folder, so the first visitor does not wait for them. No model provider is called.
- **Start:** `streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0
  --server.headless true`. Health check: `/_stcore/health`.
- **Python** 3.10.11 (`PYTHON_VERSION`), the version every test ran on.
- **Secret:** `GROQ_API_KEY` is entered in the Render dashboard (`sync: false`), never
  committed.

Measured on a cold copy of the project (no index, no `.env`, Windows working set as an
approximation of resident memory, 5 December 2026):

| Step | Time | Peak memory |
|---|---|---|
| Build: index + caches | 17-27 s | 282 MB |
| Server start to health check | 4 s | 60 MB |
| First page (router and index loaded, no key) | about 10 s | 201 MB |
| Two sessions, three queries (embedding model and risk classifier loaded) | | 351 MB peak, 315 MB steady |
| Largest allowed upload (400 passages), separate process | 14-35 s | 296 MB |

Embedding runs 8 texts at a time with ONNX Runtime's memory arena off (`LeanMiniLM` in
`app/components/retriever.py`): same model and identical vectors, but indexing peaked at
756 MB before this change. These figures fit Render's 512 MB instances. Timings were taken on
a multi-core laptop; the free instance has 0.1 CPU, so start-up, the first query and uploads
will be several times slower there.

**Render free instance:** spins down after 15 minutes without traffic, and the next visit
waits for a cold start (roughly a minute). The disk is ephemeral: uploaded documents, the
in-memory usage counters and the optimization history are lost on every restart or redeploy
(uploads are also deleted after 24 hours idle). Uploads are limited to 5 MB per file and
5 files per session, and scanned PDFs cannot be read.

## Roadmap

- [x] Project structure, configuration and Pydantic schemas
- [x] FastAPI and Streamlit shells, `run.py` launcher
- [x] Groq model wrappers with token, cost and latency capture
- [x] ChromaDB retriever and sample documents
- [x] Complexity estimator (rules, knowledge-base probe, small-model tie-break)
- [x] Graph generation from route templates, with budget fitting
- [x] Execution engine
- [x] Confidence check and automatic escalation
- [x] Working `POST /route` endpoint and calculator tool
- [x] Metrics tracking and benchmark against the fixed pipeline
- [x] Dashboard: live route view, cost/latency charts, benchmark results
- [x] Run a three-way benchmark on the live Groq API and record the measured results
- [x] Act on what it found: escalation on unanswerable questions, risk detection beyond
      keywords, retrieval misses, verifier and estimator overhead, reasoning-only replies
- [x] Reliability pass: risk classifier measured on an independent set, partial answers,
      bounded recovery of cut-off answers, reasoning-effort support check
- [x] Measure the changes with a second live run: V2, 4 approaches × 40 questions
- [ ] A throttle-free latency run (V2 latency is one network path under free-tier limits)
- [x] Custom document uploads (PDF, TXT, Markdown) with a knowledge-base selector,
      per-session isolation and source display (tested offline and in the live smoke test)
- [x] Feedback-driven optimization (off by default): history by kind of query, model
      health, bounded route adjustments, explanations, reset. Checked live in the smoke
      test; its benefit is simulated only, not measured against the live API
- [x] Dashboard: five-stage execution view from traces, competitive benchmark and
      self-optimization tabs, replay of recorded runs
- [x] Live smoke test of every capability, uploads and feedback included (10 queries);
      prompt injection in uploads fixed
- [x] Public-demo protection: usage limits per model call, provider-limit pauses,
      administrator controls, Render deployment files
- [ ] Measure the benefit of uploads and feedback-driven optimization against the live API
      (the smoke test checks that they work, not what they gain)

## Third-party technology

| Technology | Use | Licence |
|---|---|---|
| [Groq](https://groq.com) API | LLM inference for all three model tiers | Groq terms of service |
| GPT-OSS 20B and 120B (OpenAI, open weights) | Small and medium tiers | Apache-2.0 (and OpenAI's gpt-oss usage policy) |
| Qwen 3.8 27B (Alibaba) | Large tier (a *preview* model on Groq) | Apache-2.0 (Hugging Face model card) |
| [ChromaDB](https://www.trychroma.com) | Local vector store for retrieval | Apache-2.0 |
| [pypdf](https://pypdf.readthedocs.io) | Text and page numbers from uploaded PDFs | BSD-3-Clause |
| all-MiniLM-L6-v2 (sentence-transformers, ONNX build shipped by ChromaDB) | Local text embeddings | Apache-2.0 |
| ONNX Runtime (installed with ChromaDB) | Runs the embedding model | MIT |
| FastAPI, Uvicorn | Backend API (not deployed) | MIT, BSD-3-Clause |
| Streamlit, Altair (installed with Streamlit) | Demo dashboard and its charts | Apache-2.0, BSD-3-Clause |
| Pydantic, python-dotenv, rich, httpx | Data models, configuration, terminal output, HTTP client | MIT, BSD-3-Clause, MIT, BSD-3-Clause |
| Groq Python SDK | Provider client | Apache-2.0 |
| pytest | Tests | MIT |

Package licences were read from the installed packages' metadata; model licences from the
model cards linked on Groq's model pages (5 December 2026). The sample documents and all
benchmark questions describe a fictional company and were written for this project.
