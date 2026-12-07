# NeuroRoute

**A self-optimizing AI inference architecture.**

**Live demo:** [neuroroute-ex92.onrender.com](https://neuroroute-ex92.onrender.com)
(free hosting, so the first visit after a period of inactivity can take up to a minute to load)

Most AI systems send every request down the same fixed path, so simple queries consume
unnecessary inference resources and complex queries may receive insufficient reasoning or
verification. NeuroRoute builds a **new pathway for every query**: a cost-aware combination of
models, retrieval, tools and verification that meets a reliability threshold, escalating to a
stronger route only when needed.

## How it works

```mermaid
flowchart LR
    Q[Query] --> E[1. Estimate<br/>complexity and risk]
    E --> P[2. Plan<br/>route graph]
    P --> X[3. Execute<br/>models, retrieval, tools]
    X --> C{4. Check<br/>confidence}
    C -- passes --> A[5. Accept]
    C -- below bar --> S[5. Escalate]
    S -- within budget --> P
    S -- budget or attempts used --> F[5. Stop with best answer, labelled]
```

- **Three model tiers** on Groq (GPT-OSS 20B, GPT-OSS 120B, Qwen 3.8 27B), a local retriever
  (ChromaDB), a calculator and a verifier model.
- **Budgets** for cost, latency and tokens on every query; cost is checked before every call.
- **Every step is traced** with its tokens, cost and latency.

## Results

A live benchmark on Groq: four configurations, the same 40 questions, one run each.

| | Always small | Always large | Fixed large + RAG | **NeuroRoute** |
|---|---:|---:|---:|---:|
| Rubric-based correctness | 22 / 40 | 26 / 40 | 37 / 40 | **39 / 40** |
| Total cost | $0.0044 | $0.0917 | $0.0944 | **$0.0451** |
| Median latency | 537 ms | 1,176 ms | 1,337 ms | **962 ms** |
| Tokens | 15,499 | 27,065 | 37,737 | 44,049 |
| Model calls | 40 | 42 | 43 | 54 |

Against retrieval + the large model on every question, NeuroRoute reached **comparable answer
quality at about half the cost** (52% lower) and 28% lower median latency. That is not
proof of higher accuracy: 40 questions, run once each, are too few to establish a
statistically significant accuracy improvement. The saving comes
from sending most questions to cheaper models, so NeuroRoute used more tokens and model calls.

### Self-optimization under faults (V3, measured live)

345 live runs on Groq (6-7 Dec 2026), covering stable conditions, controlled fault injection
and preference-learning experiments: the same questions at the same positions with
feedback-driven optimization off and on. Small samples (12-30 paired
queries per comparison); full report in [`results/v3/V3_REPORT.md`](results/v3/V3_REPORT.md).

| Injected fault | Feedback off | Feedback on |
|---|---:|---:|
| Small-model outage (12 queries): failed model calls | 11 | **5** |
| Same: model calls / median latency | 35 / 2.3 s | **23 / 1.0 s** |
| Same: rubric-based correctness | 12 / 12 | 12 / 12 |
| Medium-model slowdown (+3 s, 15 queries): over a 4 s budget | 12 | **7** |
| Same: rubric-based correctness | 15 / 15 | 15 / 15 |
| No fault (19 questions): routes changed | - | 0 |

These results demonstrate **operational** self-optimization: the router set aside a failing
model, returned to it about 2 minutes after the fault cleared, and corrected its latency
estimates. It reacts with a delay (the latency correction started 8 queries into the
slowdown), and recovery introduced temporary additional inference costs (the first 6 queries
after the outage still used the medium model). **Learning a better starting model from history
is not demonstrated:** preferences are learned from quality-driven escalations, and none
occurred in the live run (every V3 escalation was caused by the injected outage).

## Features

- Streamlit dashboard: playground, a five-stage execution view of each answer, the benchmark,
  and replays of every recorded run
- Upload your own PDF, TXT or Markdown files, kept separate for each browser session, with
  sources and page numbers under each answer
- Optional feedback-driven optimization (off by default), with bounded route changes:
  model-health adaptation, recovery and latency-driven routing measured live (V3);
  starting-model preferences not yet demonstrated live
- Public-demo protection: usage limits per session and per day, pauses on provider limits,
  and filtering of recognized prompt-injection patterns in uploaded documents

## Quick start

Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/keys). Without a key
the dashboard still shows the recorded benchmark and replays.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS / Linux: cp; then set GROQ_API_KEY
python run.py index               # build the document index
python run.py dashboard           # http://localhost:8501
```

Tests use mocked models and make no API calls: `python -m pytest` (2,426 passed, 3 skipped).
The collected suite includes about 686 product test cases and 1,743 benchmark-grader checks.

## Tech stack

Python · Groq · ChromaDB · Streamlit · FastAPI · Pydantic · pypdf

## Limitations

- Currently supports text-based inference only. The benchmarks are small and marked by rubrics written for this project; V2 is
  single-run, and V3's comparisons cover 12-30 paired queries each.
- The reliability score is a routing heuristic, not proof that an answer is correct: in V3,
  16 answers it accepted were marked wrong.
- Historical preference learning is unproven live (V3 formed no preference).
- On the public demo, visitors who switch **Learn from past queries** on share one
  optimization history for the sample documents (and model health); it is off by default and
  visitors who leave it off are unaffected.
- The large model is a preview model on Groq; free-tier rate limits can pause live use.

## Documentation

- [Technical details](docs/TECHNICAL.md): every stage, budgets, uploads, self-optimization,
  benchmark methodology, security and deployment
- [`results/`](results/): raw benchmark results, traces and the simulation

Licensed under the [MIT License](LICENSE).
