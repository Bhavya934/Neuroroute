# NeuroRoute

**A self-optimizing AI inference architecture.** A personal project.

**Live demo:** [neuroroute-ex92.onrender.com](https://neuroroute-ex92.onrender.com)
(free hosting, so the first visit after a quiet spell can take up to a minute to load)

Most AI systems send every request down the same fixed path, so a simple question wastes a
large model and a hard one gets no extra help. NeuroRoute builds a **new pathway for every
query**: the cheapest mix of models, retrieval, tools and verification that still clears a
confidence bar, escalating to a stronger route only when needed.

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
| Marked correct (rubric) | 22 / 40 | 26 / 40 | 37 / 40 | **39 / 40** |
| Total cost | $0.0044 | $0.0917 | $0.0944 | **$0.0451** |
| Median latency | 537 ms | 1,176 ms | 1,337 ms | **962 ms** |
| Tokens | 15,499 | 27,065 | 37,737 | 44,049 |
| Model calls | 40 | 42 | 43 | 54 |

Against retrieval + the large model on every question, NeuroRoute reached **comparable answer
quality at about half the cost** (52% lower) and 28% lower median latency. That is not
proof of higher accuracy: with 40 questions, one or two answers is noise. The saving comes
from sending most questions to cheaper models, so NeuroRoute used more tokens and model calls.

## Features

- Streamlit dashboard: playground, a five-stage execution view of each answer, the benchmark,
  and replays of every recorded run
- Upload your own PDF, TXT or Markdown files, kept separate for each browser session, with
  sources and page numbers under each answer
- Optional feedback-driven optimization (off by default), with bounded route changes;
  its benefit has only been **simulated**, not measured live
- Public-demo protection: usage limits per session and per day, pauses on provider limits,
  and removal of text in uploaded files that tries to give the model instructions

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

Tests use mocked models and make no API call: `python -m pytest` (828 passed, 3 skipped).

## Tech stack

Python · Groq · ChromaDB · Streamlit · FastAPI · Pydantic · pypdf

## Limitations

- Text only. The benchmark is small, single-run and marked by rubrics written for this project.
- The reliability score is a routing heuristic, not proof that an answer is correct.
- The large model is a preview model on Groq; free-tier rate limits can pause live use.

## More

- [Technical details](docs/TECHNICAL.md): every stage, budgets, uploads, self-optimization,
  benchmark methodology, security and deployment
- [`results/`](results/): raw benchmark results, traces and the simulation

Licensed under the [MIT License](LICENSE).
