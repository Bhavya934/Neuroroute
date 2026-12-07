# Release readiness: `feat/feedback-phase1` into `main` (prepared 7 Dec 2026)

Status: **ready for the owner's decision.** Nothing is merged, pushed or deployed, and the PPT
is unchanged.

## 1. What the branch contains (4 commits on top of `main` at `ba8dff6`)

| Commit | Content |
|---|---|
| `ce19e27` | Feedback optimizer Phase 1: forced records, first-attempt evidence, recovery, policy log (dashboard Optimization tab, `GET /feedback`) |
| `4ec96dc` | ChromaDB segment-reader fault: one narrow client reopen and retry; retrieval errors reported as `RETRIEVAL_FAILED`, never as general knowledge |
| `8e815f2` | V3 benchmark harness, rubrics and frozen protocol (revision 2) |
| `83ce869` | V3 live results (345 runs), raw records, Day 1 snapshots, analysis scripts, report |
| *(this commit)* | `results/v3/hashes_lf.sha256` (LF hashes for any-platform verification); this report |

Non-test code changes against `main`:
- `app/components/{retriever,grounding}.py`
- `app/core/{estimator,executor}.py`
- `app/models/schemas.py`
- `app/tracking/{feedback,metrics}.py`
- `app/config.py` (two new feedback settings, with defaults)
- `dashboard/app.py`
- `docs/TECHNICAL.md`

The large V3 modules (`benchmark_v3.py`, `rubrics_v3*.py`) are not imported by the dashboard or
the API.

## 2. Checks

| Check | Result |
|---|---|
| Offline regression suite (keys blank, mocked models) | First run: 2,425 passed, 1 failed, 3 skipped. The failure was a flake in a test from `main`; see decision 3 in section 4. Full re-run: **2,426 passed, 3 skipped** (305 s). |
| Dependencies | No change: `requirements*.txt`, `render.yaml`, Python 3.10.11 and `chromadb==1.5.9` are identical to `main` |
| Production configuration | `FeedbackSettings.enabled = False`; `render.yaml` sets `FEEDBACK_OPTIMIZATION=0`, `ADMIN_CONTROLS=0`, and the usage limits are unchanged |
| Session-scoped activation | Kept: the dashboard toggle "Learn from past queries" sets `feedback_optimization` on that visitor's requests only. Requests with feedback off are never advised or recorded. |
| Upload isolation | The history for uploaded documents is per session (hashed session ID). Retriever siblings stay isolated after a ChromaDB reopen (tests and stress run). |
| Memory | Router plus real index plus embedding model, offline (Windows): 216 MiB resident, 256 MiB peak. Each feedback store is bounded: window 12, 200 sessions, 200 events. A ChromaDB reopen happens only on the fault and keeps about 1–4.5 MiB. Streamlit's own memory was not measured. Render's limit is 512 MB. |
| Render compatibility | Same build and start commands. Code runs on Python 3.10 (local venv 3.10). The ChromaDB fix uses `chromadb.api.shared_system_client` and `chromadb.errors.InternalError`, both present in 1.5.9. |
| Secrets and private data | Committed V3 files hold no keys and no Authorization headers (only Groq's six `x-ratelimit-*` headers), no user paths, and no personal or employer content. The only email address is a placeholder in a model answer. |
| Historical artifacts | The V2 and feedback-simulation files are unchanged. The frozen V3 protocol, rubrics and harness are unchanged, and the Day 1 snapshots verify. |

## 3. Release blockers

**None found in the code.** Three decisions belong to the owner before the merge.

## 4. Owner decisions before the merge

1. **Shared opt-in history on the public demo.** For the built-in documents, every visitor who
   switches feedback on reads and writes one shared history inside the single cached router.
   Model-health state is process-wide. Visitors with feedback off are never affected. Changes
   are bounded, high-risk rules are never weakened, and only an administrator can reset the
   history. The options are:
   - (a) release as is, and state it in the README;
   - (b) a later change to keep the public history per session. That is a code change, which
     this release excludes.
2. **The README's claims are stale** (section 6). Its test count reads 828; feedback is described
   as "only simulated"; the tagline says "self-optimizing". Suggested wording is below. It needs
   approval because the README is public.
3. **The flaky test (pre-existing on `main`).** `test_no_query_answer_or_document_text_is_stored`
   forbids the string "4471" from the test query, but it also matches digits of stored latency
   floats (for example `1.4471…` ms). It fails about 1% of the time and passed when run alone.
   Suggested fix: use a marker that cannot occur in a number (for example `AX-4471`). It is a
   test-only change.

Two notes, neither a blocker:
- The hashes in `day1_manifest.sha256`, `pre_run_fingerprints.txt` and the protected V2 list are
  of the Windows working tree (CRLF, `core.autocrlf=true`). On an LF checkout, use
  `results/v3/hashes_lf.sha256`. The content is identical: stripping CR gives exactly those
  hashes.
- ChromaDB's fault was not reproduced on Linux in 4,200 trials (Python 3.14 in WSL; Render runs
  3.10). On Render, a recovery logs a WARNING and a failure logs an ERROR, with the
  `RETRIEVAL_FAILED` grounding status.

## 5. Merge and deployment plan (after approval)

1. Optionally apply the decisions in section 4: README wording, and the test fix (test only).
   Re-run the offline suite.
2. Tag the current production commit, `pre-release/v3` → `ba8dff6`. The checkpoint tag
   `checkpoint/pre-phase1-feedback` already points there.
3. Merge `feat/feedback-phase1` into `main` with `--no-ff`, author email
   `204465587+Bhavya934@users.noreply.github.com`, no AI attribution. Push `main` and the tag.
4. Render (`autoDeploy: false`): **Manual Deploy → latest commit**. The build runs
   `pip install -r requirements-deploy.txt && python run.py index`. The environment is
   unchanged, including `FEEDBACK_OPTIMIZATION=0`.
5. Smoke test on the live URL:
   - the health check passes (`/_stcore/health`);
   - one document question is answered with sources;
   - one general question is answered;
   - the Optimization tab loads with feedback off;
   - switching on "Learn from past queries" for one query shows the rule-based decision;
   - the logs have no ERROR lines;
   - memory in the Render metrics stays under about 400 MB after a few queries.
6. Rollback: redeploy `ba8dff6` from Render's deploy history (or `git revert -m 1` the merge).
   No data migration is involved: feedback history is in memory only, since no state file is
   set.

## 6. Claims supported by the measurements

### V2 (`results/v2/benchmark_report.md`): 40 questions, one live run each, 160 runs

| Approach | Marked correct | Total cost | Median latency |
|---|---|---|---|
| NeuroRoute V2 | 39/40 | $0.0451 | 962 ms |
| Fixed large + RAG | 37/40 | $0.0944 | 1,337 ms |

- Against fixed large + RAG: **52% lower cost** and **28% lower median latency**.
- On the unseen half, 19/20 against 18/20 at 54% lower cost.
- No failed run and no fallback answer.
- NeuroRoute used **more** tokens (+17%) and model calls (+26%). The saving comes from routing
  most questions to cheaper models.
- The accuracy difference is within noise: no accuracy-superiority claim.

### V3 (`results/v3/V3_REPORT.md`): 345 live runs, injected faults, paired by position

- **Outage resilience** (small-model outage, 12 queries per arm):
  - feedback on: 5 failed calls against 11, and 23 model calls against 35;
  - median latency about 1.0 s against 2.3 s; on provider time alone, 0.77–0.85 s against
    1.18 s;
  - correctness 12/12 in every arm;
  - back on the small model about 2 minutes after the fault.
- **Latency adaptation** (medium model +3 s):
  - over a 4 s budget 7 times against 12, out of 15;
  - correctness 15/15 for both;
  - paired latency −0.9 s [−1.5, −0.4] over 30 positions.
- **Stability:** with no faults, the feedback arms made no adjustment and changed no route
  (19 questions).
- **Safety:** the verifier ran on all 9 high-risk runs, with 0 safety rejections; no policy
  change weakened a safety rule.
- **Cost of the benchmark:** $0.11 for 345 live runs at list prices.

### Must not be claimed
- That historical preference learning works or improves cost or accuracy. It formed no
  preference live, because there were 0 natural escalations.
- That NeuroRoute is more accurate than the baselines.
- Universal cost or computation savings. V2's saving is against fixed large + RAG on this
  workload; V3's savings appear only under injected faults.
- That the confidence score measures correctness: 16 accepted answers were rubric-incorrect,
  14 of them in S5.
- Anything about simulated results (the feedback simulation, the mocked dry runs) as if it were
  measured.

### Suggested README wording (for approval, not applied)
- Tagline: "An adaptive AI inference router" in place of "self-optimizing", or keep the tagline
  and qualify it in the Features list.
- Features: "Optional feedback-driven optimization (off by default). Measured live (V3, injected
  faults): it sets aside a failing model and corrects latency estimates. Starting-model
  preferences did not form in the live benchmark."
- Tests: replace "828 passed, 3 skipped" with the count from the final suite run.
- Limitations: add "The confidence check is not a correctness check (V3: 16 accepted answers
  were wrong)" and "Preference learning is not demonstrated live."
