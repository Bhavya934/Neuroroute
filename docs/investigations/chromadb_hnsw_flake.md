# Intermittent ChromaDB error in `tests/test_documents.py` (investigated 6 Dec 2026)

**Symptom.** About 1 full-suite run in 8 has one failure in `tests/test_documents.py`. The failing
test varies (seen: `test_a_session_never_sees_another_sessions_documents`,
`test_removing_uploads_never_touches_the_built_in_documents`,
`test_the_default_scope_reads_only_the_built_in_documents`,
`test_the_combined_scope_reads_both_and_keeps_the_cut_off`). The error is always:

    chromadb.errors.InternalError: Error executing plan: Internal error:
    Error creating hnsw segment reader: Nothing found on disk

**Measured.** `tests/test_documents.py` + `tests/test_retriever.py`: 2 of 25 and 4 of 31 repeated
runs had a failure. The test was not changed or suppressed.

**Cause (library, not NeuroRoute code).** A 40-line script with only `chromadb` 1.5.9 (the
version pinned in `requirements.txt` and `requirements-deploy.txt`) reproduces it:
one `PersistentClient`; collection A created, 5 vectors added, queried; collection B created,
8 vectors added, queried; then A queried again. The last query fails in about 1-2% of trials
(4/300, 6/300, 3/150, 2/168; also when B is deleted first: 1/150). It never failed on the first
query of a collection or on B. The pattern is the app's: the built-in collection and a
session's upload collection share one client (`Retriever.sibling`).

- Retrying in the same process does not help (0 of 17 failures recovered by an immediate retry or 5 retries over 2.5 s), nor
  does a new `PersistentClient` object (Chroma caches one system per path).
- A **fresh process** reads the same collection correctly (2 of 2): the data on disk is intact;
  the in-process segment state is what breaks, and it stays broken until the process restarts.
- `SharedSystemClient.clear_system_cache()` followed by a new client recovered it in-process
  (3 of 3).
- A smaller HNSW `sync_threshold`/`batch_size` (2) did not help (7/300).

**Could it affect the deployed app?** Yes, plausibly, though it was reproduced only on Windows
here (Render runs Linux; untested there). Each new upload collection is a chance (about 1-2% per
event in the script) that the built-in collection becomes unreadable for that process until it
restarts. Retrieval errors are caught (`GraphExecutor._run_retrieval`, the estimator's probe and
the escalator's wide search), so requests do not crash: they silently lose their passages and
are answered without document context, for every user, until the process restarts (Render's
free instance restarts when idle, which limits the duration). The session's own upload
collection could be affected the same way.

**Options (none applied; owner's decision):**
1. In `Retriever`, on this specific `InternalError`, call
   `SharedSystemClient.clear_system_cache()`, reopen the client and retry once (recovered 3/3
   in the script). Small, local change; needs a test with the repro pattern.
2. Keep upload collections in a separate database directory (own client), so the built-in
   collection never shares a client with collections that are created and deleted.
3. Try a newer chromadb release in a branch and rerun the repro script and the test loop.
4. Report it upstream with the script.

## Addendum: full-suite runs on 6 Dec 2026 (after the V3 files were added)

Two consecutive full offline runs (2,015 tests, keys blank) both had failures, more than the
earlier "about 1 run in 8":

- Run 1: 10 failed, 2,002 passed. All in `tests/test_upload_routing.py` and all on the same
  module-scoped retriever. Every one is a retrieval that silently returned no passages,
  including a question about the built-in documents. The app catches retrieval errors, so the
  Chroma message is not in the log. This is consistent with the fault above, not proven to be it.
- Run 2: 2 failed, 2,010 passed (`test_documents.py::test_the_default_scope_reads_only_the_built_in_documents`,
  `test_upload_routing.py::test_built_in_passages_are_formatted_exactly_as_before`). Both show
  the exact error `Error creating hnsw segment reader: Nothing found on disk`.
- `tests/test_upload_routing.py` alone: 39/39 passed in 3 of 3 runs. With
  `tests/test_benchmark_v3.py` run first: 52/52 in 2 of 2. The V3 tests create no Chroma collection.

Run 1 shows the deployment risk in practice: once the reader breaks, every later retrieval in
that process returns nothing and answers quietly fall back to general knowledge. No test was
changed, skipped or suppressed.

## Fix options measured (6 Dec 2026, `chromadb_fix_options.py`, Windows, chromadb 1.5.9)

600 trials of the app's pattern (built-in collection, then a session collection, then the
built-in one again), raw output in `results/v3/chromadb_fix_options_windows.json`:

| | Result |
|---|---|
| Today's design | 7 of 600 trials broke the built-in collection (1.2%) |
| Option 1: on this error, `SharedSystemClient.clear_system_cache()`, new client, reopen, retry once | 7 of 7 recovered (longest 0.07 s); the other session's already-open collection handle still worked 7 of 7; reopening it worked 7 of 7 |
| Option 2: built-in documents in their own database directory and client | built-in collection never broke (0 of 600), but one session's collection broke after another session's was created 6 of 600 times: sessions stay exposed |
| Option 3: newer chromadb | not possible: 1.5.9 is the newest release on PyPI (checked 6 Dec 2026) |
| Memory | a client adds about 23 MiB to a fresh process, a second client about 10 MiB more |

Linux (Render runs Linux): see "Linux reproduction" below (not reproduced in 3,600 trials).

**Recommendation: option 1, kept narrow, plus making the failure visible.**
- In `Retriever`, catch only `chromadb.errors.InternalError` whose message contains
  "hnsw segment reader"; log it at WARNING with the collection name; clear Chroma's system
  cache, reset this retriever's client, collection and keyword index, and retry the read
  **once**. If the retry fails, raise: nothing is swallowed.
- Siblings (session collections) get their client through the parent at call time, so after a
  recovery every collection uses the same new client (today a sibling keeps the client object
  it was created with).
- The app today turns a retrieval exception into "0 passages" (executor) or "could not check"
  (estimator probe), and the answer is labelled general knowledge. After the retry fails, the
  response should say that the documents could not be searched (a distinct status and an
  ERROR log), never "no relevant documents".
- Why option 1: it is the only option that protects both the built-in documents and every
  session; it adds no steady memory (a transient second client, about 10 MiB, until old
  handles are dropped, well inside 512 MB); no new dependency and no change to the database
  layout; about half a day with tests (a fake collection that raises the error once and twice).
- Risks: `clear_system_cache()` is process-wide (the app uses one database path, so that is
  acceptable); a request already running on the old client finishes on it; recovery under
  concurrent requests is not yet tested; Linux behaviour unverified.
- Option 4 (report upstream with the repro script) is worth doing but is the owner's call
  (public posting).

## Linux reproduction (6 Dec 2026, owner-approved download into WSL Ubuntu)

`chromadb==1.5.9` (the same abi3 Rust wheel family Render installs) and its dependencies from
PyPI, in a venv in WSL Ubuntu (Python 3.14.4, glibc 2.43). Same script and pattern as above.

| Run | Built-in collection broke | Option 2 sessions broke | Raw output |
|---|---|---|---|
| 600 trials | 0 | 0 | `results/v3/chromadb_fix_options_linux.json` |
| 3,000 trials | 0 | 0 | `results/v3/chromadb_fix_options_linux_3000.json` |

- **Not reproduced on Linux in 3,600 trials.** With zero events, the 95% upper bound on the
  Linux rate is 3/3,600 = 0.083% per trial, against 1.2-2.2% measured on Windows. This is
  evidence that the fault is rare or absent on Linux, not proof: Render runs Python 3.10.11,
  WSL had 3.14.4 (same Chroma binary, different interpreter), and WSL is not Render's kernel.
- Memory on Linux: a fresh process's resident memory grows about 29 MiB with one client and
  about 35 MiB with two (three measurements each).
- Each trial must release its client on Linux, or the process runs out of file handles after a
  few hundred trials ("unable to open database file", os error 11 / 24). The Windows rerun with
  the same per-trial release still broke 13 of 600 trials
  (`chromadb_fix_options_windows_rerun.json`), so the release does not hide the fault; all 13
  recovered with option 1, and the other session's open handle still answered 13 of 13.

## Fix implemented and validated (option 1, narrow)

`app/components/retriever.py`:
- Every read (`count`, the two `query` calls, the three `get` calls) goes through `_read`. Only
  `chromadb.errors.InternalError` whose message contains "hnsw segment reader" is caught: it
  is logged at WARNING with the collection name, the client is reopened
  (`SharedSystemClient.clear_system_cache()`, new `PersistentClient`) and the read is retried
  **once**. The same fault on the retry, and every other error, is raised. Writes are unchanged.
- The client lives on the root retriever; session siblings look it up through their parent, and
  a generation counter replaces any collection handle opened from an older client. Reopening is
  serialised by a lock and happens once per fault however many threads see it.
- `Retriever.recoveries` counts recoveries; the V3 harness records it per run
  (`retrieval_recoveries`), so a recovered fault is visible rather than silent.

Explicit reporting (`estimator.py`, `executor.py`, `grounding.py`, `schemas.py`): a retrieval
exception still lets the answer go ahead without documents, but it is logged at ERROR, the
probe error is kept on `ComplexityEstimate.retrieval_error`, a failed retrieval step stays
FAILED on its node, and grounding reports the new status `RETRIEVAL_FAILED` ("could not be
searched because of a retrieval error") instead of "general knowledge". An empty search result
with no error is unchanged.

Validation:
- `tests/test_retriever_recovery.py` (9 tests, injected fault on a real on-disk index): one
  recovery with a new client and one cache clear; the fault on the retry is raised (exactly two
  attempts); other errors are raised at once with no reopen; after a reopen every session moves
  to the new client, keeps its data and stays isolated, and an already-open handle still
  answers; 8 concurrent readers hitting the fault cause one reopen; a persistent failure is
  reported as RETRIEVAL_FAILED, never general knowledge; a question needing no documents is
  still general knowledge.
- Concurrent stress on the real fault (`chromadb_fix_stress.py`, 600 trials; per trial 2
  threads read the built-in collection while 2 threads each create a session collection,
  write and read it):
  - Windows (`results/v3/chromadb_fix_stress_windows.json`): 67 faults; 60 recovered on the
    single retry; 7 hit the fault again on the retry (another session collection was being
    created at the same moment) and were raised to the caller, i.e. reported, not swallowed.
    0 wrong results: no read returned another session's chunk, no session missed its own.
  - Linux (`results/v3/chromadb_fix_stress_linux.json`): 0 faults in 600 trials (each trial's
    database released after the trial, as above), so 0 recoveries, 0 errors raised, 0 wrong results.
- Memory, 40 forced reopen-and-read cycles in a fresh process: Windows +0.17 MiB per reopen
  (95.6 to 102.6 MiB), Linux +1.03 MiB per reopen (112.7 to 153.8 MiB)
  (`chromadb_fix_memory_{windows,linux}.json`). The same 40 cycles run at the end of the
  Linux stress process grew 4.49 MiB per reopen (200 to 380 MiB); the Windows end-of-stress
  figure is not usable (the first clear released 600 earlier trials' clients). So each reopen
  keeps roughly 1-4.5 MiB that is not returned (Chroma does not stop the old system). A reopen
  happens only on the fault, which was not seen on Linux in 4,200 trials, so this is well
  inside Render's 512 MB in practice; it would take on the order of 70+ faults in one process
  lifetime to matter. If the fault were ever frequent in production, this is the figure to
  watch (the WARNING log counts them).

Limits that remain: a second fault during the single retry is raised (by design: no retry loop),
and is then shown to the user as a retrieval failure; `clear_system_cache()` is process-wide
(acceptable: the app has one database path); the root cause is inside ChromaDB and is not fixed
here (reporting it upstream remains the owner's call).
