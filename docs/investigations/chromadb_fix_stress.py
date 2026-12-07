"""Stress test of the Retriever's segment-reader recovery against the REAL ChromaDB fault.

Run: .venv/Scripts/python.exe docs/investigations/chromadb_fix_stress.py [trials]
No network, no model; a word-hash embedding. Throw-away databases in the temp folder.

Per trial: a fresh database with the built-in documents; then 4 threads at once: 2 read the
built-in collection repeatedly, 2 each create a session collection (as an upload does), write
a chunk and read it, then read the built-in collection again. Counted: faults recovered
(Retriever.recoveries), errors that escaped, and wrong results (a built-in read that returns a
session's chunk, or a session read that misses its own chunk).

Then memory: one database, 40 forced reopen-and-read cycles; resident memory before/after.
"""
from __future__ import annotations

import json, os, random, sys, tempfile, threading, time
from pathlib import Path

sys.path.insert(0, os.getcwd())
os.environ.setdefault("GROQ_API_KEY", "")

from app.components.retriever import Retriever
from app.config import RAGSettings, get_settings

try:  # the test module imports pytest only for its fixtures; the Linux venv has no pytest
    import pytest  # noqa: F401
except ModuleNotFoundError:
    import types
    sys.modules["pytest"] = types.SimpleNamespace(fixture=lambda *a, **k: (lambda f: f))
from tests.test_retriever import WordHashEmbedding


def rss_mib() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2**20
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def make_root(tmp: Path) -> Retriever:
    docs = tmp / "docs"
    docs.mkdir(parents=True)
    (docs / "limits.md").write_text("API rate limits. The Pro plan allows 600 requests per minute.", encoding="utf-8")
    (docs / "refunds.md").write_text("Refund policy. Annual plans are refunded within 30 days.", encoding="utf-8")
    rag = RAGSettings(docs_dir=docs, persist_dir=tmp / "chroma", min_relevance=0.0)
    root = Retriever(settings=get_settings().model_copy(update={"rag": rag}), embedding_function=WordHashEmbedding())
    root.index_documents()
    return root


def trial(i: int, out: dict) -> None:
    root = make_root(Path(tempfile.mkdtemp(prefix="nr_stress_")))
    sessions = []
    lock = threading.Lock()

    def builtin_reader() -> None:
        for _ in range(4):
            try:
                docs = root.retrieve("Pro plan requests per minute")
                if any(d.source == "session.md" for d in docs) or not docs:
                    with lock: out["wrong_results"] += 1
            except Exception as exc:  # noqa: BLE001
                with lock: out["escaped"].append(f"builtin: {type(exc).__name__}: {str(exc)[:80]}")

    def uploader(k: int) -> None:
        try:
            session = root.sibling(f"upload_stress_{i}_{k}")
            with lock: sessions.append(session)
            session.write_chunks([f"s{k}::0"], [f"Session {k} note: drone battery lasts 72 minutes."], [{"source": "session.md"}])
            got = session.retrieve("drone battery minutes")
            if [d.source for d in got] != ["session.md"]:
                with lock: out["wrong_results"] += 1
            if any(d.source == "session.md" for d in root.retrieve("drone battery minutes")):
                with lock: out["wrong_results"] += 1
        except Exception as exc:  # noqa: BLE001
            with lock: out["escaped"].append(f"upload: {type(exc).__name__}: {str(exc)[:80]}")

    threads = [threading.Thread(target=builtin_reader) for _ in range(2)] + [
        threading.Thread(target=uploader, args=(k,)) for k in range(2)]
    for t in threads: t.start()
    for t in threads: t.join(timeout=120)
    # Sequential pattern of the original repro, on the same retriever.
    try:
        root.count(); root.retrieve("refund annual")
    except Exception as exc:  # noqa: BLE001
        out["escaped"].append(f"after: {type(exc).__name__}: {str(exc)[:80]}")
    out["recoveries"] += root.recoveries + sum(s.recoveries for s in sessions)
    # Release this trial's database (Linux otherwise runs out of file handles after a few
    # hundred trials); the trial is over, so this cannot hide a fault inside it.
    if os.environ.get("NR_STRESS_RELEASE"):
        import gc
        from chromadb.api.shared_system_client import SharedSystemClient
        del root, sessions
        SharedSystemClient.clear_system_cache(); gc.collect()


def memory(cycles: int = 40) -> dict:
    root = make_root(Path(tempfile.mkdtemp(prefix="nr_mem_")))
    session = root.sibling("upload_mem")
    session.write_chunks(["m::0"], ["memory test chunk"], [{"source": "m.md"}])
    root.retrieve("Pro plan"); session.retrieve("memory")
    before = rss_mib()
    for _ in range(cycles):
        root._reopen_client(root._client_generation)
        root.retrieve("Pro plan"); session.retrieve("memory")
    import gc; gc.collect()
    after = rss_mib()
    return {"reopen_cycles": cycles, "rss_before_mib": round(before, 1), "rss_after_mib": round(after, 1),
            "growth_per_reopen_mib": round((after - before) / cycles, 2)}


def main() -> None:
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = {"trials": trials, "recoveries": 0, "escaped": [], "wrong_results": 0}
    t0 = time.perf_counter()
    for i in range(trials):
        trial(i, out)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    out["platform"] = sys.platform
    out["memory"] = memory()
    out["escaped_count"] = len(out["escaped"])
    out["escaped"] = out["escaped"][:10]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
