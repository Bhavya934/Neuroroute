"""Compares fix options for the ChromaDB 1.5.9 HNSW segment-reader fault (see chromadb_hnsw_flake.md).

Run: .venv/Scripts/python.exe docs/investigations/chromadb_fix_options.py [trials]
Uses throw-away databases in the system temp folder. No network, no app code.

Pattern per trial (the app's): collection A ("built-in") created, filled, queried; collection B
("a session's uploads") created, filled, queried; A queried again.

  baseline  one client for both (today's design)
  option 1  same, and on the fault: SharedSystemClient.clear_system_cache(), a new client,
            reopen A and retry once. Also checks whether the OLD handle of B still works
            afterwards (other sessions hold such handles).
  option 2  A in its own database directory and client, B in another.
            Also: a second upload collection C in B's client, then B queried again
            (does option 2 protect sessions from each other?).
Memory: resident set size of a fresh process with one client vs two clients.
"""
from __future__ import annotations

import gc, json, random, subprocess, sys, tempfile, time
from pathlib import Path

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.config import Settings

S = Settings(anonymized_telemetry=False)
CFG = {"hnsw": {"space": "cosine"}}


def vec(seed: int, dim: int = 384) -> list:
    r = random.Random(seed)
    return [r.random() for _ in range(dim)]


def fill(col, prefix: str, n: int, base: int) -> None:
    col.add(ids=[f"{prefix}{k}" for k in range(n)], embeddings=[vec(base + k) for k in range(n)], documents=["t"] * n)


def baseline_and_option1(i: int, out: dict) -> None:
    root = tempfile.mkdtemp(prefix="chroma_o1_")
    client = chromadb.PersistentClient(path=root, settings=S)
    a = client.get_or_create_collection("builtin_docs", configuration=CFG, embedding_function=None)
    fill(a, "a", 5, 0)
    a.query(query_embeddings=[vec(7)], n_results=5)
    b = client.get_or_create_collection(f"session_{i:04d}", configuration=CFG, embedding_function=None)
    fill(b, "b", 8, 100)
    b.query(query_embeddings=[vec(8)], n_results=4)
    try:
        a.query(query_embeddings=[vec(9)], n_results=5)
        return
    except Exception as exc:  # the fault
        out["baseline_failures"] += 1
        out["errors"].add(type(exc).__name__ + ": " + str(exc)[:90])
    # Option 1: drop Chroma's cached system for this path, reopen, retry once.
    t0 = time.perf_counter()
    SharedSystemClient.clear_system_cache()
    fresh = chromadb.PersistentClient(path=root, settings=S)
    try:
        got = fresh.get_collection("builtin_docs").query(query_embeddings=[vec(9)], n_results=5)
        out["option1_recovered"] += int(len(got["ids"][0]) == 5)
    except Exception:
        out["option1_still_failing"] += 1
    out["option1_recovery_s"].append(time.perf_counter() - t0)
    try:
        b.query(query_embeddings=[vec(8)], n_results=4)
        out["old_handle_B_ok"] += 1
    except Exception as exc:
        out["old_handle_B_broken"] += 1
        out["old_handle_errors"].add(type(exc).__name__ + ": " + str(exc)[:90])
    try:
        fresh.get_collection(f"session_{i:04d}").query(query_embeddings=[vec(8)], n_results=4)
        out["reopened_B_ok"] += 1
    except Exception:
        out["reopened_B_broken"] += 1


def option2(i: int, out: dict) -> None:
    base = Path(tempfile.mkdtemp(prefix="chroma_o2_"))
    builtin = chromadb.PersistentClient(path=str(base / "builtin"), settings=S)
    uploads = chromadb.PersistentClient(path=str(base / "uploads"), settings=S)
    a = builtin.get_or_create_collection("builtin_docs", configuration=CFG, embedding_function=None)
    fill(a, "a", 5, 0)
    a.query(query_embeddings=[vec(7)], n_results=5)
    b = uploads.get_or_create_collection(f"session_{i:04d}", configuration=CFG, embedding_function=None)
    fill(b, "b", 8, 100)
    b.query(query_embeddings=[vec(8)], n_results=4)
    try:
        a.query(query_embeddings=[vec(9)], n_results=5)
    except Exception:
        out["option2_builtin_failures"] += 1
    c = uploads.get_or_create_collection(f"session_{i:04d}_other", configuration=CFG, embedding_function=None)
    fill(c, "c", 8, 200)
    c.query(query_embeddings=[vec(10)], n_results=4)
    try:
        b.query(query_embeddings=[vec(8)], n_results=4)
    except Exception:
        out["option2_session_failures"] += 1


MEM = r"""
import os, sys, tempfile, random, chromadb
from chromadb.config import Settings
def rss():
    # Resident memory in MiB, standard library only (no psutil).
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError("K32GetProcessMemoryInfo failed")
        return c.WorkingSetSize / 2**20
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
import numpy  # loaded by every Chroma client anyway; kept out of the difference
before = rss()
print("baseline_mib", round(before, 1), file=sys.stderr)
S = Settings(anonymized_telemetry=False); cfg = {"hnsw": {"space": "cosine"}}
r = random.Random(1); v = lambda: [r.random() for _ in range(384)]
paths = [tempfile.mkdtemp(prefix="chroma_mem_") for _ in range(int(sys.argv[1]))]
for n, path in enumerate(paths):
    c = chromadb.PersistentClient(path=path, settings=S)
    col = c.get_or_create_collection(f"memtest_{n}", configuration=cfg, embedding_function=None)
    col.add(ids=[str(k) for k in range(200)], embeddings=[v() for _ in range(200)], documents=["t"] * 200)
    col.query(query_embeddings=[v()], n_results=5)
print(round(rss() - before, 1))
"""


def memory() -> dict:
    result = {}
    for clients in (1, 2):
        runs = []
        for _ in range(3):
            done = subprocess.run([sys.executable, "-c", MEM, str(clients)], capture_output=True, text=True, timeout=300)
            runs.append(float(done.stdout.strip().splitlines()[-1]))
        result[f"rss_increase_mib_{clients}_client"] = runs
    return result


def main() -> None:
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    out = {k: 0 for k in (
        "baseline_failures", "option1_recovered", "option1_still_failing", "old_handle_B_ok",
        "old_handle_B_broken", "reopened_B_ok", "reopened_B_broken", "option2_builtin_failures",
        "option2_session_failures")}
    out.update(errors=set(), old_handle_errors=set(), option1_recovery_s=[])
    t0 = time.perf_counter()
    for i in range(trials):
        baseline_and_option1(i, out)
        option2(i, out)
        # Release this trial's clients (their threads and files); each trial uses new paths,
        # so this does not change the pattern under test. Needed on Linux, where thousands of
        # live clients exhaust threads.
        SharedSystemClient.clear_system_cache()
        gc.collect()
    out["trials"] = trials
    out["seconds"] = round(time.perf_counter() - t0, 1)
    rec = out.pop("option1_recovery_s")
    out["option1_recovery_s_max"] = round(max(rec), 3) if rec else None
    out["errors"] = sorted(out["errors"])
    out["old_handle_errors"] = sorted(out["old_handle_errors"])
    out["platform"] = sys.platform
    out["chromadb"] = chromadb.__version__
    try:
        out.update(memory())
    except Exception as exc:  # reported, not hidden
        out["memory_error"] = str(exc)[:200]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
