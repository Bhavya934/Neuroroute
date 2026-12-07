"""Reproduces the intermittent ChromaDB 1.5.9 error seen in tests/test_documents.py.

Run: .venv/Scripts/python.exe docs/investigations/chromadb_hnsw_repro.py
Creates throw-away databases under the system temp folder (not cleaned on Windows while
Chroma holds the files open). No network. See chromadb_hnsw_flake.md.
"""
import random, shutil, subprocess, sys, tempfile
from pathlib import Path
import chromadb
from chromadb.config import Settings
def vec(seed, dim=384):
    r = random.Random(seed); return [r.random() for _ in range(dim)]
CHILD = """
import random, sys, chromadb
from chromadb.config import Settings
r = random.Random(9); v = [r.random() for _ in range(384)]
c = chromadb.PersistentClient(path=sys.argv[1], settings=Settings(anonymized_telemetry=False))
res = c.get_collection("builtin_docs").query(query_embeddings=[v], n_results=5)
print("child ok, ids:", len(res["ids"][0]))
"""
found = 0
for i in range(600):
    root = Path(tempfile.mkdtemp(prefix="chroma_rs_"))
    keep = False
    try:
        client = chromadb.PersistentClient(path=str(root), settings=Settings(anonymized_telemetry=False))
        a = client.get_or_create_collection(name="builtin_docs", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        a.add(ids=[f"a{k}" for k in range(5)], embeddings=[vec(k) for k in range(5)], documents=["x"] * 5)
        a.query(query_embeddings=[vec(7)], n_results=5)
        b = client.get_or_create_collection(name=f"session_{i:04d}", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        b.add(ids=[f"b{k}" for k in range(8)], embeddings=[vec(100 + k) for k in range(8)], documents=["y"] * 8)
        b.query(query_embeddings=[vec(8)], n_results=4)
        try:
            a.query(query_embeddings=[vec(9)], n_results=5)
        except Exception as exc:
            found += 1; keep = True
            out = subprocess.run([sys.executable, "-c", CHILD, str(root)], capture_output=True, text=True, timeout=120)
            print(f"trial {i}: in-process failed; fresh process -> {(out.stdout or out.stderr).strip()[-200:]}", flush=True)
    finally:
        if not keep or True:
            pass
    if found >= 2:
        break
print("trials", i + 1, "failures", found)
