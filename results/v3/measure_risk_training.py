"""Time the risk classifier's training: example embedding vs logistic-regression fit.

Local only: ONNX all-MiniLM-L6-v2 (already cached on disk) and NumPy. No LLM, no network.
The on-disk embedding cache is bypassed so embeddings are really computed.
"""
import json, os, platform, statistics, subprocess, sys, time
import numpy as np
from app.core import risk
from app.core.risk_examples import HIGH_RISK_EXAMPLES, NOT_HIGH_RISK_EXAMPLES

high = [t for ts in HIGH_RISK_EXAMPLES.values() for t in ts]
other = [t for ts in NOT_HIGH_RISK_EXAMPLES.values() for t in ts]
texts = high + other
labels = np.array([1.0] * len(high) + [0.0] * len(other))

def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"], capture_output=True, text=True, timeout=30).stdout.split("\n")
        return out[0].strip(), round(int(out[1].strip()) / 2**30, 1)
    except Exception as exc:
        return platform.processor(), None

import onnxruntime
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

t0 = time.perf_counter(); ef = ONNXMiniLM_L6_V2(); t_construct = time.perf_counter() - t0
t0 = time.perf_counter(); first = ef(texts); t_first = time.perf_counter() - t0  # includes ONNX session load
warm = []
for _ in range(5):
    t0 = time.perf_counter(); vecs = ef(texts); warm.append(time.perf_counter() - t0)
vectors = risk._unit_rows(np.asarray(vecs, dtype=np.float64))

fits = []
for _ in range(20):
    t0 = time.perf_counter(); w, b = risk._fit_logistic(vectors, labels); fits.append(time.perf_counter() - t0)
probs = risk._sigmoid(vectors @ w + b)
train_acc = float(np.mean((probs >= 0.5) == (labels == 1.0)))
cpu, ram = cpu_name()
result = {
    "examples": len(texts), "high_risk": len(high), "not_high_risk": len(other),
    "embedding_dim": int(vectors.shape[1]),
    "embedding_model": "all-MiniLM-L6-v2 (ONNX, chromadb ONNXMiniLM_L6_V2), CPU",
    "embedding_first_call_s_incl_model_load": round(t_first, 3),
    "embedding_constructor_s": round(t_construct, 4),
    "embedding_warm_s": {"median": round(statistics.median(warm), 3), "min": round(min(warm), 3), "max": round(max(warm), 3), "runs": len(warm)},
    "fit_s": {"median": round(statistics.median(fits), 4), "min": round(min(fits), 4), "max": round(max(fits), 4), "runs": len(fits)},
    "fit_method": f"batch gradient descent, {risk._TRAINING_STEPS} steps, learning rate {risk._LEARNING_RATE}, L2 {risk._L2} (app/core/risk.py _fit_logistic)",
    "training_set_accuracy_sanity": round(train_acc, 3),
    "hardware": {"cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gib": ram, "os": platform.platform()},
    "software": {"python": platform.python_version(), "numpy": np.__version__, "onnxruntime": onnxruntime.__version__},
    "timer": "time.perf_counter, wall clock, single process; other light work (a file-writing agent) may have been running",
}
print(json.dumps(result, indent=1))
