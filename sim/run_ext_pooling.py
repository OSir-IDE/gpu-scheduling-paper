"""Extension 3: risk pooling. The 24-hour traffic of three models (Qwen2.5-72B reference day, DeepSeek-R1,
Qwen3-32B; each already scaled to the same peak-hour load) is served either by three separate clusters or by
one shared cluster (all requests merged, aligned on the hour of their window). Same engine for all models,
so this is a pure demand-pooling test. Target: >=95% on time in every hour with 200+ requests.
Separate-cluster results come from autoscale24_best*.csv. Run from the project folder:
python sim/run_ext_pooling.py  ->  risultati/ext_pooling_runs.csv"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from autoscale import simulate_autoscale
FILES = ["trace_qwen25_72b_24h.csv", "trace_deepseek_r1_24h.csv", "trace_qwen3_32b_24h.csv"]
_T = None
def trace():
    global _T
    if _T is None:
        parts = []
        for f in FILES:
            tr = pd.read_csv(os.path.join(BASE, "sim", f)); tr = tr[~tr.imputed]
            parts.append(tr[["arrival_s", "input_tokens", "output_tokens"]].values)
        T = np.vstack(parts); _T = T[np.argsort(T[:, 0], kind="stable")]
    return _T
def run(job):
    scaler, knob, n0 = job
    res, st = simulate_autoscale(trace(), PerfModel(os.path.join(BASE, "prof"), 8), scaler, knob, cold=60.0, n0=n0, n_max=24)
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    n_h = np.bincount(hr); ok_h = np.bincount(hr, weights=ok) / np.maximum(1, n_h)
    return dict(scaler=scaler, knob=knob, n0=n0, slo=float(ok.mean()), worst_hour=float(ok_h[n_h >= 200].min()),
                gpu_hours=st["gpu_hours"], peak_gpus=8 * st["peak_replicas"])
if __name__ == "__main__":
    print(time.strftime("%H:%M:%S"), f"pooled trace: {len(trace()):,} requests", flush=True)
    jobs = [("fixed", None, n) for n in range(8, 15)] + [("reactive", k, 10) for k in (8, 10, 12, 15, 20)] + [("forecast", k, 10) for k in (0.5, 0.6, 0.7, 0.8)]
    rows = []
    with Pool(int(os.environ.get("POOL", 8))) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i:2d}/{len(jobs)} {r['scaler']:9s} knob {str(r['knob']):5s} n0 {r['n0']:2d} -> worst hour {r['worst_hour']:.3f}, {r['gpu_hours']:7.1f} GPU-h", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "risultati", "ext_pooling_runs.csv"), index=False)
    print(time.strftime("%H:%M:%S"), "Done", flush=True)
