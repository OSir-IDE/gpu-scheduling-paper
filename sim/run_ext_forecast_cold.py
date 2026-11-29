"""Extensions 2 and 5: a realistic forecast autoscaler (Holt smoothing) on three model days, and a sweep of
replica start-up time (10 s to 5 min) on the Qwen2.5-72B reference day. Same rules as run_autoscale_24h.py:
cheapest GPU-hours with >=95% of requests on time in every hour with 200+ requests.
Run from the project folder: python sim/run_ext_forecast_cold.py   ->  risultati/ext_forecast_cold_runs.csv"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import metrics; from autoscale import simulate_autoscale
DAYS = {"qwen25_72b": ("trace_qwen25_72b_24h.csv", 5), "deepseek_r1": ("trace_deepseek_r1_24h.csv", 4), "qwen3_32b": ("trace_qwen3_32b_24h.csv", 4)}
UTIL = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
REACT = [5, 6, 8, 10, 12, 15, 20]
_T = {}
def trace(day):
    if day not in _T:
        tr = pd.read_csv(os.path.join(BASE, "sim", DAYS[day][0])); tr = tr[~tr.imputed]
        _T[day] = tr[["arrival_s", "input_tokens", "output_tokens"]].values
    return _T[day]
def run(job):
    exp, day, scaler, knob, cold = job
    res, st = simulate_autoscale(trace(day), PerfModel(os.path.join(BASE, "prof"), 8), scaler, knob, cold=cold, n0=DAYS[day][1])
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    n_h = np.bincount(hr); ok_h = np.bincount(hr, weights=ok) / np.maximum(1, n_h)
    return dict(exp=exp, day=day, scaler=scaler, knob=knob, cold_s=cold, slo=float(ok.mean()),
                worst_hour=float(ok_h[n_h >= 200].min()), gpu_hours=st["gpu_hours"])
if __name__ == "__main__":
    jobs = [("forecast", d, "forecast", k, c) for d in DAYS for k in UTIL for c in (60.0, 180.0)]
    for c in (10.0, 30.0, 120.0, 300.0):
        jobs += [("cold", "qwen25_72b", "reactive", k, c) for k in REACT]
        jobs += [("cold", "qwen25_72b", sc, k, c) for sc in ("forecast", "oracle") for k in UTIL]
    t0 = time.time(); rows = []
    print(time.strftime("%H:%M:%S"), f"{len(jobs)} simulations", flush=True)
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs), 1):
            rows.append(r)
            print(time.strftime("%H:%M:%S"), f"{i:3d}/{len(jobs)} {r['exp']:8s} {r['day']:11s} {r['scaler']:9s} knob {r['knob']:<4} cold {r['cold_s']:>5.0f}s -> worst hour {r['worst_hour']:.3f}, {r['gpu_hours']:7.1f} GPU-h", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "risultati", "ext_forecast_cold_runs.csv"), index=False)
    print(time.strftime("%H:%M:%S"), f"Done in {time.time()-t0:.0f}s", flush=True)
