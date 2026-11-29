"""Calibration: make the simulated autoscaler behave like the real Chutes fleet that served Qwen2.5-72B on the
reference day, then measure the GPU-hour saving under that realistic behaviour.
Observed (dl/q24): distinct instances per hour; median instance lifetime about 1.4 h; the fleet keeps about a
third of its peak instances even when demand is 30 times lower. Two autoscaler settings mimic this: a floor of
replicas (n_min) and a longer scale-down window (stab). Grid: n_min 1-5, stab 3 min-2 h, start-up 60 s or 180 s,
standard (reactive) autoscaler with the knob of the main 24-hour run. The fit compares the hourly replica curve
with the observed instance curve, both divided by their peak (GPUs per real instance are unknown).
Run from the project folder: python sim/run_calibrate_fleet.py -> risultati/calibrate_fleet.csv, fig15"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import simulate_autoscale
OBS = pd.read_csv("risultati/val_observed_instances.csv").observed_instances.values.astype(float)
_T = None
def trace():
    global _T
    if _T is None:
        tr = pd.read_csv("sim/trace_qwen25_72b_24h.csv"); tr = tr[~tr.imputed]; _T = tr[["arrival_s", "input_tokens", "output_tokens"]].values
    return _T
def run(j):
    n_min, stab, cold = j
    res, st = simulate_autoscale(trace(), PerfModel("prof", 8), "reactive", 10, cold=cold, n0=max(5, n_min), n_min=n_min, stab=stab)
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    nh = np.bincount(hr, minlength=24); okh = np.bincount(hr, weights=ok, minlength=24) / np.maximum(1, nh)
    tl = st["timeline"]; billed = pd.Series(tl[:, 1]).groupby((tl[:, 0] // 3600).astype(int).clip(0, 23)).mean().reindex(range(24)).values
    a, b = billed / billed.max(), OBS / OBS.max()
    return dict(n_min=n_min, stab_s=stab, cold_s=cold, worst_hour=round(float(okh[nh >= 200].min()), 3), gpu_hours=round(st["gpu_hours"], 1),
                peak_gpus=8 * st["peak_replicas"], corr=round(float(np.corrcoef(a, b)[0, 1]), 3), shape_rmse=round(float(np.sqrt(((a - b) ** 2).mean())), 3),
                trough_over_peak=round(float(billed.min() / billed.max()), 3), **{f"h{h}": round(float(billed[h]), 2) for h in range(24)})
if __name__ == "__main__":
    J = [(n, s, c) for n in (1, 2, 3, 4, 5) for s in (180.0, 900.0, 1800.0, 3600.0, 7200.0) for c in (60.0, 180.0)]
    rows = []
    with Pool(int(os.environ.get("POOL", 8))) as p:
        for i, r in enumerate(p.imap_unordered(run, J), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i}/{len(J)} n_min {r['n_min']} stab {r['stab_s']:.0f} cold {r['cold_s']:.0f} -> worst {r['worst_hour']}, {r['gpu_hours']} GPU-h, rmse {r['shape_rmse']}", flush=True)
    df = pd.DataFrame(rows).sort_values("shape_rmse"); df.to_csv("risultati/calibrate_fleet.csv", index=False)
    print(df.drop(columns=[f"h{h}" for h in range(24)]).head(12).to_string(index=False))
    print("observed trough/peak:", round(OBS.min() / OBS.max(), 3))
