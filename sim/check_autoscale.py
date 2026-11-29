"""Sanity checks for autoscale.py: fixed provisioning must reproduce simulator.py; quick runs of each scaler."""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_model import PerfModel; from simulator import simulate, metrics; from autoscale import simulate_autoscale, work_coeffs
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]; T = tr[["arrival_s","input_tokens","output_tokens"]].values
pm = PerfModel("prof", 8); print("work coeffs (s/token prefill, decode):", work_coeffs(pm))
t0 = time.time(); m0 = metrics(simulate(T, pm, 5, "fcfs")); print(f"original N=5: slo={m0['slo_attainment']:.4f}  ({time.time()-t0:.0f}s)")
t0 = time.time(); r, st = simulate_autoscale(T, pm, "fixed", None, n0=5); m1 = metrics(r)
print(f"autoscale fixed N=5: slo={m1['slo_attainment']:.4f} gpu_h={st['gpu_hours']:.2f} (expected {40*st['hours']:.2f})  n={len(r)} ({time.time()-t0:.0f}s)")
for sc, k in [("reactive", 40), ("token_aware", 0.6), ("oracle", 0.6)]:
    t0 = time.time(); r, st = simulate_autoscale(T, pm, sc, k); m = metrics(r)
    print(f"{sc} knob={k}: slo={m['slo_attainment']:.4f} gpu_h={st['gpu_hours']:.2f} peak={st['peak_replicas']} n={len(r)} ({time.time()-t0:.0f}s)")
