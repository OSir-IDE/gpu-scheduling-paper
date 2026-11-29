"""Stricter check of the pooling result: in the shared cluster, EACH model's traffic must get >=95% of requests
on time in every hour (not just all requests together). Shared cluster of 72, 80 and 88 GPUs (8-GPU replicas),
original alignment and peaks-aligned worst case. Run from the project folder: python sim/val_pooling_per_model.py
-> risultati/val_pooling_per_model.csv"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import simulate_autoscale
FILES = ["trace_qwen25_72b_24h.csv", "trace_deepseek_r1_24h.csv", "trace_qwen3_32b_24h.csv"]; NAMES = ["Qwen2.5-72B", "DeepSeek-R1", "Qwen3-32B"]
SHIFTS = {"original": (0, 0, 0), "peaks aligned (worst case)": (0, -13 * 3600, -9 * 3600)}
def build(shifts):
    P = []
    for k, (f, s) in enumerate(zip(FILES, shifts)):
        tr = pd.read_csv(os.path.join("sim", f)); tr = tr[~tr.imputed]
        T = tr[["arrival_s", "input_tokens", "output_tokens"]].values.astype(float); T[:, 0] = (T[:, 0] + s) % 86400
        P.append(np.c_[T, np.full(len(T), k)])
    C = np.vstack(P); return C[np.argsort(C[:, 0], kind="stable")]
def run(job):
    scen, n = job; C = build(SHIFTS[scen])
    res, st = simulate_autoscale(C[:, :3], PerfModel("prof", 8), "fixed", None, n0=n, n_max=24)
    lab = C[res[:, 6].astype(int), 3]
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    out = dict(scenario=scen, gpus=8 * n)
    for k, nm in enumerate(NAMES):
        m = lab == k; nh = np.bincount(hr[m], minlength=24); okh = np.bincount(hr[m], weights=ok[m], minlength=24) / np.maximum(1, nh)
        out[f"{nm} worst hour"] = round(float(okh[nh >= 200].min()), 3)
    return out
if __name__ == "__main__":
    J = [(s, n) for s in SHIFTS for n in (9, 10, 11, 12)]
    with Pool(8) as p: df = pd.DataFrame(p.map(run, J))
    df.to_csv("risultati/val_pooling_per_model.csv", index=False); print(df.to_string(index=False))
