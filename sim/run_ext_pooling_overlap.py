"""Robustness of the pooling result: how much of the saving depends on the three models' peaks not coinciding?
The DeepSeek-R1 and Qwen3-32B days are shifted in time (circularly, within their 24 hours) against the
Qwen2.5-72B reference day. For each shift we find the smallest fixed shared cluster that serves >=95% of
requests on time in every hour with 200+ requests, and compare it with three separate fixed clusters
(40 + 32 + 32 = 104 GPUs, unaffected by shifting). Scenarios: the original alignment, the three busiest hours
made to coincide (worst case for pooling), and 10 random shifts.
Pooling index = sum of each day's peak-hour GPU work / peak-hour GPU work of the combined day (1 = peaks coincide).
Run from the project folder: python sim/run_ext_pooling_overlap.py
Outputs (risultati/): ext_pooling_overlap.csv, fig11_pooling_overlap.png"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from autoscale import simulate_autoscale, work_coeffs
FILES = ["trace_qwen25_72b_24h.csv", "trace_deepseek_r1_24h.csv", "trace_qwen3_32b_24h.csv"]
DAY = 86400.0
_P = None
def parts():
    global _P
    if _P is None:
        _P = []
        for f in FILES:
            tr = pd.read_csv(os.path.join(BASE, "sim", f)); tr = tr[~tr.imputed]
            _P.append(tr[["arrival_s", "input_tokens", "output_tokens"]].values)
    return _P
def hourly_work(T, a, b):
    return np.bincount((T[:, 0] // 3600).astype(int).clip(0, 23), weights=a * T[:, 1] + b * T[:, 2], minlength=24)
def combined(shifts):
    out = []
    for T, s in zip(parts(), shifts):
        U = T.copy(); U[:, 0] = (U[:, 0] + s) % DAY; out.append(U)
    C = np.vstack(out); return C[np.argsort(C[:, 0], kind="stable")]
def run(job):
    name, shifts, n = job
    res, st = simulate_autoscale(combined(shifts), PerfModel(os.path.join(BASE, "prof"), 8), "fixed", None, n0=n, n_max=24)
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    n_h = np.bincount(hr); ok_h = np.bincount(hr, weights=ok) / np.maximum(1, n_h)
    return dict(scenario=name, n=n, slo=float(ok.mean()), worst_hour=float(ok_h[n_h >= 200].min()))
if __name__ == "__main__":
    a, b = work_coeffs(PerfModel(os.path.join(BASE, "prof"), 8))
    hw = [hourly_work(T, a, b) for T in parts()]
    peak = [int(np.argmax(h)) for h in hw]
    scen = {"original": (0.0, 0.0, 0.0),
            "peaks aligned (worst case)": (0.0, (peak[0] - peak[1]) * 3600.0, (peak[0] - peak[2]) * 3600.0)}
    rng = np.random.default_rng(1)
    for k in range(10):
        s1, s2 = rng.integers(0, 24, 2)
        scen[f"random {k + 1}"] = (0.0, float(s1) * 3600.0, float(s2) * 3600.0)
    info = {}
    for name, sh in scen.items():
        C = combined(sh); info[name] = sum(h.max() for h in hw) / hourly_work(C, a, b).max()
    jobs = [(name, sh, n) for name, sh in scen.items() for n in range(8, 15)]
    print(time.strftime("%H:%M:%S"), f"{len(scen)} scenarios x 7 cluster sizes = {len(jobs)} simulations", flush=True)
    rows = []
    with Pool(int(os.environ.get("POOL", 10))) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i:2d}/{len(jobs)} {r['scenario']:28s} {8*r['n']:3d} GPUs -> worst hour {r['worst_hour']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    summ = []
    for name, sh in scen.items():
        d = df[(df.scenario == name) & (df.slo >= .95) & (df.worst_hour >= .95)]
        g = 8 * int(d.n.min()) if len(d) else None
        summ.append(dict(scenario=name, shift_deepseek_h=sh[1] / 3600, shift_qwen3_h=sh[2] / 3600, pooling_index=round(info[name], 3),
                         shared_gpus=g, separate_gpus=104, saving_pct=None if g is None else round(100 * (1 - g / 104), 1)))
    S = pd.DataFrame(summ); S.to_csv(os.path.join(BASE, "risultati", "ext_pooling_overlap.csv"), index=False)
    print(S.to_string(index=False), flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for r in S.itertuples():
        col = "#B42318" if r.scenario.startswith("peaks") else "#2F5FD0" if r.scenario == "original" else "#6b7280"
        ax.scatter(r.pooling_index, r.saving_pct, s=70 if col != "#6b7280" else 40, color=col, zorder=3)
        if col != "#6b7280": ax.annotate(r.scenario, (r.pooling_index, r.saving_pct), xytext=(8, -4), textcoords="offset points", fontsize=8, color=col)
    ax.set_xlabel("Pooling index: sum of separate peaks ÷ peak of the shared day (1 = peaks coincide)")
    ax.set_ylabel("GPU saving of one shared\ncluster vs. three separate (%)")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e5e7eb", lw=.6)
    ax.set_title("The pooling saving shrinks as the models' busy hours overlap (grey: 10 random time shifts)\nFixed capacity · 95% of requests on time in every hour", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(BASE, "risultati", "fig11_pooling_overlap.png"), dpi=200)
    print(time.strftime("%H:%M:%S"), "Done", flush=True)
