"""Extension 6: priority for urgent requests (Fisher matrix: segment demand by service need).
30% of requests (random, seed 0) are 'urgent'. Service targets, each for >=95% of its class:
  strict  = first token <= 2 s and <= 50 ms per token   (today's single target)
  premium = first token <= 0.5 s and <= 50 ms per token (a faster promise for urgent requests)
  relaxed = first token <= 30 s and <= 100 ms per token (batch-like work that can wait)
Scenarios: S0 everyone strict; S1 urgent strict + others relaxed; S2 urgent premium + others relaxed.
Policies: first-come-first-served vs. urgent-first (priority, with 60 s anti-starvation).
Reference 98-minute window; minimum fixed replicas (8xH100) per scenario, policy and demand level.
Run from the project folder: python sim/run_ext_priority.py  ->  risultati/ext_priority.csv"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import simulate
tr = pd.read_csv(os.path.join(BASE, "sim", "trace_qwen25_72b.csv")); tr = tr[~tr.imputed]
T = tr[["arrival_s", "input_tokens", "output_tokens"]].values
URG = (np.random.default_rng(0).random(len(T)) < 0.30).astype(int)
def share(res, mask, ttft, tpot):
    r = res[mask]; ok = (r[:, 1] <= ttft) & ((r[:, 3] <= tpot) | (r[:, 4] <= 1)); return ok.mean()
def job(a):
    pol, n, scale = a
    res = simulate(T, PerfModel(os.path.join(BASE, "prof"), 8), n, pol, demand_scale=scale, urgent=URG)
    u = URG[res[:, 6].astype(int)] == 1
    return dict(policy=pol, n=n, gpus=8 * n, scale=scale,
                all_strict=share(res, np.ones(len(res), bool), 2.0, 0.05),
                urg_strict=share(res, u, 2.0, 0.05), urg_premium=share(res, u, 0.5, 0.05), other_relaxed=share(res, ~u, 30.0, 0.10))
if __name__ == "__main__":
    jobs = [(p, n, s) for p in ("fcfs", "priority") for n in range(2, 10) for s in (1.0, 1.5)]
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p: df = pd.DataFrame(p.map(job, jobs))
    df.to_csv(os.path.join(BASE, "risultati", "ext_priority.csv"), index=False)
    S = {"S0 everyone strict": lambda d: d.all_strict >= .95,
         "S1 urgent strict, others relaxed": lambda d: (d.urg_strict >= .95) & (d.other_relaxed >= .95),
         "S2 urgent premium, others relaxed": lambda d: (d.urg_premium >= .95) & (d.other_relaxed >= .95)}
    rows = []
    for name, f in S.items():
        for pol in ("fcfs", "priority"):
            for s in (1.0, 1.5):
                d = df[(df.policy == pol) & (df.scale == s)]; ok = d[f(d)]
                rows.append(dict(scenario=name, policy=pol, demand=s, min_gpus=int(ok.gpus.min()) if len(ok) else None))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(BASE, "risultati", "ext_priority_summary.csv"), index=False)
    print(out.pivot_table(index=["scenario", "demand"], columns="policy", values="min_gpus").to_string())

# ---- Variant: segmented capacity (dedicated replicas per class), run with: python sim/run_ext_priority.py segmented
def seg_job(a):
    cls, n, scale = a
    m = (URG == 1) if cls == "urgent" else (URG == 0)
    res = simulate(T[m], PerfModel(os.path.join(BASE, "prof"), 8), n, "fcfs", demand_scale=scale)
    allm = np.ones(len(res), bool)
    return dict(cls=cls, n=n, scale=scale, strict=share(res, allm, 2.0, 0.05), premium=share(res, allm, 0.5, 0.05), relaxed=share(res, allm, 30.0, 0.10))
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "segmented":
    jobs = [(c, n, s) for c in ("urgent", "other") for n in range(1, 8) for s in (1.0, 1.5)]
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p: sg = pd.DataFrame(p.map(seg_job, jobs))
    sg.to_csv(os.path.join(BASE, "risultati", "ext_priority_segmented.csv"), index=False)
    for s in (1.0, 1.5):
        u = sg[(sg.cls == "urgent") & (sg.scale == s)]; o = sg[(sg.cls == "other") & (sg.scale == s)]
        nu = u[u.strict >= .95].n.min(); no_strict = o[o.strict >= .95].n.min(); no_rel = o[o.relaxed >= .95].n.min()
        print(f"demand x{s}: urgent strict needs {8*nu} GPUs; others strict {8*no_strict}, others relaxed {8*no_rel} -> "
              f"segmented all-strict {8*(nu+no_strict)}, segmented urgent-strict + others-relaxed {8*(nu+no_rel)} GPUs")
