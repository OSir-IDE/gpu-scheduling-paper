"""Partial pooling ("chaining", Jordan & Graves 1995): how much of the pooling gain survives when each model can
run on only two of three clusters? Three 24-hour traffic days (Qwen2.5-72B reference, DeepSeek-R1, Qwen3-32B, each
scaled to the same peak load) on 8xH100 replicas. Designs:
  dedicated : model k only on cluster k                       (no flexibility)
  chain     : Qwen2.5 on A+B, DeepSeek on B+C, Qwen3 on C+A    (a closed chain: each model on 2 clusters)
  pooled    : every model on one shared cluster                (full flexibility)
A request is routed to the least-loaded replica among the clusters its model may use. Target: EACH model
>=95% of requests on time in every hour with 200+ requests. We search cluster sizes for each design.
Run from the project folder: python sim/run_ext_chaining.py -> risultati/ext_chaining_runs.csv, ext_chaining_summary.csv"""
import itertools, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import Replica, Req, TOKEN_BUDGET, MAX_SEQS, KV_CAPACITY
FILES = ["trace_qwen25_72b_24h.csv", "trace_deepseek_r1_24h.csv", "trace_qwen3_32b_24h.csv"]; NAMES = ["Qwen2.5-72B", "DeepSeek-R1", "Qwen3-32B"]
DESIGNS = {"dedicated": {0: (0,), 1: (1,), 2: (2,)}, "chain": {0: (0, 1), 1: (1, 2), 2: (2, 0)}, "pooled": {0: (0,), 1: (0,), 2: (0,)}}
_C = None
def combined():
    global _C
    if _C is None:
        P = []
        for k, f in enumerate(FILES):
            tr = pd.read_csv(os.path.join(BASE, "sim", f)); tr = tr[~tr.imputed]
            P.append(np.c_[tr[["arrival_s", "input_tokens", "output_tokens"]].values.astype(float), np.full(len(tr), k)])
        C = np.vstack(P); _C = C[np.argsort(C[:, 0], kind="stable")]
    return _C
def simulate_clusters(C, pm, sizes, eligible):
    taken, reps, cl = set(), [], []
    for c, n in enumerate(sizes):
        for _ in range(n):
            r = Replica(pm, "fcfs", TOKEN_BUDGET, MAX_SEQS); r._taken = taken; r.kv_cap = KV_CAPACITY; reps.append(r); cl.append(c)
    groups = {m: [r for r, c in zip(reps, cl) if c in eligible[m]] for m in eligible}
    finished = []
    for i in range(len(C)):
        t = C[i, 0]
        for rp in reps: rp.advance(t, finished)
        rp = min(groups[int(C[i, 3])], key=lambda x: x.load_at(t))
        rp.enqueue(Req(i, t, int(C[i, 1]), max(1, int(C[i, 2]))))
    for rp in reps: rp.advance(1e12, finished)
    out = np.zeros((len(finished), 5))
    for j, r in enumerate(finished): out[j] = (r.i, r.arr, r.first - r.arr, (r.done - r.first) / max(1, r.pout - 1), r.pout)
    return out[np.argsort(out[:, 0])]
def run(job):
    design, sizes = job; C = combined()
    res = simulate_clusters(C, PerfModel(os.path.join(BASE, "prof"), 8), sizes, DESIGNS[design])
    lab = C[res[:, 0].astype(int), 3]; ok = (res[:, 2] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 1] // 3600).astype(int)
    row = dict(design=design, sizes="-".join(map(str, sizes)), gpus=8 * sum(sizes))
    worst = 1.0
    for k, nm in enumerate(NAMES):
        m = lab == k; nh = np.bincount(hr[m], minlength=24); okh = np.bincount(hr[m], weights=ok[m], minlength=24) / np.maximum(1, nh)
        w = float(okh[nh >= 200].min()); row[f"{nm} worst hour"] = round(w, 3); worst = min(worst, w)
    row["passes"] = worst >= 0.95
    return row
if __name__ == "__main__":
    J = [("dedicated", (5, 4, 4)), ("dedicated", (4, 4, 4)), ("pooled", (10,)), ("pooled", (9,))]
    for total in (10, 11, 12):
        J += [("chain", s) for s in itertools.product(range(2, 6), repeat=3) if sum(s) == total]
    print(time.strftime("%H:%M:%S"), f"{len(J)} simulations", flush=True); rows = []
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p:
        for i, r in enumerate(p.imap_unordered(run, J), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i:2d}/{len(J)} {r['design']:9s} {r['sizes']:7s} {r['gpus']:3d} GPUs -> passes {r['passes']}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(BASE, "risultati", "ext_chaining_runs.csv"), index=False)
    S = []
    for d in DESIGNS:
        ok = df[(df.design == d) & df.passes]
        best = ok.sort_values("gpus").iloc[0] if len(ok) else None
        S.append(dict(design=d, min_gpus=None if best is None else int(best.gpus), sizes=None if best is None else best.sizes))
    S = pd.DataFrame(S); base = S[S.design == "dedicated"].min_gpus.iloc[0]
    S["saving_vs_dedicated_pct"] = (100 * (1 - S.min_gpus / base)).round(1)
    S.to_csv(os.path.join(BASE, "risultati", "ext_chaining_summary.csv"), index=False); print(S.to_string(index=False), flush=True)
    print(time.strftime("%H:%M:%S"), "Done", flush=True)
