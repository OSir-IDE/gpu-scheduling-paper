"""P.6: the three-model pooling of P.1 (Qwen2.5-72B, DeepSeek-R1, Qwen3-32B days) without a shared replica.
GPUs are reassigned between the three models every DT minutes (60 and 15); each replica serves one model at a time.
Per model and interval: the fewest replicas giving 95% on time in that interval (intervals with 200+ requests, as in
P.1's "every hour with 200+ requests"; fewer requests: one replica while active; long-prompt ceiling as in M.4).
Dedicated = each model's peak over intervals; pooled = peak over intervals of the summed GPUs.
Variants: "8gpu" (all on the 72B engine, 8-GPU replicas: P.1's setting) and "sized" (replica size and speed by model,
as in M.4: Qwen3-32B on 4 GPUs, DeepSeek-R1 on 8 at the speed of its 37B active parameters).
Run from the project folder: python sim/run_pool3_hourly.py -> risultati/ext_pool3_hourly.csv"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
import run_ext_sized_replicas as S
from autoscale import simulate_autoscale
from simulator import KV_CAPACITY
DAYS = {"Qwen/Qwen2.5-72B-Instruct": "sim/trace_qwen25_72b_24h.csv", "deepseek-ai/DeepSeek-R1": "sim/trace_deepseek_r1_24h.csv",
        "Qwen/Qwen3-32B": "sim/trace_qwen3_32b_24h.csv"}
DTS = (60, 15); MIN_REQ = 200; TARGET = 0.95


def load(f):
    d = pd.read_csv(f); d = d[~d.imputed] if "imputed" in d else d
    return np.c_[d.arrival_s.values, d.input_tokens.values, d.output_tokens.values].astype(float)


def job(j):
    name, variant = j[:2]; DS = j[2] if len(j) > 2 else 1.0; T = load(DAYS[name]); g, s = S.replica_plan(name, variant)
    P = S.ScaledPM(S.pm(), s); kv = int(KV_CAPACITY * g / 8)
    bins = {dt: (T[:, 0] / DS // (60 * dt)).astype(int) for dt in DTS}; nb = {dt: bins[dt].max() + 1 for dt in DTS}
    cnt = {dt: np.bincount(bins[dt], minlength=nb[dt]) for dt in DTS}
    def shares(n):
        res, _ = simulate_autoscale(T[:, :3], P, "fixed", None, n0=n, n_max=max(64, n), kv_cap=kv, demand_scale=DS)
        idx = res[:, 6].astype(int); ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
        return {dt: np.bincount(bins[dt][idx], weights=ok, minlength=nb[dt]) / np.maximum(cnt[dt], 1) for dt in DTS}
    amp = shares(80); tgt = {dt: np.minimum(TARGET, amp[dt] - 0.01) for dt in DTS}
    need = {dt: (cnt[dt] > 0).astype(int) for dt in DTS}          # intervals under MIN_REQ: one replica while active
    todo = {dt: cnt[dt] >= MIN_REQ for dt in DTS}
    for n in range(1, 81):
        sh = shares(n)
        for dt in DTS:
            hit = todo[dt] & (sh[dt] >= tgt[dt]); need[dt][hit] = n; todo[dt] &= ~hit
        if not any(todo[dt].any() for dt in DTS): break
    return dict(model=name, variant=variant, gpus_per_replica=g, speed=round(s, 3), requests=len(T),
                **{f"need_{dt}": (need[dt] * g).tolist() for dt in DTS})


def demand_test():
    """P.7: does the pooling gain hold as demand grows? Same test at 1x, 1.5x and 2x demand (arrivals compressed)."""
    J = [(m, v, ds) for m in DAYS for v in ("8gpu", "sized") for ds in (1.0, 1.5, 2.0)]
    with Pool(6) as p: R = pd.DataFrame(p.map(job, J)).assign(demand=[j[2] for j in J])
    out = []
    for (v, ds), G in R.groupby(["variant", "demand"]):
        for dt in DTS:
            L = max(len(x) for x in G[f"need_{dt}"]); mat = np.array([np.pad(x, (0, L - len(x))) for x in G[f"need_{dt}"]])
            ded, pool = int(mat.max(axis=1).sum()), int(mat.sum(axis=0).max())
            out.append(dict(variant=v, demand=ds, dt_min=dt, dedicated_gpus=ded, pooled_gpus=pool, saving=round(1 - pool / ded, 3)))
    O = pd.DataFrame(out); O.to_csv("risultati/ext_pool3_demand.csv", index=False); print(O.to_string(index=False))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "demand":
    demand_test()
elif __name__ == "__main__":
    J = [(m, v) for m in DAYS for v in ("8gpu", "sized")]
    with Pool(6) as p: R = pd.DataFrame(p.map(job, J))
    SUF = os.environ.get("SUF", ""); R.to_json(f"risultati/ext_pool3_hourly_runs{SUF}.json", orient="records")
    out = []
    for v, G in R.groupby("variant"):
        for dt in DTS:
            L = max(len(x) for x in G[f"need_{dt}"]); mat = np.array([np.pad(x, (0, L - len(x))) for x in G[f"need_{dt}"]])
            ded, pool = int(mat.max(axis=1).sum()), int(mat.sum(axis=0).max())
            out.append(dict(variant=v, dt_min=dt, dedicated_gpus=ded, per_model=mat.max(axis=1).tolist(), pooled_gpus=pool, saving=round(1 - pool / ded, 3)))
    O = pd.DataFrame(out); O.to_csv(f"risultati/ext_pool3_hourly{SUF}.csv", index=False); print(O.to_string(index=False))
