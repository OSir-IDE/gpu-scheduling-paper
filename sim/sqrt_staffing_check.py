"""Cross-field test: does the square-root safety-staffing rule of call centres (Halfin & Whitt, 1981;
servers = R + beta*sqrt(R), R = offered load) predict the GPU fleet our simulator needs, and hence the pooling gain?

R for a set of models = its GPU work (replica-seconds, same cost coefficients as the simulator) per second, measured
at the busiest L-minute block of the window (L = 1, 5, 15, or the whole window). One parameter beta (and the block
length) is fitted on the DEDICATED clusters only (one model each, normal-prompt variant), then used out of sample to
predict the POOLED clusters of 3-30 models. Replicas are whole: n = ceil(R + beta*sqrt(R)), at least 1.
Inputs: dl/{window}_full.parquet, risultati/ext_many_models_runs_short.csv. Output: risultati/sqrt_staffing_check.csv
Run from the project folder: python sim/sqrt_staffing_check.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from perf_model import PerfModel
from autoscale import work_coeffs
WINDOWS = ["rg1490", "rg1500", "rg1501", "rg1505", "rg3000", "rg4500"]; NS = [3, 5, 10, 20, 30]; LONG = 12000
a, b = work_coeffs(PerfModel("prof", 8))
ref = pd.read_csv("sim/trace_qwen25_72b.csv"); ref = ref[~ref.imputed]; w_ref = float((a * ref.input_tokens + b * ref.output_tokens).sum())
names = pd.read_csv("dl/chute_models.csv")[["chute_id", "name"]].drop_duplicates("chute_id")
runs = pd.read_csv("risultati/ext_many_models_runs_short.csv")
BLOCKS = [60, 300, 900, None]


def loads(w):
    """Peak load R (replicas) per block length for each single model and each top-N set, after the same thinning."""
    d = pd.read_parquet(f"dl/{w}_full.parquet", columns=["chute_id", "started_at", "it", "ot"]).merge(names, on="chute_id", how="left")
    d = d[(d.it > 0) & (d.ot > 0) & d.name.notna()]
    d = d.assign(wk=a * d.it.clip(upper=32768).round() + b * d.ot.clip(upper=8192).round())
    p95 = d.groupby("name").it.quantile(0.95); d = d[d.name.isin(p95[p95 <= LONG].index)]
    top = list(d.groupby("name").wk.sum().sort_values(ascending=False).index[:30]); d = d[d.name.isin(top)]
    f = min(1.0, w_ref / d[d.name == top[0]].wk.sum())      # expected thinning, as in run_ext_many_models.py
    t = (d.started_at - d.started_at.min()).dt.total_seconds().values; wk = d.wk.values * f
    rank = d.name.map({n: k for k, n in enumerate(top)}).values; dur = t.max() + 1
    def disp(mask):
        x = np.bincount((t[mask] // 60).astype(int), weights=wk[mask], minlength=int(dur // 60) + 1) / 60
        return max(1.0, x.var() / max(x.mean(), 1e-9))
    def peak(mask, B):
        if B is None: return wk[mask].sum() / dur
        return np.bincount((t[mask] // B).astype(int), weights=wk[mask]).max() / B
    out = []
    for B in BLOCKS:
        for k in range(len(top)): out.append(dict(window=w, kind="dedicated", key=k, block=B or 0, R=peak(rank == k, B), z=disp(rank == k)))
        for N in NS: out.append(dict(window=w, kind="pooled", key=N, block=B or 0, R=peak(rank < N, B), z=disp(rank < N)))
    return out


L = pd.DataFrame([r for w in WINDOWS for r in loads(w)])
ded = runs[runs.kind == "dedicated"][["window", "rank", "replicas"]].rename(columns={"rank": "key"})
pol = runs[runs.kind == "pooled"][["window", "n_models", "replicas"]].rename(columns={"n_models": "key"})
ded["kind"], pol["kind"] = "dedicated", "pooled"
obs = pd.concat([ded, pol]); obs = obs[obs.replicas > 0]
df = L.merge(obs, on=["window", "kind", "key"])
pred = lambda R, beta: np.maximum(1, np.ceil(R + beta * np.sqrt(R)))
best = None
for B in sorted(df.block.unique()):
    dd = df[(df.kind == "dedicated") & (df.block == B)]
    for beta in np.arange(0, 4.01, 0.05):
        err = np.abs(pred(dd.R.values, beta) - dd.replicas.values).mean()
        if best is None or err < best[0]: best = (err, B, beta)
err, B, beta = best
print(f"fitted on dedicated clusters: block {B or 'whole window'} s, beta {beta:.2f}, mean abs error {err:.2f} replicas")
pp = df[(df.kind == "pooled") & (df.block == B)].copy(); pp["pred"] = pred(pp.R.values, beta)
dd = df[(df.kind == "dedicated") & (df.block == B)].copy(); dd["pred"] = pred(dd.R.values, beta)
rows = []
for _, r in pp.iterrows():
    sub = dd[(dd.window == r.window) & (dd.key < r.key)]
    rows.append(dict(window=r.window, n_models=int(r.key), sim_pooled=int(r.replicas), rule_pooled=int(r.pred),
                     sim_saving=round(1 - r.replicas / sub.replicas.sum(), 3),
                     rule_saving=round(1 - r.pred / sub.pred.sum(), 3)))
out = pd.DataFrame(rows).sort_values(["window", "n_models"])
out["block_s"], out["beta"] = B, round(beta, 2)
out.to_csv("risultati/sqrt_staffing_check.csv", index=False)
print(out.to_string(index=False))
print("pooled replicas: mean abs error", round((out.sim_pooled - out.rule_pooled).abs().mean(), 2),
      "| within one replica", int(((out.sim_pooled - out.rule_pooled).abs() <= 1).sum()), "of", len(out))
print("saving correlation", round(np.corrcoef(out.sim_saving, out.rule_saving)[0, 1], 2))
print(out.groupby("n_models")[["sim_saving", "rule_saving"]].median())

# ---- Test 2: the same rule fitted on pools of 3 and 5 models (any block length), tested on pools of 10, 20, 30.
# (A Hayward peakedness variant, n = R + beta*sqrt(z*R), was tried and dropped: per-minute load is under-dispersed
# after averaging, so z = 1 and it equals the plain rule.)
predz = lambda R, z, beta: np.maximum(1, np.ceil(R + beta * np.sqrt(z * R)))
res = []
for rule, fn in (("square root (Poisson)", lambda d, be: pred(d.R.values, be)),):
    bst = None
    for Bk in sorted(df.block.unique()):
        tr = df[(df.kind == "pooled") & (df.block == Bk) & (df.key <= 5)]
        for be in np.arange(0, 6.01, 0.05):
            e = np.abs(fn(tr, be) - tr.replicas.values).mean()
            if bst is None or e < bst[0]: bst = (e, Bk, be)
    e, Bk, be = bst
    te = df[(df.kind == "pooled") & (df.block == Bk) & (df.key >= 10)].copy(); te["pred"] = fn(te, be)
    # savings vs simulated dedicated clusters
    dsum = {(w, N): runs[(runs.kind == "dedicated") & (runs.window == w) & (runs["rank"] < N)].replicas.sum() for w in WINDOWS for N in NS}
    te["sim_saving"] = [1 - r.replicas / dsum[(r.window, r.key)] for r in te.itertuples()]
    te["rule_saving"] = [1 - r.pred / dsum[(r.window, r.key)] for r in te.itertuples()]
    res.append(dict(rule=rule, block_s=Bk or "whole", beta=round(be, 2), train_mae=round(e, 2),
                    test_mae_replicas=round((te.pred - te.replicas).abs().mean(), 2),
                    test_within_1=f"{int(((te.pred - te.replicas).abs() <= 1).sum())}/{len(te)}",
                    test_saving_corr=round(np.corrcoef(te.sim_saving, te.rule_saving)[0, 1], 2),
                    test_median_saving_sim=round(te.sim_saving.median(), 3), test_median_saving_rule=round(te.rule_saving.median(), 3)))
R2 = pd.DataFrame(res); R2.to_csv("risultati/sqrt_staffing_rules.csv", index=False); print(R2.to_string(index=False))
