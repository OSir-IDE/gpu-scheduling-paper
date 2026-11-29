"""Extension: risk pooling with MANY models (3 to 30), the setting of Alibaba's Aegaeon.
Each window is one full row group of the Chutes trace (all models, 50-98 minutes). The N models with most GPU work are
taken with their real relative volumes; one thinning factor per window makes the busiest model carry the same
total GPU work as our Qwen2.5-72B reference window (so it needs about 5 replicas on its own). Same engine for
all models (Qwen-72B on 8xH100 replicas), so only the demand differs.
Dedicated: each model gets the fewest fixed replicas that serve >=95% of its requests on time (min. 1 replica).
Pooled: one shared cluster, fewest fixed replicas such that EVERY model with 200+ requests gets >=95% on time.
A model whose prompts are too long to meet the 2 s first-token limit on ANY fleet (ceiling below 96%) is held instead
to its ceiling minus one point, the same rule for dedicated and pooled.
MODE=short keeps only models whose 95th-percentile prompt is at most 12,000 tokens (outputs *_short.csv).
Also reports a data-only statistic: sum of per-model 1-minute peak work / peak of the summed work.
Run from the project folder: python sim/run_ext_many_models.py -> risultati/ext_many_models.csv"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import simulate_autoscale, work_coeffs
WINDOWS = ["rg1490", "rg1500", "rg1501", "rg1505", "rg3000", "rg4500"]
NS = [3, 5, 10, 20, 30]; TARGET = 0.95; MIN_EVAL = 200
MODE = os.environ.get("MODE", "all"); LONG = 12000; SUF = "" if MODE == "all" else "_short"
_PM = None; _W = {}
def pm():
    global _PM
    if _PM is None: _PM = PerfModel("prof", 8)
    return _PM
def window(w):
    """Requests of the 30 most-used models in window w: columns arrival_s, in, out, model rank (0 = busiest)."""
    if w in _W: return _W[w]
    a, b = work_coeffs(pm())
    ref = pd.read_csv("sim/trace_qwen25_72b.csv"); ref = ref[~ref.imputed]
    w_ref = float((a * ref.input_tokens + b * ref.output_tokens).sum())
    d = pd.read_parquet(f"dl/{w}_full.parquet", columns=["chute_id", "started_at", "it", "ot"])
    names = pd.read_csv("dl/chute_models.csv")[["chute_id", "name"]].drop_duplicates("chute_id")
    d = d.merge(names, on="chute_id", how="left"); d = d[(d.it > 0) & (d.ot > 0) & d.name.notna()]
    d = d.assign(i=d.it.clip(upper=32768).round(), o=d.ot.clip(upper=8192).round())
    d = d.assign(wk=a * d.i + b * d.o)
    if MODE == "short":                              # variant: only models whose prompts are not very long
        p95 = d.groupby("name").i.quantile(0.95); d = d[d.name.isin(p95[p95 <= LONG].index)]
    top = d.groupby("name").wk.sum().sort_values(ascending=False).index[:max(NS)]   # ranked by GPU work
    d = d[d.name.isin(top)]; rank = {n: k for k, n in enumerate(top)}
    t0 = d.started_at.min()
    T = np.c_[(d.started_at - t0).dt.total_seconds().values, d.i.values, d.o.values, d.name.map(rank).values].astype(float)
    wk = a * T[:, 1] + b * T[:, 2]
    f = min(1.0, w_ref / wk[T[:, 3] == 0].sum())
    T = T[np.random.default_rng(0).random(len(T)) < f]
    T = T[np.argsort(T[:, 0], kind="stable")]
    # ceiling: on-time share each model reaches with ample capacity (long prompts can miss 2 s TTFT on any fleet)
    res, _ = simulate_autoscale(T[:, :3], pm(), "fixed", None, n0=200, n_max=200)
    lab = T[res[:, 6].astype(int), 3]; ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
    ceil = {k: float(ok[lab == k].mean()) for k in range(len(top))}
    _W[w] = (T, f, list(top), ceil); return _W[w]
def passes(T, n, models, ceil):
    res, _ = simulate_autoscale(T[:, :3], pm(), "fixed", None, n0=n, n_max=max(64, n))
    lab = T[res[:, 6].astype(int), 3]
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
    gap = 1.0                                        # smallest margin over each model's target
    for k in models:
        m = lab == k
        if m.sum() >= MIN_EVAL or len(models) == 1: gap = min(gap, float(ok[m].mean()) - min(TARGET, ceil[k] - 0.01))
    return gap >= 0, gap
def min_replicas(T, models, hi, ceil):
    lo = 1
    while not passes(T, hi, models, ceil)[0]:
        lo, hi = hi + 1, hi * 2
        if hi > 200: return None
    while lo < hi:
        mid = (lo + hi) // 2
        if passes(T, mid, models, ceil)[0]: hi = mid
        else: lo = mid + 1
    return lo
def job(j):
    kind, w, x = j; T, f, top, ceil = window(w)
    if kind == "dedicated":
        if x >= len(top): return dict(kind=kind, window=w, rank=x, model=None, requests=0, replicas=0, ceiling=None)
        S = T[T[:, 3] == x]
        n = min_replicas(S, [x], 4, ceil) if len(S) else 0
        return dict(kind=kind, window=w, rank=x, model=top[x], requests=len(S), replicas=n, ceiling=round(ceil[x], 3))
    S = T[T[:, 3] < x]; models = list(range(x))
    n = min_replicas(S, models, max(2, x), ceil)
    return dict(kind=kind, window=w, n_models=x, models_available=min(x, len(top)), requests=len(S), replicas=n, thinning=round(f, 4))
def peak_stat(w):
    a, b = work_coeffs(pm()); T, f, top, _ = window(w); out = []
    mins = (T[:, 0] // 60).astype(int); wk = a * T[:, 1] + b * T[:, 2]
    for N in NS:
        m = T[:, 3] < N
        per = [np.bincount(mins[m & (T[:, 3] == k)], weights=wk[m & (T[:, 3] == k)], minlength=mins.max() + 1).max() for k in range(min(N, len(top)))]
        tot = np.bincount(mins[m], weights=wk[m], minlength=mins.max() + 1).max()
        out.append(dict(window=w, n_models=N, sum_of_peaks_over_peak_of_sum=round(sum(per) / tot, 3)))
    return out
if __name__ == "__main__":
    J = [("dedicated", w, k) for w in WINDOWS for k in range(max(NS))] + [("pooled", w, N) for w in WINDOWS for N in NS]
    J = sorted(J, key=lambda j: -(j[2] if j[0] == "pooled" else 0))      # big pooled jobs first
    rows = []
    with Pool(int(os.environ.get("POOL", 8))) as p:
        for i, r in enumerate(p.imap_unordered(job, J), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i}/{len(J)}", r, flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"risultati/ext_many_models_runs{SUF}.csv", index=False)
    ded = df[df.kind == "dedicated"]; pool = df[df.kind == "pooled"]
    stats = pd.DataFrame([s for w in WINDOWS for s in peak_stat(w)])
    out = []
    for _, r in pool.iterrows():
        d = ded[(ded.window == r.window) & (ded["rank"] < r.n_models)]
        out.append(dict(window=r.window, n_models=r.n_models, models_available=r.models_available, dedicated_gpus=8 * int(d.replicas.sum()),
                        pooled_gpus=8 * int(r.replicas), saving=round(1 - r.replicas / d.replicas.sum(), 3),
                        models_on_one_replica=int((d.replicas == 1).sum())))
    out = pd.DataFrame(out).merge(stats, on=["window", "n_models"]).sort_values(["window", "n_models"])
    out.to_csv(f"risultati/ext_many_models{SUF}.csv", index=False); print(out.to_string(index=False))
    print(out.groupby("n_models").saving.describe()[["min", "50%", "max"]])
