"""M.4: pooling with replicas sized to each model, and GPUs reassigned between models every DT minutes.

Why: in M.1 every model runs on the 72B engine and gets whole 8-GPU replicas, and the pooled cluster lets every
replica serve every model at once (no weight loading, no limit on resident models). Small models then waste most of
a dedicated replica, which inflates the pooling gain. Here:
 - Replica size by model: the smallest of 1, 2, 4, 8 GPUs that keeps weights at or below 18 GB per GPU, the ratio of
   our 72B reference (144 GB on 8 GPUs), capped at 8; models whose weights exceed 80% of 8 H100s' memory
   (DeepSeek-V3/R1 and LongCat-Flash in FP8) get 16 GPUs, two nodes. Sizes come from the model name
   (table SIZE below); models of unknown size (fine-tunes named "Affine-*") get UNKNOWN_GPUS (4; 1 and 8 as checks).
 - Speed: iteration time of the 72B engine x s, s = active weight GB per GPU / 18, clamped to [0.25, 1.5]
   (memory-bound decode reads the active weights); KV-cache per replica 1.2M tokens x GPUs/8. Stylised, stated.
 - Dedicated: each model gets the fewest replicas of its size meeting the target in every DT-minute interval.
 - Pooled by reassignment: in each interval a model holds the replicas it needs then (0 if it has no requests), and
   the pool owns the peak over intervals of the summed GPUs. This assumes a model can be loaded within DT minutes,
   as in Aegaeon-style systems, but never lets two models share a replica.
 - Reference variant ("8gpu"): same method with every model on 8-GPU replicas at the 72B speed, i.e. M.1's setting.
Per-interval need is read from fixed-fleet runs with n = 1..n_max replicas (queues carry over between intervals).
Target: 95% on time (TTFT <= 2 s, TPOT <= 50 ms) in every interval for models with 200+ requests in the window
(or their ceiling minus one point, as in M.1); models with fewer requests need one replica while they have requests.
Same six Chutes windows and normal-prompt models as M.1 (MODE=short).
Run from the project folder: python sim/run_ext_sized_replicas.py -> risultati/ext_sized_replicas.csv (+ _runs.csv)"""
import os, sys, time, math, re
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
os.environ.setdefault("MODE", "short")
import run_ext_many_models as M
from perf_model import PerfModel
from autoscale import simulate_autoscale
from simulator import KV_CAPACITY

REF_GB_PER_GPU = 144 / 8
MAX_GB_PER_GPU = 0.8 * 80                          # weights may fill at most 80% of an H100's 80 GB
UNKNOWN_GPUS = int(os.environ.get("UNKNOWN_GPUS", 4))
DTS = (15, 5)
# name pattern -> (total params B, active params B, bytes per param)
SIZE = [(r"deepseek-v3|deepseek-r1-0528$|deepseek-r1$|deepseek-r1-0528-tee|mai-ds-r1", 671, 37, 1),
        (r"longcat-flash", 560, 27, 1), (r"gpt-oss-120b", 117, 5.1, 0.55), (r"gpt-oss-20b", 21, 3.6, 0.55),
        (r"glm-4\.5-air", 106, 12, 2), (r"qwen3-next-80b-a3b", 80, 3, 2), (r"qwen3-30b-a3b", 30, 3, 2),
        (r"r1-0528-qwen3-8b|llama-3-8b|qwen3-8b", 8, 8, 2), (r"llama-3\.2-3b", 3, 3, 2), (r"gemma-2-9b", 9, 9, 2),
        (r"gemma-3-12b|mistral-nemo", 12, 12, 2), (r"qwen3-14b", 14, 14, 2), (r"mistral-24b|mistral-small|devstral-small", 24, 24, 2),
        (r"gemma-3-27b", 27, 27, 2), (r"32b|qwq-32b", 32, 32, 2), (r"36b", 36, 36, 2), (r"70b|72b", 72, 72, 2)]


def size_of(name):
    n = name.lower()
    for pat, P, A, bpp in SIZE:
        if re.search(pat, n): return P, A, bpp, True
    return None, None, None, False


def replica_plan(name, variant):
    """GPUs per replica and speed factor for one model."""
    if variant == "8gpu": return 8, 1.0
    P, A, bpp, known = size_of(name)
    if not known:                                    # assumed class: 1 GPU = 8B, 2 = 14B, 4 = 32B, 8 = 72B dense
        P = A = {1: 8, 2: 14, 4: 32, 8: 72}[UNKNOWN_GPUS]; bpp = 2
        return UNKNOWN_GPUS, min(1.5, max(0.25, A * bpp / UNKNOWN_GPUS / REF_GB_PER_GPU))
    g = next(t for t in (1, 2, 4, 8) if P * bpp / t <= REF_GB_PER_GPU or t == 8)
    if P * bpp / g > MAX_GB_PER_GPU: g = 16          # weights do not fit on one 8-GPU node (DeepSeek-V3/R1, LongCat): two nodes
    s = min(1.5, max(0.25, A * bpp / g / REF_GB_PER_GPU))
    if A < P and os.environ.get("MOE_SPEED"): s = float(os.environ["MOE_SPEED"])   # check: MoE as slow as stated
    return g, s


class ScaledPM:
    def __init__(s, base, k): s.base, s.k = base, k
    def iter_time(s, *a, **kw): return s.k * s.base.iter_time(*a, **kw)
    def __getattr__(s, n): return getattr(s.base, n)


_PM = None
def pm():
    global _PM
    if _PM is None: _PM = PerfModel("prof", 8)
    return _PM


def interval_need(T, g, s, ceil_k, active_only, dt_list, n_cap=40):
    """For one model: per interval (for each DT), the fewest replicas meeting the target. Returns {dt: array}."""
    P = ScaledPM(pm(), s); kv = int(KV_CAPACITY * g / 8)
    t_end = T[:, 0].max() + 1
    bins = {dt: (T[:, 0] // (60 * dt)).astype(int) for dt in dt_list}
    nb = {dt: int(t_end // (60 * dt)) + 1 for dt in dt_list}
    has = {dt: np.bincount(bins[dt], minlength=nb[dt]) > 0 for dt in dt_list}
    need = {dt: np.where(has[dt], 0, 0) for dt in dt_list}
    todo = {dt: has[dt].copy() for dt in dt_list}
    if active_only:                                   # under 200 requests: one replica while active
        return {dt: has[dt].astype(int) for dt in dt_list}
    def shares(n):
        res, _ = simulate_autoscale(T[:, :3], P, "fixed", None, n0=n, n_max=max(64, n), kv_cap=kv)
        idx = res[:, 6].astype(int)
        ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
        out = {}
        for dt in dt_list:
            b = bins[dt][idx]
            cnt = np.bincount(b, minlength=nb[dt]); good = np.bincount(b, weights=ok, minlength=nb[dt])
            out[dt] = np.where(cnt > 0, good / np.maximum(cnt, 1), 1.0)
        return out
    # per-interval ceiling: very long prompts can miss the 2 s first-token limit on any fleet, so each interval is
    # held to min(95%, its share with ample capacity minus one point), the M.1 rule applied interval by interval
    amp = shares(200)
    tgt = {dt: np.minimum(M.TARGET, amp[dt] - 0.01) for dt in dt_list}
    for n in range(1, n_cap + 1):
        sh = shares(n)
        for dt in dt_list:
            share = sh[dt]
            hit = todo[dt] & (share >= tgt[dt])
            need[dt][hit] = n; todo[dt] &= ~hit
        if not any(todo[dt].any() for dt in dt_list): break
    for dt in dt_list: need[dt][todo[dt]] = n_cap   # never met within the cap (reported)
    return need


def job(j):
    w, k, variant = j
    T, f, top, ceil = M.window(w)
    if k >= len(top): return None
    S = T[T[:, 3] == k]
    if not len(S): return None
    g, s = replica_plan(top[k], variant)
    need = interval_need(S, g, s, ceil[k], len(S) < M.MIN_EVAL, DTS)
    return dict(window=w, rank=k, model=top[k], variant=variant, gpus_per_replica=g, speed=round(s, 3),
                known_size=size_of(top[k])[3], requests=len(S), **{f"need_{dt}": need[dt].tolist() for dt in DTS})


if __name__ == "__main__":
    WS = os.environ.get("WINDOWS", ",".join(M.WINDOWS)).split(","); VS = os.environ.get("VARIANTS", "sized,8gpu").split(",")
    J = [(w, k, v) for w in WS for k in range(max(M.NS)) for v in VS]
    J = sorted(J, key=lambda j: j[1])                # busiest models (longest runs) first
    rows = []
    with Pool(int(os.environ.get("POOL", 8))) as p:
        for i, r in enumerate(p.imap_unordered(job, J), 1):
            if r: rows.append(r)
            print(time.strftime("%H:%M:%S"), f"{i}/{len(J)}", r and {k: r[k] for k in ("window", "rank", "variant", "gpus_per_replica", "requests")}, flush=True)
    R = pd.DataFrame(rows); suf = "" if UNKNOWN_GPUS == 4 else f"_unknown{UNKNOWN_GPUS}"
    R.to_json(f"risultati/ext_sized_replicas_runs{suf}.json", orient="records")
    out = []
    for (w, v), G in R.groupby(["window", "variant"]):
        for N in M.NS:
            g = G[G["rank"] < N]
            for dt in DTS:
                L = max(len(x) for x in g[f"need_{dt}"])
                mat = np.array([np.pad(np.array(x) * gp, (0, L - len(x))) for x, gp in zip(g[f"need_{dt}"], g.gpus_per_replica)])
                ded = int(mat.max(axis=1).sum()); pool = int(mat.sum(axis=0).max())
                out.append(dict(window=w, variant=v, n_models=N, models=len(g), dt_min=dt, dedicated_gpus=ded, pooled_gpus=pool,
                                saving=round(1 - pool / ded, 3), unknown_size_models=int((~g.known_size).sum())))
    O = pd.DataFrame(out); O.to_csv(f"risultati/ext_sized_replicas{suf}.csv", index=False)
    print(O.groupby(["variant", "dt_min", "n_models"]).saving.describe()[["min", "50%", "max"]])
    print(O.groupby(["variant", "dt_min", "n_models"])[["dedicated_gpus", "pooled_gpus"]].median())
