"""External check on a second provider: Alibaba's production Model-as-a-Service fleet (cluster-trace-v2026-maas,
Zheng et al., ATC 2026), one week at 5-minute resolution (days 140-146), over 100,000 GPUs.

The trace has no requests, so the simulator cannot run on it. It has, per instance and 5 minutes, the allocated GPU
equivalents and their SM utilisation. We use busy GPUs = allocated x SM utilisation as a proxy for the capacity each
model needs, and measure:
 A. the statistical part of the pooling gain (as M.3 on Chutes): sum of per-model peak busy GPUs / peak of their sum,
    for the top N models by busy GPU-hours and for random sets of N among the top 200 (online and all workloads);
 B. how allocation follows use: weekly peak/trough of allocated vs busy GPUs, and the average busy share of allocation.
Inputs: dl/alibaba_summary/model_5min.parquet if present (else rebuilt from the raw trace: dl/alibaba_maas/instance_daily/*.parquet (instance -> model mapping), dl/alibaba_maas/instance_week_5min/*.parquet)
Outputs: risultati/alibaba_pooling.csv, risultati/alibaba_fleet.csv
Run from the project folder: python sim/alibaba_pooling.py"""
import glob, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
D = "dl/alibaba_maas"
import os
SUM = "dl/alibaba_summary/model_5min.parquet"   # 28 MB summary kept after the raw archives are deleted
if os.path.exists(SUM) and not glob.glob(f"{D}/instance_week_5min/*.parquet"):
    A = pd.read_parquet(SUM)
else:
    # 1. instance -> model mapping for the trace week
    maps = []
    for f in sorted(glob.glob(f"{D}/instance_daily/*.parquet")):
        t = pq.read_table(f, columns=["day", "instance_id", "model_id", "workload"])
        t = t.filter(pc.and_(pc.greater_equal(t["day"], 140), pc.less_equal(t["day"], 146)))
        if t.num_rows: maps.append(t.to_pandas()[["instance_id", "model_id", "workload"]].drop_duplicates())
    M = pd.concat(maps).drop_duplicates("instance_id")
    print("instances in the week:", len(M), "models:", M.model_id.nunique())
    # 2. per model and 5-minute window: allocated and busy GPU equivalents
    agg = []
    for f in sorted(glob.glob(f"{D}/instance_week_5min/*.parquet")):
        w = pq.read_table(f, columns=["instance_id", "time_s", "gpu_count", "sm_util"]).to_pandas()
        w = w.merge(M, on="instance_id", how="inner")
        w["busy"] = w.gpu_count * w.sm_util.fillna(0).clip(0, 100) / 100
        agg.append(w.groupby(["model_id", "workload", "time_s"], as_index=False)[["gpu_count", "busy"]].sum())
        print(f, len(w), flush=True)
    A = pd.concat(agg).groupby(["model_id", "workload", "time_s"], as_index=False)[["gpu_count", "busy"]].sum()
    A.to_parquet("dl/alibaba_summary/model_5min.parquet")                     # intermediate, small; lets us delete the raw archives later

rows, rng = [], np.random.default_rng(0)
for wl in ("online", "all"):
    S = A if wl == "all" else A[A.workload == "online"]
    B = S.pivot_table(index="time_s", columns="model_id", values="busy", aggfunc="sum").fillna(0)
    order = B.sum().sort_values(ascending=False).index
    ratio = lambda cols: B[cols].max().sum() / B[cols].sum(axis=1).max()
    for N in (3, 5, 10, 20, 30, 100, len(order)):
        top = list(order[:N]); r_top = ratio(top)
        pool = list(order[:200]); draws = [ratio(list(rng.choice(pool, N, replace=False))) for _ in range(50)] if N <= 100 else [r_top]
        rows.append(dict(workload=wl, n_models=N, top_ratio=round(r_top, 3), top_stat_gain=round(1 - 1 / r_top, 3),
                         random_median_ratio=round(float(np.median(draws)), 3), random_stat_gain=round(1 - 1 / float(np.median(draws)), 3)))
P = pd.DataFrame(rows); P.to_csv("risultati/alibaba_pooling.csv", index=False); print(P.to_string(index=False))

F = []
for wl in ("online", "offline", "all"):
    S = A if wl == "all" else A[A.workload == wl]
    T = S.groupby("time_s")[["gpu_count", "busy"]].sum()
    per = S.groupby("model_id").agg(alloc_max=("gpu_count", "max"), alloc_min=("gpu_count", "min"), busy_max=("busy", "max"), busy_mean=("busy", "mean"), alloc_mean=("gpu_count", "mean"))
    big = per[per.alloc_mean >= 8]                           # models with at least one 8-GPU server on average
    F.append(dict(workload=wl, models=len(per), models_8plus=len(big), alloc_gpus_mean=round(T.gpu_count.mean()), busy_gpus_mean=round(T.busy.mean()),
                  busy_share_of_alloc=round(T.busy.sum() / T.gpu_count.sum(), 3),
                  fleet_alloc_peak_over_trough=round(T.gpu_count.max() / T.gpu_count.min(), 2), fleet_busy_peak_over_trough=round(T.busy.max() / max(T.busy.min(), 1e-9), 2),
                  median_model_alloc_peak_over_trough=round(float((big.alloc_max / big.alloc_min.clip(lower=1e-9)).median()), 2),
                  median_model_busy_peak_over_mean=round(float((big.busy_max / big.busy_mean.clip(lower=1e-9)).median()), 2),
                  median_model_alloc_mean_over_busy_peak=round(float((big.alloc_mean / big.busy_max.clip(lower=1e-9)).median()), 2)))
F = pd.DataFrame(F); F.to_csv("risultati/alibaba_fleet.csv", index=False); print(F.T.to_string())
