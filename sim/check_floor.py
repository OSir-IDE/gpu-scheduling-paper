"""Does a minimum-replica floor (standard practice: minReplicas) rescue the realistic autoscalers?"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import metrics; from autoscale import simulate_autoscale
W = {"rg1500": "trace_qwen25_72b.csv", "rg1505": "trace_rg1505.csv", "rg1490": "trace_rg1490.csv", "rg1501": "trace_rg1501.csv"}
NS = {"rg1500": 5, "rg1505": 3, "rg1490": 4, "rg1501": 5}
def job(j):
    w, sc, k, fl = j
    tr = pd.read_csv("sim/" + W[w]); tr = tr[~tr.imputed]; T = tr[["arrival_s","input_tokens","output_tokens"]].values
    r, st = simulate_autoscale(T, PerfModel("prof", 8), sc, k, cold=60.0, n0=NS[w], n_min=fl)
    return dict(window=w, scaler=sc, knob=k, floor=fl, slo=metrics(r)["slo_attainment"], gpu_h=st["gpu_hours"], static_gpu_h=8*NS[w]*st["hours"])
if __name__ == "__main__":
    J = [(w, sc, k, NS[w] + d) for w in W for d in (-2, -1) for sc, ks in [("reactive", [20, 30, 40, 60, 80, 120]), ("token_aware", [0.5, 0.6, 0.7, 0.8, 0.9])] for k in ks if NS[w] + d >= 1]
    with Pool(18) as p: df = pd.DataFrame(p.map(job, J))
    ok = df[df.slo >= 0.95].sort_values("gpu_h").groupby(["window", "scaler"]).head(1)
    ok["saving_pct"] = (100 * (1 - ok.gpu_h / ok.static_gpu_h)).round(1)
    print(ok.round(3).sort_values(["window", "scaler"]).to_string(index=False))
    df.to_csv("risultati/autoscale_floor_check.csv", index=False)
