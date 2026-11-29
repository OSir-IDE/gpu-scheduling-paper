"""Secondo e terzo workload (altri mesi/modelli) serviti dallo STESSO setup Qwen2.5-72B su 8xH100:
test della dipendenza della conclusione FCFS~SPF dalla forma del traffico (arrivi, lunghezze),
NON una simulazione di Qwen3-32B o Gemma-3-12B sul loro hardware reale."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_model import PerfModel; from simulator import simulate, metrics
W = {"Qwen3-32B, settembre (rg4500)": "sim/trace_qwen3_32b_sett.csv", "Gemma-3-12B, giugno (rg3000)": "sim/trace_gemma3_12b_giu.csv"}
def load(w):
    t = pd.read_csv(W[w]); t = t[~t.imputed]; return t[["arrival_s","input_tokens","output_tokens"]].values
def att(T, pm, n, pol, s=1.0): return metrics(simulate(T, pm, n, pol, demand_scale=s))["slo_attainment"]
def job(a):
    w, pol = a; T = load(w); pm = PerfModel("prof", 8)
    lo, hi = 1, 128                      # ricerca binaria sul numero di repliche
    while lo < hi:
        mid = (lo + hi)//2
        if att(T, pm, mid, pol) >= 0.95: hi = mid
        else: lo = mid + 1
    return dict(workload=w, policy=pol, richieste=len(T), GPU_min=8*lo, N=lo)
def cap(a):
    w, pol, n = a; T = load(w); pm = PerfModel("prof", 8); lo, hi = 0.3, 3.0
    for _ in range(8):
        mid = (lo + hi)/2
        if att(T, pm, n, pol, mid) >= 0.95: lo = mid
        else: hi = mid
    return dict(workload=w, policy=pol, capacita=round(lo, 3))
if __name__ == "__main__":
    P = ["fcfs", "spf", "sjf_oracle"]
    with Pool(6) as p: a = pd.DataFrame(p.map(job, [(w, q) for w in W for q in P]))
    print(a.to_string(index=False), flush=True)
    nf = a[a.policy == "fcfs"].set_index("workload").N
    with Pool(6) as p: b = pd.DataFrame(p.map(cap, [(w, q, int(nf[w])) for w in W for q in P]))
    r = a.merge(b, on=["workload","policy"]); r.to_csv("risultati/secondo_workload.csv", index=False)
    pv = r.pivot(index="workload", columns="policy", values="capacita")
    pv["SPF vs FCFS %"] = (100*(pv.spf/pv.fcfs - 1)).round(1); pv["oracle vs FCFS %"] = (100*(pv.sjf_oracle/pv.fcfs - 1)).round(1)
    print(pv.to_string())
