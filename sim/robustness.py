"""Robustezza: 4 finestre (incl. valutazione solo sulla seconda meta' di rg1500, mai usata nel tuning).
Per ogni finestra: GPU minime per politica e capacita' massima a parita' di GPU."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_model import PerfModel; from simulator import simulate, metrics
def load(w):
    if w == "rg1500 seconda meta' (test)":
        tr = pd.read_csv("sim/trace_rg1500.csv"); tr = tr[~tr.imputed]
        tr = tr[tr.arrival_s >= tr.arrival_s.max()/2].copy(); tr.arrival_s -= tr.arrival_s.min()
    else:
        tr = pd.read_csv(f"sim/trace_{w}.csv"); tr = tr[~tr.imputed]
    return tr[["arrival_s","input_tokens","output_tokens"]].values
def job(a):
    w, pol = a; T = load(w); pm = PerfModel("prof", 8); nmin = None
    for n in range(1, 25):
        if metrics(simulate(T, pm, n, pol))["slo_attainment"] >= 0.95: nmin = n; break
    def att(s): return metrics(simulate(T, pm, nmin, pol, demand_scale=s))["slo_attainment"]
    return dict(finestra=w, richieste=len(T), minuti=round(T[:,0].max()/60), policy=pol, GPU_min=8*nmin)
def cap(a):
    w, pol, n = a; T = load(w); pm = PerfModel("prof", 8); lo, hi = 0.3, 3.0
    for _ in range(9):
        mid = (lo+hi)/2
        if metrics(simulate(T, pm, n, pol, demand_scale=mid))["slo_attainment"] >= 0.95: lo = mid
        else: hi = mid
    return dict(finestra=w, policy=pol, GPU_fisse=8*n, max_demand_scale=round(lo,3))
if __name__ == "__main__":
    W = ["rg1490", "rg1501", "rg1505", "rg1500 seconda meta' (test)"]; P = ["fcfs", "spf", "sjf_oracle"]
    with Pool(12) as p: a = pd.DataFrame(p.map(job, [(w, q) for w in W for q in P]))
    print(a.pivot(index="finestra", columns="policy", values="GPU_min").to_string())
    nf = a[a.policy == "fcfs"].set_index("finestra").GPU_min // 8
    with Pool(12) as p: b = pd.DataFrame(p.map(cap, [(w, q, int(nf[w])) for w in W for q in P]))
    pv = b.pivot(index="finestra", columns="policy", values="max_demand_scale")
    pv["SPF vs FCFS %"] = (100*(pv.spf/pv.fcfs-1)).round(1); pv["oracle vs FCFS %"] = (100*(pv.sjf_oracle/pv.fcfs-1)).round(1)
    print(pv.to_string())
    a.merge(b, on=["finestra","policy"]).to_csv("risultati/robustezza_finestre.csv", index=False)
