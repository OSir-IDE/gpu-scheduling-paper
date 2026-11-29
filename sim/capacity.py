"""Capacita' a parita' di GPU: massimo fattore di domanda sostenibile (SLO >= 95%),
trovato con ricerca binaria. Misura piu' fine del numero minimo di repliche."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_model import PerfModel; from simulator import simulate, metrics
KV = {8: 1_200_000, 4: 440_000}
def trace(scen):
    tr = pd.read_csv("sim/trace_qwen25_72b.csv")
    if scen == "base": tr = tr[~tr.imputed]
    elif scen == "minime":
        tr.loc[tr.imputed, "input_tokens"] = 433; tr.loc[tr.imputed, "output_tokens"] = 1
    return tr[["arrival_s","input_tokens","output_tokens"]].values
def job(c):
    T = trace(c["scen"]); pm = PerfModel("prof", c["tp"])
    def att(scale):
        r = simulate(T, pm, c["n"], c["pol"], demand_scale=scale, kv_cap=KV[c["tp"]])
        return metrics(r, c["ttft"], c["tpot"])["slo_attainment"]
    lo, hi = 0.3, 3.0
    for _ in range(9):
        mid = (lo + hi)/2
        if att(mid) >= 0.95: lo = mid
        else: hi = mid
    return dict(c, max_demand_scale=round(lo, 3))
if __name__ == "__main__":
    C = []
    for pol in ["fcfs", "spf", "sjf_oracle"]:
        C += [dict(case="TP8 x5 (40 GPU), SLO base", scen="base", tp=8, n=5, pol=pol, ttft=2.0, tpot=0.05),
              dict(case="TP4 x10 (40 GPU), SLO base", scen="base", tp=4, n=10, pol=pol, ttft=2.0, tpot=0.05),
              dict(case="TP8 x5, SLO stretto (TTFT 0.5s, TPOT 30ms)", scen="base", tp=8, n=5, pol=pol, ttft=0.5, tpot=0.03),
              dict(case="TP8 x5, SLO largo (TTFT 5s, TPOT 100ms)", scen="base", tp=8, n=5, pol=pol, ttft=5.0, tpot=0.10),
              dict(case="TP8 x5, +0.34s overhead rete su TTFT", scen="base", tp=8, n=5, pol=pol, ttft=2.0-0.34, tpot=0.05),
              dict(case="TP8 x8 (64 GPU), richieste mancanti incluse come minime", scen="minime", tp=8, n=8, pol=pol, ttft=2.0, tpot=0.05)]
    with Pool(18) as p: out = p.map(job, C)
    df = pd.DataFrame(out)
    piv = df.pivot(index="case", columns="pol", values="max_demand_scale")
    piv["guadagno SPF vs FCFS %"] = (100*(piv.spf/piv.fcfs - 1)).round(1)
    piv["guadagno oracle vs FCFS %"] = (100*(piv.sjf_oracle/piv.fcfs - 1)).round(1)
    print(piv.to_string()); piv.to_csv("risultati/capacita_parita_GPU.csv")
