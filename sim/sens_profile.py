"""Sensitivita' al modello di prestazioni: varia i coefficienti fuori/dentro dominio e verifica
se cambia (a) il fabbisogno GPU e (b) il confronto FCFS vs SPF. SLO separato per richieste corte/lunghe."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_model import PerfModel; from simulator import simulate, metrics
SCEN = {"base": {}, "attention >4k x0.5": dict(attn_long_mult=0.5), "attention >4k x2": dict(attn_long_mult=2.0),
        "attention >4k x3": dict(attn_long_mult=3.0), "attention tutta x1.5": dict(attn_mult=1.5),
        "MLP x1.25": dict(mlp_mult=1.25), "nessuna correzione GQA (decode x8)": dict(gqa_scale=1.0),
        "pessimistico: att x1.5, >4k x2, MLP x1.25": dict(attn_mult=1.5, attn_long_mult=2.0, mlp_mult=1.25)}
def load():
    tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
    return tr[["arrival_s","input_tokens","output_tokens"]].values
def att(r, T, mask=None):
    ok = (r[:,1] <= 2.0) & ((r[:,3] <= 0.05) | (r[:,4] <= 1))
    return ok.mean() if mask is None else ok[mask].mean()
def job(a):
    name, pol = a; T = load(); pm = PerfModel("prof", 8, **SCEN[name]); long = (T[:,1] + T[:,2]) > 4096
    nmin = next(n for n in range(1, 40) if att(simulate(T, pm, n, pol), T) >= 0.95)
    r = simulate(T, pm, nmin, pol)
    lo, hi = 0.3, 3.0
    for _ in range(9):
        mid = (lo + hi)/2
        if att(simulate(T, pm, 5, pol, demand_scale=mid), T) >= 0.95: lo = mid
        else: hi = mid
    return dict(scenario=name, policy=pol, GPU_min=8*nmin, slo_corte_pct=round(100*att(r, T, ~long),2), slo_lunghe_pct=round(100*att(r, T, long),2),
                capacita_40GPU=round(lo, 3))
if __name__ == "__main__":
    with Pool(16) as p: df = pd.DataFrame(p.map(job, [(s, q) for s in SCEN for q in ("fcfs","spf")]))
    df.to_csv("risultati/sensitivita_profili.csv", index=False)
    g = df.pivot(index="scenario", columns="policy", values=["GPU_min","capacita_40GPU"])
    g[("SPF vs FCFS %","")] = (100*(g[("capacita_40GPU","spf")]/g[("capacita_40GPU","fcfs")] - 1)).round(1)
    print(g.reindex(list(SCEN)).to_string())
    print(df[["scenario","policy","slo_corte_pct","slo_lunghe_pct"]].to_string(index=False))
