"""Sensitivita': cosa succede se le richieste senza token fossero richieste vere?"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import simulate, metrics
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); pm = PerfModel("prof", 8)
scen = {}
scen["A: escluse (base)"] = tr[~tr.imputed]
t = tr.copy(); t.loc[t.imputed, "input_tokens"] = 433; t.loc[t.imputed, "output_tokens"] = 1
scen["B: incluse come richieste minime (433 in, 1 out)"] = t
scen["C: incluse con token campionati (limite superiore)"] = tr
rows = []
for name, d in scen.items():
    T = d[["arrival_s","input_tokens","output_tokens"]].values
    for pol in ["fcfs", "spf"]:
        row = dict(scenario=name, policy=pol, richieste=len(T), GPU_min=">112", slo=None)
        for n in range(3, 15):
            m = metrics(simulate(T, pm, n, pol))
            if m["slo_attainment"] >= 0.95:
                row.update(GPU_min=8*n, slo=round(100*m["slo_attainment"],2)); break
        rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv("risultati/sensitivita_token_mancanti.csv", index=False)
