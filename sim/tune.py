"""Tuning della politica workload-aware SOLO sulla prima meta' della finestra (train),
per evitare di scegliere i parametri sugli stessi dati della valutazione."""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, "sim")
import simulator as S
from perf_model import PerfModel
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
T = tr[["arrival_s","input_tokens","output_tokens"]].values
half = T[:,0].max()/2; TR = T[T[:,0] < half]
pm = PerfModel("prof", 8)
rows = []
for n in [2, 3]:   # nella meta' train servono meno repliche: testiamo i livelli 'stressati'
  base = S.metrics(S.simulate(TR, pm, n, "fcfs", token_budget=2048))["slo_attainment"]
  for pol, b, rt in itertools.product(["spf","fcfs"], [512, 768, 1024, 1536, 2048, "a60", "a80"], ["count","tokens"]):
    if isinstance(b, str):
        S.ADAPTIVE_TARGET_S = int(b[1:])/1000; S._TAB_CACHE.clear(); bb = "adaptive"
    else: bb = b
    m = S.metrics(S.simulate(TR, pm, n, pol, token_budget=bb, routing=rt))
    rows.append((n, pol, b, rt, round(m["slo_attainment"]-base, 4), round(m["slo_attainment"],4)))
df = pd.DataFrame(rows, columns=["N","policy","budget","routing","delta_vs_base","attain"])
print(df.sort_values(["N","delta_vs_base"], ascending=[True, False]).groupby("N").head(6).to_string(index=False))
print("\nmedia delta su N:", df.groupby(["policy","budget","routing"]).delta_vs_base.mean().sort_values(ascending=False).head(5).to_string())
