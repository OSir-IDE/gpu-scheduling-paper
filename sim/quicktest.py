import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import simulate, metrics
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
T = tr[["arrival_s","input_tokens","output_tokens"]].values
T = T[T[:,0] < 900]  # primi 15 minuti
pm = PerfModel("prof", 8)
for pol in ["fcfs","spf"]:
    t=time.time(); r = simulate(T, pm, 6, pol); print(pol, len(r), {k: round(v,3) for k,v in metrics(r).items()}, f"{time.time()-t:.1f}s")
