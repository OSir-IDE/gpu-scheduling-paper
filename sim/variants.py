import sys, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import simulate, metrics
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
T = tr[["arrival_s","input_tokens","output_tokens"]].values
pm = PerfModel("prof", 8)
for n in [3,4]:
  for pol in ["fcfs","spf"]:
    for b in [256,512,1024,2048]:
      for ms in [256, 48]:
        m = metrics(simulate(T, pm, n, pol, token_budget=b, max_seqs=ms))
        print(n, pol, "budget",b,"maxseq",ms, {k: round(float(v),3) for k,v in m.items() if k in ("slo_attainment","fail_ttft","fail_tpot","ttft_p95","tpot_p50_ms")}, flush=True)
