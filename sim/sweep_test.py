import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import simulate, metrics
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
T = tr[["arrival_s","input_tokens","output_tokens"]].values
pm = PerfModel("prof", 8)
print("osservato: TTFT p50 %.2f p95 %.2f | e2e p50 %.2f" % (tr.obs_ttft_s.median(), tr.obs_ttft_s.quantile(.95), tr.obs_latency_s.median()))
m = tr.obs_latency_s > 0; tp = (tr.obs_latency_s - tr.obs_ttft_s)/(tr.output_tokens-1).clip(lower=1)
print("osservato TPOT p50 ms:", round(1000*tp[tr.output_tokens>1].median(),1))
for n in [2,3,4,5,6,8]:
    for pol in ["fcfs","spf","sjf_oracle"]:
        t=time.time(); r = simulate(T, pm, n, pol)
        print(n, pol, {k: round(float(v),3) for k,v in metrics(r).items()}, f"{time.time()-t:.0f}s", flush=True)
