import sys, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import simulate, metrics; from policies import POLICIES
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
T = tr[["arrival_s","input_tokens","output_tokens"]].values
pm = PerfModel("prof", 8)
for n in [3,4,5]:
  for name, kw in list(POLICIES.items()) + [("ablation: fcfs+adaptive", dict(policy="fcfs", token_budget="adaptive", routing="count")), ("ablation: spf+adaptive count", dict(policy="spf", token_budget="adaptive", routing="count"))]:
    m = metrics(simulate(T, pm, n, **kw))
    print(n, name[:40], {k: round(float(v),3) for k,v in m.items() if k in ("slo_attainment","fail_ttft","fail_tpot","ttft_p95","tpot_p50_ms")}, flush=True)
