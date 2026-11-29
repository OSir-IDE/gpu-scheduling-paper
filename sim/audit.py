"""Audit: le politiche prendono decisioni diverse? Quanto si accodano le richieste? Si toccano i limiti?"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from simulator import simulate, metrics
from policies import POLICIES, SHORT
tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
T = tr[["arrival_s","input_tokens","output_tokens"]].values
pm = PerfModel("prof", 8); rows = []
for n in [3, 4, 5]:
    res = {}
    for (name, kw), sh in list(zip(POLICIES.items(), SHORT))[1:]:
        r, st = simulate(T, pm, n, return_stats=True, **kw); res[sh] = r; m = metrics(r)
        w = r[:, 5]
        rows.append(dict(GPU=8*n, policy=sh, slo=round(100*m["slo_attainment"],2), goodput_rps=round(m["goodput_rps"],2),
            ttft_p95=round(m["ttft_p95"],2), ttft_p99=round(float(np.quantile(r[:,1],.99)),2),
            queued_pct=round(100*(w > 1e-9).mean(),1), wait_p95_s=round(float(np.quantile(w,.95)),3), wait_p99_s=round(float(np.quantile(w,.99)),2),
            reordered_pct_of_admissions=round(100*st["reordered"]/st["pops"],2),
            iters_with_queue_pct=round(100*st["iters_with_queue"]/st["iters"],1),
            blocked_kv=st["blocked_kv"], blocked_maxseqs=st["blocked_seqs"]))
    a, b = res["Continuous FCFS"], res["Workload-aware SPF"]
    d = np.abs(a[:,1]-b[:,1]) > 1e-6
    print(f"GPU={8*n}: richieste con TTFT diversa FCFS vs SPF = {100*d.mean():.1f}%; "
          f"mediana |delta TTFT| tra queste = {np.median(np.abs(a[d,1]-b[d,1])):.3f}s; "
          f"richieste che passano da fuori-SLO a dentro-SLO con SPF = {((a[:,1]>2)&(b[:,1]<=2)).sum()}, viceversa = {((a[:,1]<=2)&(b[:,1]>2)).sum()}")
df = pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv("risultati/audit_scheduling.csv", index=False)
