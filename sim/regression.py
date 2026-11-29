"""Confronto di regressione: routing originale (con bug) vs routing causale corretto."""
import sys, os, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import simulator as S
from perf_model import PerfModel
def job(a):
    causal, n, pol = a; S.CAUSAL_ROUTING = causal
    tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
    m = S.metrics(S.simulate(tr[["arrival_s","input_tokens","output_tokens"]].values, PerfModel("prof", 8), n, pol))
    return dict(routing="corretto" if causal else "originale", GPU=8*n, policy=pol, slo=round(100*m["slo_attainment"],3), ttft_p95=round(m["ttft_p95"],3))
if __name__ == "__main__":
    with Pool(12) as p: df = pd.DataFrame(p.map(job, [(c, n, q) for c in (False, True) for n in (3,4,5) for q in ("fcfs","spf")]))
    pv = df.pivot_table(index=["GPU","policy"], columns="routing", values=["slo","ttft_p95"]); print(pv.to_string())
    df.to_csv("risultati/regressione_routing.csv", index=False)
