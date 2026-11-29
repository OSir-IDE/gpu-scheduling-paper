"""Esperimento principale: N minimo di repliche (8xH100 ciascuna) che rispetta lo SLO
(TTFT<=2s e TPOT<=50ms per >=95% delle richieste) per politica e crescita della domanda.
Eseguito in parallelo (un processo per combinazione domanda x politica)."""
import sys, os, time, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_model import PerfModel; from simulator import simulate, metrics; from policies import POLICIES, SHORT
TARGET = 0.95; GPUS_PER_REPLICA = 8; N_MAX = {"Statico (FIFO)": 64}
def load():
    tr = pd.read_csv("sim/trace_qwen25_72b.csv"); tr = tr[~tr.imputed]
    return tr[["arrival_s","input_tokens","output_tokens"]].values
def job(args):
    scale, short, kw = args
    T = load(); pm = PerfModel("prof", 8); rows = []; found = None
    for n in range(2, N_MAX.get(short, 30) + 1, 4 if short == "Statico (FIFO)" else 1):
        m = metrics(simulate(T, pm, n, demand_scale=scale, **kw))
        rows.append(dict(scale=scale, policy=short, N=n, **{k: float(v) for k, v in m.items()}))
        with open("risultati/progress.log", "a") as f: f.write(f"x{scale} {short} N={n} attain={m['slo_attainment']:.3f}\n")
        if m["slo_attainment"] >= TARGET and found is None: found = n
        if found and n >= found + 1: break
    return rows, dict(scale=scale, policy=short, N_min=found, GPU=found*GPUS_PER_REPLICA if found else None)
if __name__ == "__main__":
    jobs = [(s, sh, kw) for s in [1.0, 1.25, 1.5, 2.0] for (nm, kw), sh in zip(POLICIES.items(), SHORT) if not (sh == "Statico (FIFO)" and s > 1.0)]
    with Pool(min(len(jobs), max(1, os.cpu_count() - 2))) as p: out = p.map(job, jobs)
    pd.DataFrame([r for rows, _ in out for r in rows]).to_csv("risultati/sim_curve.csv", index=False)
    res = pd.DataFrame([x for _, x in out]); res.to_csv("risultati/sim_N_min.csv", index=False)
    print(res.pivot(index="policy", columns="scale", values="GPU").to_string())
