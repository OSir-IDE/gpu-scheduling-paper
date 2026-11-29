"""Validation campaign: do the main results survive other assumptions and other data?
A. Autoscaling over 24 h (fixed vs. standard, forecast and clairvoyant autoscalers), 95% on time every hour:
   - Qwen2.5 reference day with a pessimistic and an optimistic GPU timing model
   - Qwen2.5 reference day on a second, independently measured engine (Llama-2-70B, Vidur H100 profiles)
   - Qwen2.5 reference day including the requests that lack token counts
   - Qwen2.5 reference day on 4-GPU replicas (finer granularity)
   - BurstGPT (Azure OpenAI GPT, real clock) typical busy / middle / quiet days, 4-GPU replicas
   - DeepSeek-R1 days in June and September (Chutes), if prepared
B. Real-clock pooling: BurstGPT chat vs. API traffic, and Azure 2023 code vs. chat traffic (same hour), fixed capacity
C. Queue order on another provider: Azure 2023 (both services, hour compressed 2x): FCFS vs. shortest-prompt-first
   vs. clairvoyant shortest-job-first, minimum fixed replicas
Run from the project folder: python sim/run_validation.py  ->  risultati/validation_runs.csv"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import simulate; from autoscale import simulate_autoscale
ENG = {"qwen": dict(prof="prof"), "qwen_pess": dict(prof="prof", attn_mult=1.5, attn_long_mult=2.0, mlp_mult=1.25),
       "qwen_opt": dict(prof="prof", attn_mult=0.8, mlp_mult=0.9), "llama2_70b": dict(prof="prof_llama2_70b", gqa_scale=1.0)}
KV = {8: 1_200_000, 4: 440_000}
_T = {}
def load(name):
    if name not in _T:
        if name == "qwen_ref":
            tr = pd.read_csv(os.path.join(BASE, "sim", "trace_qwen25_72b_24h.csv")); tr = tr[~tr.imputed]
            _T[name] = tr[["arrival_s", "input_tokens", "output_tokens"]].values.astype(float)
        else:
            _T[name] = np.load(os.path.join(BASE, "sim", "val", f"{name}.npy"))
    return _T[name]
def pm_for(eng, tp):
    e = dict(ENG[eng]); prof = e.pop("prof"); return PerfModel(os.path.join(BASE, prof), tp, **e)
def run(job):
    kind, scen, trace, eng, tp, scaler, knob, n0, scale = job
    T = load(trace); pm = pm_for(eng, tp)
    if kind == "C":
        res = simulate(T, pm, n0, scaler, demand_scale=scale)
    else:
        res, st = simulate_autoscale(T, pm, scaler, knob, cold=60.0, n0=n0, demand_scale=scale, n_max=40, gpus_per_replica=tp, kv_cap=KV[tp])
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    n_h = np.bincount(hr); ok_h = np.bincount(hr, weights=ok) / np.maximum(1, n_h)
    big = n_h >= 200
    return dict(kind=kind, scenario=scen, trace=trace, engine=eng, gpus_per_replica=tp, scaler=scaler, knob=knob, n0=n0, demand_scale=scale,
                slo=float(ok.mean()), worst_hour=float(ok_h[big].min()) if big.any() else float(ok.mean()),
                gpu_hours=None if kind == "C" else st["gpu_hours"], gpus=n0 * tp)
def grid24(scen, trace, eng="qwen", tp=8, n_fixed=range(3, 11), n0=5):
    react = [6, 8, 10, 12, 15, 20] if tp == 8 else [3, 4, 5, 6, 8, 10]
    J = [("A", scen, trace, eng, tp, "fixed", None, n, 1.0) for n in n_fixed]
    J += [("A", scen, trace, eng, tp, "reactive", k, n0, 1.0) for k in react]
    J += [("A", scen, trace, eng, tp, sc, k, n0, 1.0) for sc in ("forecast", "oracle") for k in (0.4, 0.5, 0.6, 0.7, 0.8)]
    return J
if __name__ == "__main__":
    J = []
    J += grid24("GPU timings pessimistic", "qwen_ref", "qwen_pess", n_fixed=range(4, 13), n0=7)
    J += grid24("GPU timings optimistic", "qwen_ref", "qwen_opt", n_fixed=range(3, 10))
    J += grid24("Second engine: Llama-2-70B", "qwen_ref", "llama2_70b")
    J += grid24("Incl. requests without token counts", "qwen_imputed", n_fixed=range(4, 13), n0=6)
    J += grid24("4-GPU replicas", "qwen_ref", tp=4, n_fixed=range(6, 20), n0=10)
    for d, lab in (("burst_high", "BurstGPT busy day"), ("burst_mid", "BurstGPT middle day"), ("burst_low", "BurstGPT quiet day")):
        J += grid24(lab, d, tp=4, n_fixed=range(1, 14), n0=4)
    for d, lab in (("ds_jun", "DeepSeek-R1, June"), ("ds_sep", "DeepSeek-R1, September")):
        if os.path.exists(os.path.join(BASE, "sim", "val", f"{d}.npy")): J += grid24(lab, d, n_fixed=range(2, 10), n0=4)
    for d in ("burst_conv", "burst_api", "burst_both"):
        J += [("B", "BurstGPT pooling", d, "qwen", 4, "fixed", None, n, 1.0) for n in range(1, 25)]
    for d in ("azure_code", "azure_conv", "azure_both"):
        J += [("B", "Azure 2023 pooling", d, "qwen", 4, "fixed", None, n, 2.0) for n in range(1, 17)]
    J += [("C", "Azure 2023 queue order", "azure_both", "qwen", 8, pol, None, n, 2.0) for pol in ("fcfs", "spf", "sjf_oracle") for n in range(2, 11)]
    print(time.strftime("%H:%M:%S"), f"{len(J)} simulations", flush=True)
    rows = []
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p:
        for i, r in enumerate(p.imap_unordered(run, J), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(J):
                print(time.strftime("%H:%M:%S"), f"{i:3d}/{len(J)}  last: {r['scenario']} · {r['scaler']} {r['knob'] if r['knob'] is not None else ''} {r['gpus']} GPUs -> worst hour {r['worst_hour']:.3f}", flush=True)
            if i % 50 == 0: pd.DataFrame(rows).to_csv(os.path.join(BASE, "risultati", "validation_runs.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "risultati", "validation_runs.csv"), index=False)
    print(time.strftime("%H:%M:%S"), "Done", flush=True)
