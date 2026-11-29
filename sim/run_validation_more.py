"""Validation, second pass: wider settings where the first grid found no autoscaler setting that meets the
hourly target (more cautious autoscalers), and a wider fixed-capacity range for the day that includes requests
without token counts. Appends rows to risultati/validation_runs.csv. Run after the other validation scripts:
python sim/run_validation_more.py"""
import os, sys, time
import pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from run_validation import run
def extra(scen, trace, eng="qwen", tp=8, n0=5, react=(), util=(0.2, 0.3)):
    J = [("A", scen, trace, eng, tp, "reactive", k, n0, 1.0) for k in react]
    return J + [("A", scen, trace, eng, tp, sc, k, n0, 1.0) for sc in ("forecast", "oracle") for k in util]
if __name__ == "__main__":
    J = []
    J += extra("GPU timings pessimistic", "qwen_ref", "qwen_pess", n0=7, react=(3, 4, 5))
    J += extra("GPU timings optimistic", "qwen_ref", "qwen_opt")
    J += extra("4-GPU replicas", "qwen_ref", tp=4, n0=10, react=(2,))
    for d, lab in (("burst_high", "BurstGPT busy day"), ("burst_mid", "BurstGPT middle day"), ("burst_low", "BurstGPT quiet day")):
        J += extra(lab, d, tp=4, n0=4)
    J += [("A", "Incl. requests without token counts", "qwen_imputed", "qwen", 8, "fixed", None, n, 1.0) for n in range(14, 41, 2)]
    J += extra("Incl. requests without token counts", "qwen_imputed", n0=6, react=(3, 4, 5))
    for d in ("azure_code", "azure_conv", "azure_both"):   # 8-GPU replicas: long code prompts need faster prefill
        J += [("B", "Azure 2023 pooling, 8-GPU replicas", d, "qwen", 8, "fixed", None, n, 2.0) for n in range(1, 11)]
    print(time.strftime("%H:%M:%S"), f"{len(J)} simulations", flush=True); rows = []
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p:
        for i, r in enumerate(p.imap_unordered(run, J), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i:2d}/{len(J)} {r['scenario']} · {r['scaler']} {r['knob'] if r['knob'] is not None else ''} {r['gpus']} GPUs -> worst hour {r['worst_hour']:.3f}", flush=True)
    f = os.path.join(BASE, "risultati", "validation_runs.csv")
    pd.concat([pd.read_csv(f), pd.DataFrame(rows)], ignore_index=True).to_csv(f, index=False)
    print(time.strftime("%H:%M:%S"), "Done", flush=True)
