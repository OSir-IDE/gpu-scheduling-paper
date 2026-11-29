"""Validation, extra days: DeepSeek-R1 traffic on a June and a September day (Chutes), same 24-hour grid as
run_validation.py. Appends its rows to risultati/validation_runs.csv. Run after run_validation.py has finished:
python sim/run_validation_ds.py"""
import os, sys, time
import pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from run_validation import run, grid24
if __name__ == "__main__":
    J = grid24("DeepSeek-R1, June", "ds_jun", n_fixed=range(2, 10), n0=4) + grid24("DeepSeek-R1, September", "ds_sep", n_fixed=range(2, 10), n0=4)
    print(time.strftime("%H:%M:%S"), f"{len(J)} simulations", flush=True); rows = []
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p:
        for i, r in enumerate(p.imap_unordered(run, J), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i:2d}/{len(J)} {r['scenario']} · {r['scaler']} {r['knob'] if r['knob'] is not None else ''} {r['gpus']} GPUs -> worst hour {r['worst_hour']:.3f}", flush=True)
    f = os.path.join(BASE, "risultati", "validation_runs.csv")
    pd.concat([pd.read_csv(f), pd.DataFrame(rows)], ignore_index=True).to_csv(f, index=False)
    print(time.strftime("%H:%M:%S"), "Done", flush=True)
