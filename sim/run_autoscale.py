"""Extension 1 experiment: cheapest GPU-hours that meet the SLO (>=95% of requests with
TTFT <= 2 s and TPOT <= 50 ms), static provisioning vs three autoscalers.
Grid: 4 April windows x cold start {60 s, 180 s} x knob sweep. Run from the project folder:
    python sim/run_autoscale.py
Outputs in risultati/: autoscale_runs.csv (every run), autoscale_best.csv (cheapest per case),
autoscale_timeline_rg1500.csv (replicas over time for the best settings)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import metrics; from autoscale import simulate_autoscale

TARGET = 0.95
WINDOWS = {"rg1500 (reference)": "trace_qwen25_72b.csv", "rg1490": "trace_rg1490.csv",
           "rg1501": "trace_rg1501.csv", "rg1505": "trace_rg1505.csv"}
KNOBS = {"reactive": [6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40, 50, 60, 80],
         "token_aware": [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)],
         "oracle": [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]}
COLDS = [60.0, 180.0]
_T = {}

def trace(w):
    if w not in _T:
        tr = pd.read_csv(os.path.join(BASE, "sim", WINDOWS[w])); tr = tr[~tr.imputed]
        _T[w] = tr[["arrival_s", "input_tokens", "output_tokens"]].values
    return _T[w]

def run(job):
    w, scaler, knob, cold, n0 = job
    pm = PerfModel(os.path.join(BASE, "prof"), 8)
    res, st = simulate_autoscale(trace(w), pm, scaler, knob, cold=cold, n0=n0)
    m = metrics(res)
    return dict(window=w, scaler=scaler, knob=knob, cold_s=cold, n0=n0, slo=m["slo_attainment"],
                ttft_p95=m["ttft_p95"], gpu_hours=st["gpu_hours"], hours=st["hours"],
                avg_gpus=st["gpu_hours"] / st["hours"], peak_gpus=8 * st["peak_replicas"])

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)

if __name__ == "__main__":
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2)) as p:
        # 1) static provisioning: smallest fixed N per window
        log("Step 1/3  static provisioning: smallest fixed number of replicas per window")
        static = p.map(run, [(w, "fixed", None, 60.0, n) for w in WINDOWS for n in range(2, 13)])
        sdf = pd.DataFrame(static)
        n_static = {}
        for w in WINDOWS:
            ok = sdf[(sdf.window == w) & (sdf.slo >= TARGET)]
            n_static[w] = int(ok.n0.min() if len(ok) else 12)
            row = sdf[(sdf.window == w) & (sdf.n0 == n_static[w])].iloc[0]
            log(f"   {w:20s} static: {8*n_static[w]:3d} GPUs  {row.gpu_hours:6.1f} GPU-h  SLO {row.slo:.3f}")
        # 2) autoscalers: knob sweep
        jobs = [(w, sc, k, c, n_static[w]) for w in WINDOWS for sc in KNOBS for k in KNOBS[sc] for c in COLDS]
        log(f"Step 2/3  autoscalers: {len(jobs)} simulations on {p._processes} processes")
        rows = []
        for i, r in enumerate(p.imap_unordered(run, jobs), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                log(f"   {i:4d}/{len(jobs)} done  (last: {r['window']}, {r['scaler']}, knob {r['knob']}, cold {r['cold_s']:.0f}s -> SLO {r['slo']:.3f}, {r['gpu_hours']:.1f} GPU-h)")
    df = pd.concat([sdf, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(os.path.join(BASE, "risultati", "autoscale_runs.csv"), index=False)
    # 3) cheapest setting that meets the SLO, per window x cold x scaler
    log("Step 3/3  cheapest setting that meets the SLO")
    best = []
    for w in WINDOWS:
        st = sdf[(sdf.window == w) & (sdf.n0 == n_static[w])].iloc[0]
        for c in COLDS:
            best.append(dict(window=w, cold_s=c, scaler="static", knob=8 * n_static[w], slo=st.slo, gpu_hours=st.gpu_hours,
                             avg_gpus=st.avg_gpus, peak_gpus=8 * n_static[w], saving_vs_static_pct=0.0))
            for sc in KNOBS:
                ok = df[(df.window == w) & (df.scaler == sc) & (df.cold_s == c) & (df.slo >= TARGET)]
                if len(ok):
                    b = ok.sort_values("gpu_hours").iloc[0]
                    best.append(dict(window=w, cold_s=c, scaler=sc, knob=b.knob, slo=b.slo, gpu_hours=b.gpu_hours,
                                     avg_gpus=b.avg_gpus, peak_gpus=b.peak_gpus,
                                     saving_vs_static_pct=100 * (1 - b.gpu_hours / st.gpu_hours)))
                else:
                    best.append(dict(window=w, cold_s=c, scaler=sc, knob=None, slo=None, gpu_hours=None,
                                     avg_gpus=None, peak_gpus=None, saving_vs_static_pct=None))
    bdf = pd.DataFrame(best); bdf.to_csv(os.path.join(BASE, "risultati", "autoscale_best.csv"), index=False)
    piv = bdf.pivot_table(index=["window", "cold_s"], columns="scaler", values="saving_vs_static_pct").round(1)
    print("\nGPU-hour saving vs static provisioning (%), at >=95% SLO:\n" + piv.to_string(), flush=True)
    # timeline for the reference window, best settings, cold 60 s
    pm = PerfModel(os.path.join(BASE, "prof"), 8); w = "rg1500 (reference)"; tl = []
    for sc in KNOBS:
        b = bdf[(bdf.window == w) & (bdf.cold_s == 60.0) & (bdf.scaler == sc)].iloc[0]
        if b.knob is None or pd.isna(b.knob): continue
        _, st = simulate_autoscale(trace(w), pm, sc, b.knob, cold=60.0, n0=n_static[w])
        for t, billed, active, *_ in st["timeline"]:
            tl.append(dict(scaler=sc, t_min=t / 60, gpus_billed=8 * billed, gpus_active=8 * active))
    T = trace(w); minute = (T[:, 0] // 60).astype(int)
    dem = pd.DataFrame(dict(m=minute, tin=T[:, 1], tout=T[:, 2])).groupby("m").sum()
    pd.DataFrame(tl).to_csv(os.path.join(BASE, "risultati", "autoscale_timeline_rg1500.csv"), index=False)
    dem.to_csv(os.path.join(BASE, "risultati", "autoscale_demand_rg1500.csv"))
    log(f"Done in {time.time() - t0:.0f}s. Results in risultati/autoscale_*.csv")
