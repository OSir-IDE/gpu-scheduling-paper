"""Extension 1 on a 24-hour window (Qwen2.5-72B, 19-20 April of the normalised trace clock).
Target (stricter than the short windows, because a daily average hides bad peak hours): >=95% of requests within
TTFT <= 2 s and TPOT <= 50 ms in EVERY hour that has at least 200 requests. The daily-average criterion is reported too.
Run from the project folder: python sim/run_autoscale_24h.py
Optional argument TAG runs another model's day: python sim/run_autoscale_24h.py deepseek_r1 (reads sim/trace_TAG_24h.csv).
Outputs in risultati/: autoscale24_runs.csv, autoscale24_best.csv, animation_data_24h.json, fig5_autoscale_24h.png
(with _TAG before the extension when a TAG is given)."""
import sys as _s
TAG = _s.argv[1] if len(_s.argv) > 1 else ""
SFX = f"_{TAG}" if TAG else ""
TRACE = f"trace_{TAG}_24h.csv" if TAG else "trace_qwen25_72b_24h.csv"
import json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import metrics; from autoscale import simulate_autoscale

TARGET = 0.95
KNOBS = {"reactive": [5, 6, 8, 10, 12, 15, 20, 26, 35, 50],
         "token_aware": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
         "oracle": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
COLDS = [60.0, 180.0]
LABELS = {"static": "Fixed provisioning", "reactive": "Standard autoscaler", "token_aware": "Token-aware autoscaler", "oracle": "Clairvoyant autoscaler"}
_T = None

def trace():
    global _T
    if _T is None:
        tr = pd.read_csv(os.path.join(BASE, "sim", TRACE)); tr = tr[~tr.imputed]
        _T = tr[["arrival_s", "input_tokens", "output_tokens"]].values
    return _T

def run(job):
    scaler, knob, cold, n0 = job
    res, st = simulate_autoscale(trace(), PerfModel(os.path.join(BASE, "prof"), 8), scaler, knob, cold=cold, n0=n0)
    m = metrics(res)
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1)); hr = (res[:, 0] // 3600).astype(int)
    n_h = np.bincount(hr); ok_h = np.bincount(hr, weights=ok) / np.maximum(1, n_h)
    worst = float(ok_h[n_h >= 200].min())
    return dict(scaler=scaler, knob=knob, cold_s=cold, n0=n0, slo=m["slo_attainment"], worst_hour=worst,
                hours_below=int(((ok_h < TARGET) & (n_h >= 200)).sum()), gpu_hours=st["gpu_hours"],
                hours=st["hours"], peak_gpus=8 * st["peak_replicas"])

def passes(d): return (d.slo >= TARGET) & (d.worst_hour >= TARGET)

def log(msg): print(time.strftime("%H:%M:%S"), msg, flush=True)

if __name__ == "__main__":
    t0 = time.time(); T = trace()
    log(f"24-hour trace {TRACE}: {len(T):,} requests with token counts")
    with Pool(int(os.environ.get("POOL", max(1, os.cpu_count() - 2)))) as p:
        log("Step 1/3  fixed provisioning: smallest constant number of replicas")
        sdf = pd.DataFrame(p.map(run, [("fixed", None, 60.0, n) for n in range(2, 17)]))
        for r in sdf.itertuples(): log(f"   {8*r.n0:3d} GPUs  day {r.slo:.3f}  worst hour {r.worst_hour:.3f}  {r.gpu_hours:7.1f} GPU-h")
        ok = sdf[passes(sdf)]; n_static = int(ok.n0.min()) if len(ok) else 16
        okd = sdf[sdf.slo >= TARGET]; n_static_daily = int(okd.n0.min()) if len(okd) else 16
        log(f"   daily-average criterion alone would accept {8*n_static_daily} GPUs")
        log(f"   -> fixed provisioning needs {8*n_static} GPUs")
        jobs = [(sc, k, c, n_static) for sc in KNOBS for k in KNOBS[sc] for c in COLDS]
        log(f"Step 2/3  autoscalers: {len(jobs)} simulations")
        rows = []
        for i, r in enumerate(p.imap_unordered(run, jobs), 1):
            rows.append(r); log(f"   {i:3d}/{len(jobs)}  {r['scaler']:11s} knob {r['knob']:<5} cold {r['cold_s']:.0f}s -> day {r['slo']:.3f}, worst hour {r['worst_hour']:.3f}, {r['gpu_hours']:7.1f} GPU-h")
    df = pd.concat([sdf, pd.DataFrame(rows)], ignore_index=True); df.to_csv(os.path.join(BASE, "risultati", f"autoscale24_runs{SFX}.csv"), index=False)
    st = sdf[sdf.n0 == n_static].iloc[0]; best = []
    for c in COLDS:
        std = sdf[sdf.n0 == n_static_daily].iloc[0]
        best.append(dict(cold_s=c, scaler="static", knob=8 * n_static, slo=st.slo, worst_hour=st.worst_hour, gpu_hours=st.gpu_hours, peak_gpus=8 * n_static,
                         saving_vs_static_pct=0.0, daily_only_gpu_hours=std.gpu_hours, daily_only_saving_pct=0.0))
        for sc in KNOBS:
            sub = df[(df.scaler == sc) & (df.cold_s == c)]
            ok = sub[passes(sub)]; okd = sub[sub.slo >= TARGET]
            dg = okd.sort_values("gpu_hours").iloc[0].gpu_hours if len(okd) else None
            ds = None if dg is None else 100 * (1 - dg / std.gpu_hours)
            if len(ok):
                b = ok.sort_values("gpu_hours").iloc[0]
                best.append(dict(cold_s=c, scaler=sc, knob=b.knob, slo=b.slo, worst_hour=b.worst_hour, gpu_hours=b.gpu_hours, peak_gpus=b.peak_gpus,
                                 saving_vs_static_pct=100 * (1 - b.gpu_hours / st.gpu_hours), daily_only_gpu_hours=dg, daily_only_saving_pct=ds))
            else:
                best.append(dict(cold_s=c, scaler=sc, knob=None, slo=None, worst_hour=None, gpu_hours=None, peak_gpus=None, saving_vs_static_pct=None,
                                 daily_only_gpu_hours=dg, daily_only_saving_pct=ds))
    bdf = pd.DataFrame(best); bdf.to_csv(os.path.join(BASE, "risultati", f"autoscale24_best{SFX}.csv"), index=False)
    log("Step 3/3  best settings, timelines and figure")
    print(bdf.round(2).to_string(index=False), flush=True)
    # timelines (one point per minute) for the animation, cold start 60 s
    pm = PerfModel(os.path.join(BASE, "prof"), 8); minute = (T[:, 0] // 60).astype(int); M = int(minute.max()) + 1
    demand = dict(req=np.bincount(minute, minlength=M).tolist(),
                  tok_in=np.bincount(minute, weights=T[:, 1], minlength=M).round().astype(int).tolist(),
                  tok_out=np.bincount(minute, weights=T[:, 2], minlength=M).round().astype(int).tolist())
    pol = {}
    for sc in ["static", "reactive", "token_aware", "oracle"]:
        b = bdf[(bdf.cold_s == 60.0) & (bdf.scaler == sc)].iloc[0]
        if sc != "static" and (b.knob is None or pd.isna(b.knob)): continue
        res, s = simulate_autoscale(T, pm, "fixed" if sc == "static" else sc, None if sc == "static" else float(b.knob), cold=60.0, n0=n_static)
        okr = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
        m_ok = np.bincount(minute, weights=okr, minlength=M) / np.maximum(1, np.bincount(minute, minlength=M))
        tl = s["timeline"]; keep = np.searchsorted(tl[:, 0], np.arange(1, M + 1) * 60.0, side="right") - 1; keep = np.clip(keep, 0, len(tl) - 1)
        tl = tl[keep]
        pol[sc] = dict(label=LABELS[sc], knob=None if sc == "static" else float(b.knob), gpu_hours=round(s["gpu_hours"], 1), slo=round(float(okr.mean()), 4),
                       t=(np.arange(1, M + 1) * 60.0).tolist(), active=tl[:, 2].astype(int).tolist(), starting=tl[:, 3].astype(int).tolist(),
                       draining=tl[:, 4].astype(int).tolist(), inflight=tl[:, 5].astype(int).tolist(), ontime_by_min=np.round(m_ok, 4).tolist())
        log(f"   {sc:12s} {s['gpu_hours']:7.1f} GPU-h  on time {okr.mean():.3f}")
    out = dict(window="Qwen2.5-72B, Harvard/Chutes trace, 24 hours (19-20 April, normalised clock)", minutes=M, tick_s=60,
               gpus_per_replica=8, cold_start_s=60, n_static=n_static, demand=demand, policies=pol)
    with open(os.path.join(BASE, "risultati", f"animation_data_24h{SFX}.json"), "w") as f: json.dump(out, f, separators=(",", ":"))
    # figure 5
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = {"static": "#6b7280", "reactive": "#d97706", "token_aware": "#2563eb", "oracle": "#059669"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6]))
    hrs = np.arange(M) / 60
    a1.fill_between(hrs, np.convolve(np.array(demand["tok_in"]) / 1e6, np.ones(10) / 10, "same"), color="#94a3b8", alpha=.6, lw=0)
    a1.set_ylabel("Million input tokens\nper minute (10-min avg)")
    a1.set_title(f"24 hours of {TAG or 'qwen25_72b'} traffic on the Qwen-72B / 8xH100 engine", fontsize=10, loc="left")
    for sc, p_ in pol.items():
        a2.step(np.array(p_["t"]) / 3600, 8 * (np.array(p_["active"]) + np.array(p_["starting"]) + np.array(p_["draining"])), where="post",
                color=C[sc], lw=1.3 if sc != "static" else 2, label=f"{p_['label']} ({p_['gpu_hours']} GPU-h, {100*p_['slo']:.1f}% on time)")
    a2.set_ylabel("GPUs billed"); a2.set_xlabel("Hour of the 24-hour window")
    a2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    for a in (a1, a2): a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e5e7eb", lw=.6)
    fig.tight_layout(); fig.savefig(os.path.join(BASE, "risultati", (f"fig5_autoscale_24h{SFX}.png")), dpi=200)
    log(f"Done in {time.time() - t0:.0f}s")
