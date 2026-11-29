"""Build 24-hour traces for other models (traffic-shape test on the same Qwen-72B/H100 engine).
Each day's traffic is randomly thinned so that its busiest hour carries the same GPU work as the busiest hour
of the Qwen2.5-72B reference day. Only the shape of demand over the day differs, not its size.
GPU work per request = a * input tokens + b * output tokens, with a and b from the performance model.
Run from the project folder: python sim/build_model_traces.py"""
import glob, os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import work_coeffs
a, b = work_coeffs(PerfModel("prof", 8))
MODELS = {  # tag: (folder, label, window start)
    "deepseek_r1": ("dl/m_deepseek_r1", "DeepSeek-R1 (April)", "1970-04-19 20:00"),
    "gemma3_12b": ("dl/m_gemma3_12b", "Gemma-3-12B (June)", "1970-06-22 23:00"),
    "qwen3_32b": ("dl/m_qwen3_32b", "Qwen3-32B (September)", "1970-09-08 00:00"),
}
ref = pd.read_csv("sim/trace_qwen25_72b_24h.csv"); ref = ref[~ref.imputed]
ref_peak = (ref.assign(w=a*ref.input_tokens + b*ref.output_tokens, h=(ref.arrival_s//3600)).groupby("h").w.sum()).max()
info = {"qwen25_72b": dict(label="Qwen2.5-72B (April, reference)", requests=len(ref), sample=1.0)}
for tag, (folder, label, start) in MODELS.items():
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{folder}/rg*.parquet"))]).drop_duplicates().sort_values("started_at")
    t0 = pd.Timestamp(start); t1 = t0 + pd.Timedelta(hours=24)
    df = df[(df.started_at >= t0) & (df.started_at < t1)]
    ok = (df.it > 0) & (df.ot > 0); d = df[ok]
    tr = pd.DataFrame({"arrival_s": (d.started_at - t0).dt.total_seconds().values,
                       "input_tokens": d.it.clip(upper=32768).round().astype(int).values,
                       "output_tokens": d.ot.clip(upper=8192).round().astype(int).values})
    w = a*tr.input_tokens + b*tr.output_tokens
    peak = w.groupby(tr.arrival_s//3600).sum().max()
    f = min(1.0, ref_peak / peak)
    keep = np.random.default_rng(0).random(len(tr)) < f
    out = tr[keep].reset_index(drop=True); out["imputed"] = False
    out.to_csv(f"sim/trace_{tag}_24h.csv", index=False)
    hours = out.groupby(out.arrival_s//3600).size()
    info[tag] = dict(label=label, raw_requests=int(len(tr)), share_without_tokens=round(float((~ok).mean()), 3), sample=round(f, 4),
                     requests=int(len(out)), hours_covered=int((hours > 0).sum()),
                     input_p50=float(out.input_tokens.median()), output_p50=float(out.output_tokens.median()),
                     peak_to_trough_hourly_work=round(float(w[keep].groupby(out.arrival_s.values//3600).sum().max() / max(1e-9, w[keep].groupby(out.arrival_s.values//3600).sum().min())), 1))
    print(tag, info[tag], flush=True)
json.dump(info, open("risultati/model_traces_info.json", "w"), indent=2)
