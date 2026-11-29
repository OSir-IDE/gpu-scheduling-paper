"""Figure 6 and table: 24-hour GPU-hour savings vs fixed provisioning, by traffic day (model) and autoscaler.
Run from the project folder after run_other_models.ps1: python sim/summary_models.py"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "risultati"
DAYS = [("", "Qwen2.5-72B\n(Apr, reference)"), ("deepseek_r1", "DeepSeek-R1\n(Apr)"), ("qwen3_32b", "Qwen3-32B\n(Sep)"), ("gemma3_12b", "Gemma-3-12B\n(Jun)")]
SC = [("reactive", "Standard autoscaler", "#d97706"), ("token_aware", "Token-aware autoscaler", "#2563eb"), ("oracle", "Clairvoyant autoscaler", "#059669")]
# peak-to-trough ratio of hourly GPU work, from the traces
import sys; sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import work_coeffs
a, b = work_coeffs(PerfModel("prof", 8))
rows = []
for tag, label in DAYS:
    f = os.path.join(R, f"autoscale24_best{'_' + tag if tag else ''}.csv")
    if not os.path.exists(f): continue
    best = pd.read_csv(f)
    tr = pd.read_csv(f"sim/trace_{tag}_24h.csv" if tag else "sim/trace_qwen25_72b_24h.csv"); tr = tr[~tr.imputed]
    hw = (a * tr.input_tokens + b * tr.output_tokens).groupby(tr.arrival_s // 3600).sum()
    ratio = hw.max() / hw.min()
    for cold in (60.0, 180.0):
        st = best[(best.cold_s == cold) & (best.scaler == "static")].iloc[0]
        for sc, _, _ in SC:
            r = best[(best.cold_s == cold) & (best.scaler == sc)].iloc[0]
            rows.append(dict(day=label.replace("\n", " "), tag=tag or "qwen25_72b", cold_s=cold, scaler=sc, peak_to_trough=round(ratio, 1),
                             static_gpus=int(st.knob), static_gpu_hours=round(st.gpu_hours, 1),
                             gpu_hours=None if pd.isna(r.gpu_hours) else round(r.gpu_hours, 1),
                             saving_pct=None if pd.isna(r.saving_vs_static_pct) else round(r.saving_vs_static_pct, 1)))
df = pd.DataFrame(rows); df.to_csv(os.path.join(R, "autoscale24_models_summary.csv"), index=False)
print(df[df.cold_s == 60].pivot_table(index=["day", "peak_to_trough", "static_gpus"], columns="scaler", values="saving_pct").to_string())
days = [d for d in df.day.unique()]
fig, ax = plt.subplots(figsize=(8.4, 3.8))
x = np.arange(len(days))
for j, (sc, lab, col) in enumerate(SC):
    v = [df[(df.day == d) & (df.cold_s == 60) & (df.scaler == sc)].saving_pct.iloc[0] for d in days]
    xs = x + (j - 1) * 0.26
    ax.bar(xs, [0 if pd.isna(t) else max(t, -100) for t in v], width=0.24, color=col, label=lab)
    for xx, t in zip(xs, v):
        if pd.isna(t): ax.text(xx, 2, "×", ha="center", va="bottom", color=col)
        else: ax.text(xx, max(t, -100) + (1.5 if t >= 0 else -1.5), f"{t:+.0f}%", ha="center", va="bottom" if t >= 0 else "top", fontsize=7, color=col)
ratios = [df[df.day == d].peak_to_trough.iloc[0] for d in days]
ax.set_xticks(x); ax.set_xticklabels([f"{d}\npeak/trough ×{r:g}" for d, r in zip([l for _, l in DAYS if (l.replace(chr(10), ' ') in days)], ratios)], fontsize=8)
ax.axhline(0, color="#111827", lw=.8); ax.set_ylabel("GPU-hour saving vs.\nfixed provisioning (%)"); ax.set_ylim(-110, 65)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
ax.set_title("The saving depends on how much demand swings over the day: large swings pay, flat demand saves nothing or costs more\n24 hours of each model's traffic on the same simulated cluster · 60 s start · 95% of requests on time in every hour", fontsize=8.5, loc="left")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(R, "fig6_autoscale_by_model.png"), dpi=200)
print("written fig6_autoscale_by_model.png")
