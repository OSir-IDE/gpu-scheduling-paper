"""Extension 5 (service level) and summaries of extensions 2 (forecast) and 5 (start-up time).
Uses the runs already made: autoscale24_runs*.csv (four model days) and ext_forecast_cold_runs.csv.
Service level: cheapest GPU-hours meeting 90%, 95% or 99% of requests on time in every hour (and over the day).
Outputs (risultati/): ext_service_target.csv, ext_forecast_summary.csv, ext_coldstart.csv,
fig8_forecast.png, fig9_coldstart.png, fig10_service_target.png"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "risultati")
DAYS = {"qwen25_72b": ("autoscale24_runs.csv", "Qwen2.5-72B (ref.)"), "deepseek_r1": ("autoscale24_runs_deepseek_r1.csv", "DeepSeek-R1"),
        "qwen3_32b": ("autoscale24_runs_qwen3_32b.csv", "Qwen3-32B"), "gemma3_12b": ("autoscale24_runs_gemma3_12b.csv", "Gemma-3-12B")}
LAB = {"fixed": "Fixed GPUs", "reactive": "Standard autoscaler", "token_aware": "Token-aware autoscaler", "forecast": "Forecast autoscaler (Holt)", "oracle": "Clairvoyant autoscaler"}
COL = {"fixed": "#6b7280", "reactive": "#d97706", "token_aware": "#2563eb", "forecast": "#7c3aed", "oracle": "#059669"}
ext = pd.read_csv(os.path.join(R, "ext_forecast_cold_runs.csv"))
runs = []
for day, (f, _) in DAYS.items():
    d = pd.read_csv(os.path.join(R, f)); d["day"] = day; runs.append(d)
    e = ext[(ext.day == day) & (ext.exp == "forecast")].copy()
    if len(e): runs.append(e)
cold_ext = ext[ext.exp == "cold"].copy()
allr = pd.concat(runs + [cold_ext], ignore_index=True)
allr["cold_s"] = allr.cold_s.fillna(60.0)

def best(sub, tau):
    ok = sub[(sub.slo >= tau) & (sub.worst_hour >= tau)]
    return ok.gpu_hours.min() if len(ok) else np.nan

# --- forecast summary (cold 60 s and 180 s), every day where it ran
fr = []
for day, (_, lab) in DAYS.items():
    for cold in (60.0, 180.0):
        st = best(allr[(allr.day == day) & (allr.scaler == "fixed")], 0.95)
        for sc in ("reactive", "token_aware", "forecast", "oracle"):
            g = best(allr[(allr.day == day) & (allr.scaler == sc) & (allr.cold_s == cold)], 0.95)
            fr.append(dict(day=lab, cold_s=cold, scaler=sc, gpu_hours=None if np.isnan(g) else round(g, 1),
                           saving_pct=None if np.isnan(g) else round(100 * (1 - g / st), 1)))
fdf = pd.DataFrame(fr); fdf.to_csv(os.path.join(R, "ext_forecast_summary.csv"), index=False)
print("FORECAST (saving vs fixed, 95% every hour):\n", fdf.pivot_table(index=["day", "cold_s"], columns="scaler", values="saving_pct").to_string())

# --- start-up time sweep, Qwen2.5 reference day
q = allr[allr.day == "qwen25_72b"]
st_q = best(q[q.scaler == "fixed"], 0.95)
cs = []
for cold in (10.0, 30.0, 60.0, 120.0, 180.0, 300.0):
    for sc in ("reactive", "forecast", "oracle"):
        g = best(q[(q.scaler == sc) & (q.cold_s == cold)], 0.95)
        cs.append(dict(cold_s=cold, scaler=sc, gpu_hours=None if np.isnan(g) else round(g, 1), saving_pct=None if np.isnan(g) else round(100 * (1 - g / st_q), 1)))
cdf = pd.DataFrame(cs); cdf.to_csv(os.path.join(R, "ext_coldstart.csv"), index=False)
print("\nSTART-UP TIME (Qwen2.5 day, saving vs fixed):\n", cdf.pivot_table(index="cold_s", columns="scaler", values="saving_pct").to_string())

# --- service target 90/95/99, cold 60 s
sv = []
for day, (_, lab) in DAYS.items():
    d = allr[(allr.day == day) & (allr.cold_s == 60.0)]
    for tau in (0.90, 0.95, 0.99):
        for sc in ("fixed", "reactive", "token_aware", "forecast", "oracle"):
            g = best(d[d.scaler == sc], tau)
            sv.append(dict(day=lab, target=tau, scaler=sc, gpu_hours=None if np.isnan(g) else round(g, 1)))
sdf = pd.DataFrame(sv); sdf.to_csv(os.path.join(R, "ext_service_target.csv"), index=False)
print("\nSERVICE TARGET (GPU-hours per day, cheapest that meets it):\n", sdf.pivot_table(index=["day", "target"], columns="scaler", values="gpu_hours").to_string())

# --- figures
fig, ax = plt.subplots(figsize=(8.4, 3.6)); days = [DAYS[d][1] for d in DAYS if d in set(ext.day)]
x = np.arange(len(days)); scs = ["reactive", "forecast", "oracle"]
for j, sc in enumerate(scs):
    v = [fdf[(fdf.day == d) & (fdf.cold_s == 60) & (fdf.scaler == sc)].saving_pct.iloc[0] for d in days]
    xs = x + (j - 1) * 0.26
    ax.bar(xs, [0 if pd.isna(t) else max(t, -100) for t in v], 0.24, color=COL[sc], label=LAB[sc])
    for xx, t in zip(xs, v):
        ax.text(xx, (2 if pd.isna(t) else t + 1.5 if t >= 0 else max(t, -100) - 2), "×" if pd.isna(t) else f"{t:+.0f}%", ha="center", va="bottom" if (pd.isna(t) or t >= 0) else "top", fontsize=7, color=COL[sc])
ax.axhline(0, color="#111827", lw=.8); ax.set_xticks(x); ax.set_xticklabels(days, fontsize=8); ax.set_ylim(-110, 65)
ax.set_ylabel("GPU-hour saving vs.\nfixed provisioning (%)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
ax.set_title("A realistic forecast (Holt smoothing) vs. reacting and vs. a perfect forecast\n24 h · 60 s start · 95% on time every hour", fontsize=9, loc="left")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(R, "fig8_forecast.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.4, 3.6))
for sc in ("reactive", "forecast", "oracle"):
    d = cdf[cdf.scaler == sc]
    ax.plot(d.cold_s, d.saving_pct, "o-", color=COL[sc], label=LAB[sc], lw=2)
ax.axhline(0, color="#111827", lw=.8); ax.set_xscale("log"); ax.set_xticks([10, 30, 60, 120, 180, 300]); ax.set_xticklabels(["10 s", "30 s", "1 min", "2 min", "3 min", "5 min"])
ax.set_xlabel("Time for a new GPU replica to start serving (lead time of capacity)"); ax.set_ylabel("GPU-hour saving vs.\nfixed provisioning (%)")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
ax.set_title("The longer capacity takes to arrive, the less autoscaling saves (missing point = never meets the target)\nQwen2.5-72B day · 95% on time every hour", fontsize=9, loc="left")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(R, "fig9_coldstart.png"), dpi=200); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.4), sharey=False)
for ax, (day, (_, lab)) in zip(axes, DAYS.items()):
    for sc in ("fixed", "reactive", "forecast", "oracle"):
        d = sdf[(sdf.day == lab) & (sdf.scaler == sc)]
        if d.gpu_hours.notna().any(): ax.plot(d.target * 100, d.gpu_hours, "o-", color=COL[sc], label=LAB[sc], lw=1.8)
    ax.set_title(lab, fontsize=8.5, loc="left"); ax.set_xticks([90, 95, 99]); ax.set_xticklabels(["90%", "95%", "99%"], fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6); ax.tick_params(axis="y", labelsize=8)
axes[0].set_ylabel("GPU-hours per day")
fig.suptitle("Each extra point of service costs capacity, most of all for fixed provisioning (share of requests on time, every hour)", fontsize=9, x=0.01, ha="left")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.09, 1, 0.94)); fig.savefig(os.path.join(R, "fig10_service_target.png"), dpi=200); plt.close(fig)
print("written fig8, fig9, fig10")
