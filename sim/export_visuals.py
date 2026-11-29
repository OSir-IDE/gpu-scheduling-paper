"""Data for the animation page and the paper figures (extension 1, reference window rg1500, cold start 60 s).
Run from the project folder: python sim/export_visuals.py
Writes risultati/animation_data.json, risultati/fig3_autoscale_timeline.png, risultati/fig4_autoscale_savings.png."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "sim"))
from perf_model import PerfModel; from simulator import metrics; from autoscale import simulate_autoscale

R = os.path.join(BASE, "risultati")
best = pd.read_csv(os.path.join(R, "autoscale_best.csv"))
tr = pd.read_csv(os.path.join(BASE, "sim", "trace_qwen25_72b.csv")); tr = tr[~tr.imputed]
T = tr[["arrival_s", "input_tokens", "output_tokens"]].values
pm = PerfModel(os.path.join(BASE, "prof"), 8)
W = "rg1500 (reference)"
LABELS = {"static": "Fixed 40 GPUs", "reactive": "Standard autoscaler", "token_aware": "Token-aware autoscaler", "oracle": "Clairvoyant autoscaler"}
minute = (T[:, 0] // 60).astype(int); n_min = minute.max() + 1
demand = dict(req=np.bincount(minute, minlength=n_min).tolist(),
              tok_in=np.bincount(minute, weights=T[:, 1], minlength=n_min).round().astype(int).tolist(),
              tok_out=np.bincount(minute, weights=T[:, 2], minlength=n_min).round().astype(int).tolist())
pol = {}
for sc in ["static", "reactive", "token_aware", "oracle"]:
    b = best[(best.window == W) & (best.cold_s == 60.0) & (best.scaler == sc)].iloc[0]
    if sc == "static":
        res, st = simulate_autoscale(T, pm, "fixed", None, cold=60.0, n0=5)
    else:
        res, st = simulate_autoscale(T, pm, sc, float(b.knob), cold=60.0, n0=5)
    ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
    m_ok = np.bincount(minute, weights=ok, minlength=n_min) / np.maximum(1, np.bincount(minute, minlength=n_min))
    tl = st["timeline"]
    pol[sc] = dict(label=LABELS[sc], knob=None if sc == "static" else float(b.knob),
                   gpu_hours=round(st["gpu_hours"], 1), slo=round(float(ok.mean()), 4),
                   t=tl[:, 0].round(1).tolist(), active=tl[:, 2].astype(int).tolist(), starting=tl[:, 3].astype(int).tolist(),
                   draining=tl[:, 4].astype(int).tolist(), inflight=tl[:, 5].astype(int).tolist(),
                   ontime_by_min=np.round(m_ok, 4).tolist())
    print(f"{sc:12s} GPU-h {st['gpu_hours']:6.1f}  on time {ok.mean():.3f}")
# savings across windows (cold 60 s and 180 s)
sav = best[best.scaler != "static"][["window", "cold_s", "scaler", "saving_vs_static_pct", "gpu_hours"]]
static_gh = best[best.scaler == "static"].drop_duplicates("window").set_index("window").gpu_hours.round(1).to_dict()
out = dict(window="Qwen2.5-72B, Harvard/Chutes trace, April (row group 1500)", minutes=int(n_min), tick_s=15, gpus_per_replica=8,
           cold_start_s=60, demand=demand, policies=pol, static_gpu_hours=static_gh,
           savings=[dict(window=r.window, cold_s=r.cold_s, scaler=r.scaler,
                         saving=None if pd.isna(r.saving_vs_static_pct) else round(r.saving_vs_static_pct, 1)) for r in sav.itertuples()])
with open(os.path.join(R, "animation_data.json"), "w") as f: json.dump(out, f, separators=(",", ":"))

# ---- paper figure 3: demand and GPUs over time ----
C = {"static": "#6b7280", "reactive": "#d97706", "token_aware": "#2563eb", "oracle": "#059669"}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6]))
x = np.arange(n_min)
a1.fill_between(x, np.array(demand["tok_in"]) / 1e6, color="#94a3b8", alpha=.5, lw=0, label="input tokens")
a1.plot(x, np.array(demand["tok_out"]) / 1e6 * 5, color="#334155", lw=1, label="output tokens ×5")
a1.set_ylabel("Million tokens\nper minute"); a1.legend(frameon=False, fontsize=8, loc="upper right")
a1.set_title("Token demand swings much more than request counts; reactive scaling lags it", fontsize=10, loc="left")
for sc, p in pol.items():
    a2.step(np.array(p["t"]) / 60, 8 * (np.array(p["active"]) + np.array(p["starting"]) + np.array(p["draining"])),
            where="post", color=C[sc], lw=1.6 if sc != "static" else 2,
            label=f"{p['label']} ({p['gpu_hours']} GPU-h, {100*p['slo']:.1f}% on time)")
a2.set_ylabel("GPUs billed"); a2.set_xlabel("Minute of the window")
a2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e5e7eb", lw=.6)
fig.tight_layout(); fig.savefig(os.path.join(R, "fig3_autoscale_timeline.png"), dpi=200); plt.close(fig)

# ---- paper figure 4: saving vs static, by window ----
wins = ["rg1500 (reference)", "rg1490", "rg1501", "rg1505"]; scs = ["reactive", "token_aware", "oracle"]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
for ax, cold in zip(axes, [60.0, 180.0]):
    for j, sc in enumerate(scs):
        vals = [best[(best.window == w) & (best.cold_s == cold) & (best.scaler == sc)].saving_vs_static_pct.iloc[0] for w in wins]
        xs = np.arange(len(wins)) + (j - 1) * 0.26
        ax.bar(xs, [0 if pd.isna(v) else v for v in vals], width=0.24, color=C[sc], label=LABELS[sc])
        for xx, v in zip(xs, vals):
            if pd.isna(v): ax.text(xx, 2, "×", ha="center", va="bottom", color=C[sc], fontsize=9)
    ax.axhline(0, color="#111827", lw=.8); ax.set_xticks(range(len(wins))); ax.set_xticklabels(["rg1500\n(ref.)", "rg1490", "rg1501", "rg1505"], fontsize=8)
    ax.set_title(f"Cold start {int(cold)} s", fontsize=9, loc="left"); ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=.6)
axes[0].set_ylabel("GPU-hour saving vs.\nfixed provisioning (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Only the clairvoyant autoscaler saves GPU-hours in every window (× = never met the 95% target)", fontsize=9.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(R, "fig4_autoscale_savings.png"), dpi=200); plt.close(fig)
print("written: animation_data.json, fig3_autoscale_timeline.png, fig4_autoscale_savings.png")
