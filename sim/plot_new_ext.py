"""Figures for the three realism extensions. Run from the project folder after run_ext_many_models.py,
run_calibrate_fleet.py and analytic_queue.py: python sim/plot_new_ext.py -> risultati/fig15-17"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, ACC, GRN, GRY = "#13202D", "#d97706", "#059669", "#9ca3af"
# fig15: pooling saving vs number of models, normal prompts vs all models
fig, ax = plt.subplots(figsize=(7.8, 4.6))
for f, col, lab in (("ext_many_models_short.csv", GRN, "normal prompts"), ("ext_many_models.csv", ACC, "incl. prompts up to 32k tokens")):
    mm = pd.read_csv(f"risultati/{f}")
    for w, g in mm.groupby("window"): ax.plot(g.n_models, 100 * g.saving, "-", color=col, lw=.8, alpha=.25)
    med = mm.groupby("n_models").saving.median() * 100
    ax.plot(med.index, med.values, "o-", color=col, lw=2.2, label="Shared replicas (idealised), " + lab)
    for n, v in med.items(): ax.annotate(f"{v:.0f}%", (n, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color=col)
sz = pd.read_csv("risultati/ext_sized_replicas.csv"); sz = sz[sz.dt_min == 5]
for v, col, mk, lab in (("8gpu", INK, "s", "No shared replica, 8-GPU replicas, reassigned every 5 min"), ("sized", "#2563eb", "^", "No shared replica, replicas sized per model, every 5 min")):
    med = sz[sz.variant == v].groupby("n_models").saving.median() * 100
    ax.plot(med.index, med.values, mk + "-", color=col, lw=2, label=lab)
    ax.annotate(f"{med.iloc[-1]:.0f}%", (med.index[-1], med.iloc[-1]), textcoords="offset points", xytext=(12, -3), fontsize=9, color=col)
ax.axhline(0, color=GRY, lw=1); ax.axhline(82, color=INK, lw=1, ls=":"); ax.text(30.5, 82, "Aegaeon,\nproduction 82%", fontsize=8, va="center", color=INK)
ax.set_xlabel("Number of models sharing one cluster"); ax.set_ylabel("Fewer GPUs to own than\none cluster per model (%)")
ax.set_xticks([3, 5, 10, 20, 30]); ax.set_ylim(-60, 95); ax.set_xlim(2, 34); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)
ax.set_title("Pooling many models pays only if they share replicas (thin lines: each window of the idealised runs)", fontsize=9.5, loc="left")
fig.tight_layout(); fig.savefig("risultati/fig15_many_models.png", dpi=200, bbox_inches="tight")
# fig16: calibrated fleet vs observed
cal = pd.read_csv("risultati/calibrate_fleet.csv"); obs = pd.read_csv("risultati/val_observed_instances.csv").observed_instances.values
best = cal.sort_values("shape_rmse").iloc[0]; base = cal[(cal.n_min == 1) & (cal.stab_s == 180) & (cal.cold_s == 60)].iloc[0]
H = [f"h{h}" for h in range(24)]
fig, ax = plt.subplots(figsize=(8.0, 3.4))
ax.plot(range(24), obs / obs.max(), "o-", color=INK, label="Observed: Chutes instances (Qwen2.5-72B)")
ax.plot(range(24), base[H].values.astype(float) / base[H].values.astype(float).max(), "s--", color=ACC, label=f"Simulated, default settings (shape error {base.shape_rmse:.2f})")
ax.plot(range(24), best[H].values.astype(float) / best[H].values.astype(float).max(), "^-", color=GRN,
        label=f"Simulated, calibrated: floor {int(best.n_min)} replicas, scale-down {int(best.stab_s/60)} min (error {best.shape_rmse:.2f})")
ax.set_xlabel("Hour of the reference day"); ax.set_ylabel("Fleet size / its peak"); ax.set_ylim(0, 1.1)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_title("Calibrating the autoscaler to the real fleet's shape", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig("risultati/fig16_calibrated_fleet.png", dpi=200)
# fig17: analytic vs simulated
aq = pd.read_csv("risultati/analytic_queue.csv")
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.plot([0, 48], [0, 48], color=GRY, lw=1); ax.plot([0, 48], [8, 56], ":", color=GRY, lw=1)
ax.scatter(aq.simulator_gpus, aq.analytic_gpus, color=[INK if g == 8 else ACC for g in aq.gpus_per_replica], zorder=3)
ax.set_xlabel("GPUs needed: event simulation"); ax.set_ylabel("GPUs needed: queueing formula")
ax.set_xlim(0, 48); ax.set_ylim(0, 48); ax.spines[["top", "right"]].set_visible(False)
ax.text(30, 22, "formula below:\nit ignores bursts\nwithin a minute and\nmemory limits", fontsize=8, color=INK)
ax.set_title("Simulator vs closed-form queueing model\n(dark: 8-GPU replicas, orange: 4-GPU)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig("risultati/fig17_analytic_check.png", dpi=200)
print("written fig15, fig16, fig17")
