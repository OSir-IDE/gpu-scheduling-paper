"""Redraw Figure 5 (Qwen2.5-72B reference day) from risultati/animation_data_24h.json, with the corrected title
(GPU work per hour falls about 30-fold from peak to trough). No simulation is rerun."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("risultati/animation_data_24h.json")); M = d["minutes"]
C = {"static": "#6b7280", "reactive": "#d97706", "token_aware": "#2563eb", "oracle": "#059669"}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6]))
hrs = np.arange(M) / 60
a1.fill_between(hrs, np.convolve(np.array(d["demand"]["tok_in"]) / 1e6, np.ones(10) / 10, "same"), color="#94a3b8", alpha=.6, lw=0)
a1.set_ylabel("Million input tokens\nper minute (10-min avg)")
a1.set_title("Over the day, GPU work per hour falls about 30-fold from its peak; on this day autoscaling pays off", fontsize=10, loc="left")
for sc, p in d["policies"].items():
    lab = "Fixed 40 GPUs" if sc == "static" else p["label"]
    a2.step(np.array(p["t"]) / 3600, 8 * (np.array(p["active"]) + np.array(p["starting"]) + np.array(p["draining"])), where="post",
            color=C[sc], lw=1.3 if sc != "static" else 2, label=f"{lab} ({p['gpu_hours']} GPU-h, {100*p['slo']:.1f}% on time)")
a2.set_ylabel("GPUs billed"); a2.set_xlabel("Hour of the 24-hour window")
a2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
for a in (a1, a2): a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e5e7eb", lw=.6)
fig.tight_layout(); fig.savefig("risultati/fig5_autoscale_24h.png", dpi=200); print("ok")
