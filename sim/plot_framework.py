"""Managerial summary: a 2x2 of demand variability (x) and whether capacity can be shared (y), with the lever that
pays in each quadrant and its simulated evidence (register IDs). Run from the project folder:
python sim/plot_framework.py -> risultati/fig20_framework.png"""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK, MUT = "#13202D", "#55606b"
Q = {  # (col, row): (title, lines, colour)
    (0, 0): ("Buy for the peak, run it fixed", ["Flat demand from one model:", "fixed capacity is efficient.", "Autoscaling costs 13–63% more GPU-hours.", "Queue order saves no GPUs."], "#eef0f2"),
    (1, 0): ("Autoscale, but still buy the peak", ["Saves up to 22% of GPU-hours", "if replicas start within a minute.", "Peak to own rises: 128 vs. 40 GPUs.", "Fails the target from 2-min start-up."], "#fdf1e3"),
    (0, 1): ("Size replicas, then pool", ["Right-size replicas to each model.", "Pooling saves 0–13% when GPUs move", "between models; 23–64% only", "if models share replicas."], "#e6f4ee"),
    (1, 1): ("Own the base, rent the peak", ["Own 40–60% of the peak fleet,", "rent the rest by the hour:", "11–31% lower cost.", "Needs rental capacity when it peaks."], "#e3f0ea"),
}
fig, ax = plt.subplots(figsize=(8.6, 5.6)); ax.set_xlim(-0.62, 2.02); ax.set_ylim(-0.34, 2.16); ax.axis("off")
for (c, r), (t, lines, col) in Q.items():
    ax.add_patch(FancyBboxPatch((c + 0.03, r + 0.03), 0.94, 0.94, boxstyle="round,pad=0,rounding_size=0.03", fc=col, ec="none"))
    ax.text(c + 0.08, r + 0.86, t, fontsize=10.5, weight="bold", color=INK, va="top")
    for i, l in enumerate(lines): ax.text(c + 0.08, r + 0.68 - i * 0.13, l, fontsize=9.2, color=INK, va="top")
ax.text(0.5, -0.03, "Low: flat demand (1.2–1.9× swing)", ha="center", va="top", fontsize=9, color=MUT)
ax.text(1.5, -0.03, "High: a few clients switching\non and off (31–42× swing)", ha="center", va="top", fontsize=9, color=MUT)
ax.text(1.0, -0.27, "Variability of demand over the day  →", ha="center", fontsize=10, weight="bold", color=INK)
ax.text(-0.05, 0.5, "No: one model,\nowned GPUs", ha="right", va="center", fontsize=9, color=MUT)
ax.text(-0.05, 1.5, "Yes: across models\nor a rental market", ha="right", va="center", fontsize=9, color=MUT)
ax.text(-0.52, 1.0, "Can freed capacity be shared?  →", rotation=90, ha="center", va="center", fontsize=10, weight="bold", color=INK)
ax.text(1.0, 2.1, "In every quadrant, 3–10× yearly demand growth absorbs the gain within months:\nadditional purchases are deferred, not avoided.",
        ha="center", fontsize=9, style="italic", color=INK)
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
fig.savefig("risultati/fig20_framework.png", dpi=200, bbox_inches="tight", pad_inches=0.25); print("written fig20_framework.png")
