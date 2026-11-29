"""R.1: own or rent? A two-source capacity model (owned GPUs + hourly rental), in the spirit of capacity
reservation contracts in semiconductor foundries (Erkoc & Wu, 2005) and of the newsvendor.

Each hour t of a day the operator needs N_t GPUs. It owns K GPUs (paid every hour, used or not, cost c per GPU-hour)
and rents the shortfall max(0, N_t - K) at p per GPU-hour. Daily cost: 24*c*K + p*sum_t max(0, N_t - K).
The cost-minimising K is the newsvendor critical fractile: own the capacity that is needed in at least a share
r = c/p of the hours. K moves in whole replicas (8 GPUs, 4 for BurstGPT days).

Hourly need N_t: the day's fixed fleet F (minimum GPUs for 95% on time in every hour, from the simulations) scaled by
the hour's GPU work with the simulated capacity curve, N_t = F * (W_t / max W)^0.849, rounded up to whole replicas.
This assumes the hour-to-hour need follows the same curve as demand growth (E1.1); it is not a new simulation.

Cost ratio r = c/p (stated assumptions, sources in the paper): own $30,000 of installed capital per H100, the budgeting
assumption of Jarvislabs (2026); 4-year life -> $0.86 per GPU-hour capital only; x1.5 for power, cooling and
operations (our assumption) -> about $1.28. Rent: $1.80 (lowest on-demand H100 listings, AIMultiple, Nov 2026),
$3.49 (Jarvislabs on-demand H100 SXM, Oct 2026), about $7 (hyperscaler on demand, indicative).
So r is about 0.71, 0.37 and 0.18. We sweep r from 0.1 to 0.9.
Run from the project folder: python sim/ext_reserve_rent.py -> risultati/ext_reserve_rent.csv, fig19_reserve_rent.png"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from perf_model import PerfModel
from autoscale import work_coeffs
B_EXP = np.polyfit(np.log([1, 1.25, 1.5, 2]), np.log(np.array([40, 48, 56, 72]) / 40), 1)[0]
a, b = work_coeffs(PerfModel("prof", 8))
vs = pd.read_csv("risultati/validation_summary.csv").set_index("test").fixed_gpus


def csv_trace(f):
    d = pd.read_csv(f); d = d[~d.imputed] if "imputed" in d else d
    return np.c_[d.arrival_s.values, d.input_tokens.values, d.output_tokens.values]


def hourly_work(T):
    h = (T[:, 0] // 3600).astype(int); h = np.clip(h, 0, 23)
    return np.bincount(h, weights=a * T[:, 1] + b * T[:, 2], minlength=24)[:24]


DAYS = [  # label, hourly work, fixed GPUs (simulated), GPUs per replica
    ("Qwen2.5-72B (reference)", hourly_work(csv_trace("sim/trace_qwen25_72b_24h.csv")), 40, 8),
    ("DeepSeek-R1, April", hourly_work(csv_trace("sim/trace_deepseek_r1_24h.csv")), 32, 8),
    ("Qwen3-32B, September", hourly_work(csv_trace("sim/trace_qwen3_32b_24h.csv")), 32, 8),
    ("Gemma-3-12B, June", hourly_work(csv_trace("sim/trace_gemma3_12b_24h.csv")), 32, 8),
    ("DeepSeek-R1, June", hourly_work(np.load("sim/val/ds_jun.npy")), int(vs["DeepSeek-R1, June"]), 8),
    ("DeepSeek-R1, September", hourly_work(np.load("sim/val/ds_sep.npy")), int(vs["DeepSeek-R1, September"]), 8),
    ("BurstGPT busy day", hourly_work(np.load("sim/val/burst_high.npy")), int(vs["BurstGPT busy day"]), 4),
    ("BurstGPT middle day", hourly_work(np.load("sim/val/burst_mid.npy")), int(vs["BurstGPT middle day"]), 4),
    ("BurstGPT quiet day", hourly_work(np.load("sim/val/burst_low.npy")), int(vs["BurstGPT quiet day"]), 4),
]
DAYS.append(("Three models pooled (P.1)", DAYS[0][1] + DAYS[1][1] + DAYS[2][1], 80, 8))
RS = np.round(np.arange(0.1, 0.91, 0.05), 2)
rows, needs = [], {}
for lab, W, F, tp in DAYS:
    N = tp * np.ceil(F / tp * (W / W.max()) ** B_EXP - 1e-9); N = np.maximum(N, tp); needs[lab] = N
    Ks = np.arange(0, F + tp, tp)
    for r in RS:
        cost = lambda K: r * 24 * K + np.maximum(0, N - K).sum()          # in units of p (rent price per GPU-hour)
        c = np.array([cost(K) for K in Ks]); K = Ks[c.argmin()]
        rows.append(dict(day=lab, gpus_per_replica=tp, peak_gpus=F, gpu_hours_needed=N.sum(), swing=round(W.max() / max(W.min(), 1e-9), 1),
                         r=r, owned_gpus=int(K), owned_share=round(K / F, 3), rented_gpu_hours=float(np.maximum(0, N - K).sum()),
                         saving_vs_own_peak=round(1 - c.min() / cost(F), 3), saving_vs_rent_all=round(1 - c.min() / cost(0), 3)))
df = pd.DataFrame(rows); df.to_csv("risultati/ext_reserve_rent.csv", index=False)
pd.set_option("display.width", 200)
for r in (0.18, 0.37, 0.7):
    rr = RS[np.abs(RS - r).argmin()]
    print(f"\nr = c/p = {rr}"); print(df[df.r == rr][["day", "swing", "peak_gpus", "owned_gpus", "owned_share", "saving_vs_own_peak", "saving_vs_rent_all"]].to_string(index=False))

# figure: share of the peak fleet worth owning vs cost ratio, one line per day
fig, ax = plt.subplots(figsize=(8.2, 4.0))
cols = {"Qwen2.5-72B (reference)": "#d97706", "Three models pooled (P.1)": "#059669"}
for lab, g in df.groupby("day", sort=False):
    ax.step(g.r, 100 * g.owned_share, where="mid", color=cols.get(lab, "#9ca3af"), lw=2.4 if lab in cols else 1.1,
            alpha=1 if lab in cols else .7, label=lab if lab in cols else None)
ax.plot([], [], color="#9ca3af", lw=1.1, label="Other model days and BurstGPT days")
for x, t in ((0.18, "hyperscaler\non-demand"), (0.37, "specialist\ncloud"), (0.71, "cheapest\nlistings")):
    ax.axvline(x, color="#13202D", lw=.8, ls=":"); ax.text(x + .01, 6, t, fontsize=7.5, color="#13202D")
ax.set_xlabel("Cost of owning / cost of renting, per GPU-hour (r = c/p)"); ax.set_ylabel("GPUs worth owning\n(% of the peak fleet)")
ax.set_ylim(0, 105); ax.set_xlim(0.08, 0.92); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 0.12))
ax.set_title("Own the hours that are always busy, rent the peak: the swing of demand decides how many GPUs to buy", fontsize=9.5, loc="left")
fig.tight_layout(); fig.savefig("risultati/fig19_reserve_rent.png", dpi=200); print("\nwritten fig19_reserve_rent.png")
