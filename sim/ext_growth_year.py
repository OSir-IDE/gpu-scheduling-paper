"""Extension 4: a year (24 months) of demand growth with purchase lead time - capacity planning on top of
the simulation. This is a monthly planning model, NOT a request-level simulation. Its link to the simulator is
the capacity curve: GPUs needed at the reference service level for demand x1, x1.25, x1.5, x2
(fixed provisioning: 40, 48, 56, 72 GPUs, from run_experiments.py), fitted as GPUs = 40 * D^b.

Assumptions (stated, to vary): demand grows G-fold a year (3 or 10, Epoch AI range in the one-pager) with
month-to-month noise (lognormal, sigma 0.10); GPUs ordered in month m arrive in month m + L (L = 3 or 6);
GPUs are never returned; each month the buyer forecasts demand L months ahead with Holt smoothing on log
demand and orders up to the GPUs needed for that forecast plus a 10% safety margin. Scheduling software
lowers the GPUs needed for any demand by a factor (1 - gamma). gamma is measured on PEAK capacity (the GPUs a
buyer must own), not on GPU-hours: queue scheduling 0 (no GPU saved), pooling demand across models 0.15 (peaks
coinciding) and 0.23 (peaks as observed), each model held to 95% on time every hour (validation campaign).
Autoscaling lowers GPU-hours, not owned peak capacity, so it does not enter here. 200 random demand paths per case, same paths for every gamma.

Outputs (risultati/): ext_growth_summary.csv, fig7_growth_year.png
 - GPUs bought over 24 months, months of deferral (when the cumulative purchases with software reach the
   no-software level of month 12), months short of capacity, average idle share, bullwhip ratio
   (variance of monthly orders / variance of monthly change in GPUs needed)."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "risultati")
D_PTS, G_PTS = np.array([1.0, 1.25, 1.5, 2.0]), np.array([40, 48, 56, 72])
b = np.polyfit(np.log(D_PTS), np.log(G_PTS / 40), 1)[0]
need = lambda D, g: 40 * D ** b * (1 - g)
MONTHS, PATHS, SAFETY, SIGMA = 24, 200, 0.10, 0.10
ALPHA, BETA = 0.5, 0.3

def run_case(G, L, gamma, seed=0, MONTHS=MONTHS):
    rng = np.random.default_rng(seed)
    mu = np.log(G) / 12
    out = []
    for p in range(PATHS):
        eps = rng.normal(0, SIGMA, MONTHS + L + 1)
        logD = np.cumsum(np.r_[0.0, np.full(MONTHS + L, mu)]) + eps
        D = np.exp(logD)
        installed = need(D[0], 0.0) * (1 + SAFETY)   # software arrives on the baseline fleet already installed
        pipeline = np.zeros(MONTHS + L + 1)
        lev, tr = logD[0], mu
        orders, short, idle, needs = [], 0, [], []
        for m in range(MONTHS):
            installed += pipeline[m]
            n_now = need(D[m], gamma); needs.append(n_now)
            short += n_now > installed
            idle.append(max(0.0, installed - n_now) / installed)
            if m > 0:
                l0 = lev; lev = ALPHA * logD[m] + (1 - ALPHA) * (lev + tr); tr = BETA * (lev - l0) + (1 - BETA) * tr
            target = need(np.exp(lev + tr * L), gamma) * (1 + SAFETY)
            o = max(0.0, target - installed - pipeline[m + 1:m + L + 1].sum())
            pipeline[m + L] += o; installed += o if L == 0 else 0.0; orders.append(o)   # L = 0: delivered at once
        orders, needs = np.array(orders), np.array(needs)
        out.append(dict(cum=np.cumsum(orders), orders=orders, short=short, idle=np.mean(idle),
                        bullwhip=np.var(orders[L:]) / max(1e-9, np.var(np.diff(needs)[L - 1:]))))
    return out

rows, curves = [], {}
for G in (3, 10):
    for L in (3, 6):
        base = run_case(G, L, 0.0)
        ref12 = np.mean([r["cum"][11] for r in base])
        for gamma in (0.0, 0.15, 0.23):
            res = base if gamma == 0 else run_case(G, L, gamma)
            cum = np.mean([r["cum"] for r in res], axis=0)
            # month at which the cumulative purchases reach the no-software month-12 level (linear interpolation)
            idx = np.searchsorted(cum, ref12); m_reach = idx + (ref12 - cum[idx - 1]) / (cum[idx] - cum[idx - 1]) if 0 < idx < MONTHS else np.nan
            formula = 12 * np.log(1 / (1 - gamma)) / (b * np.log(G)) if gamma else 0.0
            rows.append(dict(G=G, lead_time_months=L, gamma=gamma, gpus_bought_24m=round(float(cum[-1]), 0),
                             deferral_months=round(float(m_reach - 12), 1) if gamma else 0.0, formula_deferral_months=round(formula, 1),
                             months_short=round(float(np.mean([r["short"] for r in res])), 2), idle_share=round(float(np.mean([r["idle"] for r in res])), 3),
                             bullwhip=round(float(np.median([r["bullwhip"] for r in res])), 2)))
            curves[(G, L, gamma)] = cum
df = pd.DataFrame(rows); df.to_csv(os.path.join(R, "ext_growth_summary.csv"), index=False)
print(f"capacity curve exponent b = {b:.3f}  (GPUs grow as demand^{b:.2f})")
print(df.to_string(index=False))

C = {0.0: "#6b7280", 0.15: "#d97706", 0.23: "#059669"}
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=False)
for ax, G in zip(axes, (3, 10)):
    for g in (0.0, 0.15, 0.23):
        ax.plot(np.arange(1, MONTHS + 1), curves[(G, 3, g)], color=C[g], lw=2,
                label={0.0: "Scheduling only (γ 0%)", 0.15: "Pooling, peaks coincide (γ 15%)", 0.23: "Pooling, peaks differ (γ 23%)"}[g])
    ax.set_title(f"Demand grows {G}× a year · 3-month lead time", fontsize=9, loc="left")
    ax.set_xlabel("Month"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
axes[0].set_ylabel("Cumulative GPUs ordered")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.suptitle("Peak-capacity gains from pooling shift GPU purchases a few months later (γ measured on peak GPUs, not GPU-hours)", fontsize=9.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(os.path.join(R, "fig7_growth_year.png"), dpi=200)
print("written fig7_growth_year.png")


# ---- Lead-time sweep with realistic GPU delivery times (CoWoS packaging is booked 52-78 weeks ahead in 2026,
# per analyst reports): 3, 6, 12 and 18 months, 48-month horizon so that order variability is measured on at
# least 30 months. No software (gamma 0) and pooling (gamma 0.23). Writes ext_leadtime_summary.csv and fig14.
LT_ROWS = []
for G in (3, 10):
    for L in (3, 6, 12, 18):
        for g in (0.0, 0.23):
            res = run_case(G, L, g, MONTHS=48)
            LT_ROWS.append(dict(G=G, lead_time_months=L, gamma=g, bullwhip=round(float(np.median([r["bullwhip"] for r in res])), 2),
                                months_short_of_48=round(float(np.mean([r["short"] for r in res])), 1), idle_share=round(float(np.mean([r["idle"] for r in res])), 3)))
LT = pd.DataFrame(LT_ROWS); LT.to_csv(os.path.join(R, "ext_leadtime_summary.csv"), index=False); print(LT.to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
for G, col in ((3, "#2563eb"), (10, "#d97706")):
    d = LT[(LT.G == G) & (LT.gamma == 0)]
    axes[0].plot(d.lead_time_months, d.bullwhip, "o-", color=col, lw=2, label=f"Demand grows {G}× a year")
    axes[1].plot(d.lead_time_months, 100 * d.months_short_of_48 / 48, "o-", color=col, lw=2, label=f"Demand grows {G}× a year")
axes[0].set_yscale("log"); axes[0].set_ylabel("Bullwhip ratio (log scale)\nvar(orders) / var(change in need)")
axes[1].set_ylabel("Months short of capacity (%)")
for ax in axes:
    ax.set_xticks([3, 6, 12, 18]); ax.set_xlabel("GPU delivery lead time (months)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.suptitle("Realistic GPU lead times (12-18 months) amplify order swings and shortages; software does not change either", fontsize=9, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.08, 1, 0.94)); fig.savefig(os.path.join(R, "fig14_leadtime_bullwhip.png"), dpi=200)
print("written fig14_leadtime_bullwhip.png")
