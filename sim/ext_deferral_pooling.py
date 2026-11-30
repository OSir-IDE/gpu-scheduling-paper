"""G.3: how many months of GPU purchases does pooling N models defer? Same monthly planning model as
ext_growth_year.py (copied here so that script's outputs are untouched), fed with the peak-capacity gain gamma of
pooling 3, 5, 10, 20 and 30 Chutes models with normal prompts (median of 6 windows, ext_many_models_short.csv).

Two values of gamma per N bound the answer:
  upper = the full simulated pooling saving (M.1): statistical pooling + indivisibility (a small model no longer
          needs a whole 8-GPU replica). The indivisibility part shrinks as each model's demand grows, so applying
          it as a constant over the horizon overstates the deferral.
  lower = the statistical part only, 1 - 1/(sum of per-model peaks / peak of the sum) (M.3), which does not
          depend on replica size.
A third pair comes from pooling without a shared replica (M.4: GPUs reassigned between models every 5 min, one
model per replica): replicas sized per model (lower) and all models on 8-GPU replicas (upper). The three model days
of P.6 (hourly and 15-min reassignment) give the three-model case: ext_deferral_p6.csv.
Horizon 48 months (deferrals can exceed a year), growth 3x or 10x a year, lead time 3 or 6 months, 200 paths.
Deferral = months until cumulative purchases with pooling reach the no-pooling level of month 12.
Run from the project folder: python sim/ext_deferral_pooling.py -> risultati/ext_deferral_pooling.csv, fig18"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "risultati")
D_PTS, G_PTS = np.array([1.0, 1.25, 1.5, 2.0]), np.array([40, 48, 56, 72])
b = np.polyfit(np.log(D_PTS), np.log(G_PTS / 40), 1)[0]
need = lambda D, g: 40 * D ** b * (1 - g)
MONTHS, PATHS, SAFETY, SIGMA, ALPHA, BETA = 48, 200, 0.10, 0.10, 0.5, 0.3


def cum_orders(G, L, gamma, seed=0):
    """Mean cumulative GPUs ordered per month (same demand paths for every gamma via the seed)."""
    rng = np.random.default_rng(seed); mu = np.log(G) / 12; cums = []
    for p in range(PATHS):
        eps = rng.normal(0, SIGMA, MONTHS + L + 1)
        logD = np.cumsum(np.r_[0.0, np.full(MONTHS + L, mu)]) + eps; D = np.exp(logD)
        installed = need(D[0], 0.0) * (1 + SAFETY); pipeline = np.zeros(MONTHS + L + 1)   # software arrives on the baseline fleet already installed
        lev, tr = logD[0], mu; orders = []
        for m in range(MONTHS):
            installed += pipeline[m]
            if m > 0:
                l0 = lev; lev = ALPHA * logD[m] + (1 - ALPHA) * (lev + tr); tr = BETA * (lev - l0) + (1 - BETA) * tr
            target = need(np.exp(lev + tr * L), gamma) * (1 + SAFETY)
            o = max(0.0, target - installed - pipeline[m + 1:m + L + 1].sum()); pipeline[m + L] += o; installed += o if L == 0 else 0.0; orders.append(o)   # L = 0: delivered at once
        cums.append(np.cumsum(orders))
    return np.mean(cums, axis=0)


def deferral(cum, ref12):
    idx = np.searchsorted(cum, ref12)
    if not 0 < idx < MONTHS: return np.nan
    return float(idx + (ref12 - cum[idx - 1]) / (cum[idx] - cum[idx - 1]) - 12)   # cum[k] is month k+1


mm = pd.read_csv(os.path.join(R, "ext_many_models_short.csv"))
med = mm.groupby("n_models").agg(full=("saving", "median"), ratio=("sum_of_peaks_over_peak_of_sum", "median"))
med["stat"] = 1 - 1 / med.ratio
sz = pd.read_csv(os.path.join(R, "ext_sized_replicas.csv")); sz = sz[sz.dt_min == 5]
med["nosh_sized"] = sz[sz.variant == "sized"].groupby("n_models").saving.median()
med["nosh_8gpu"] = sz[sz.variant == "8gpu"].groupby("n_models").saving.median()
rows = []
for G in (3, 10):
    for L in (3, 6):
        base = cum_orders(G, L, 0.0); ref12 = base[11]
        for n, r in med.iterrows():
            for kind, g in (("statistical only (lower)", r.stat), ("full simulated saving (upper)", r.full),
                            ("no shared replica, sized (lower)", r.nosh_sized), ("no shared replica, 8-GPU (upper)", r.nosh_8gpu)):
                g = max(0.0, float(g))
                rows.append(dict(G=G, lead_time_months=L, n_models=int(n), gamma_kind=kind, gamma=round(g, 3),
                                 deferral_months=round(deferral(cum_orders(G, L, g), ref12), 1) if g > 0 else 0.0,
                                 formula_months=round(12 * np.log(1 / (1 - g)) / (b * np.log(G)), 1)))
df = pd.DataFrame(rows); df.to_csv(os.path.join(R, "ext_deferral_pooling.csv"), index=False)
p6 = pd.read_csv(os.path.join(R, "ext_pool3_hourly.csv")).assign(demand=1.0)
dm = os.path.join(R, "ext_pool3_demand.csv")                   # P.7: the same test at 1.5x and 2x demand
if os.path.exists(dm): p6 = pd.concat([p6, pd.read_csv(dm).query("demand > 1")], ignore_index=True)
r6 = []
for G in (3, 10):
    for L in (3, 6):
        base = cum_orders(G, L, 0.0); ref12 = base[11]
        for _, r in p6.iterrows():
            g = max(0.0, float(r.saving))
            r6.append(dict(G=G, lead_time_months=L, variant=r.variant, dt_min=r.dt_min, demand=r.demand, gamma=g,
                           deferral_months=round(deferral(cum_orders(G, L, g), ref12), 1) if g > 0 else 0.0))
pd.DataFrame(r6).to_csv(os.path.join(R, "ext_deferral_p6.csv"), index=False); print(pd.DataFrame(r6).to_string(index=False))
print(f"b = {b:.3f}"); print(df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=True)
for ax, G in zip(axes, (3, 10)):
    d = df[(df.G == G) & (df.lead_time_months == 3)]
    k = lambda s_: d[d.gamma_kind.str.startswith(s_)]
    ax.fill_between(k("statistical").n_models, k("statistical").deferral_months, k("full").deferral_months, color="#9ca3af", alpha=.18)
    ax.plot(k("full").n_models, k("full").deferral_months, "--", color="#6b7280", marker="o", lw=1.4, label="Idealised shared cluster")
    ax.plot(k("statistical").n_models, k("statistical").deferral_months, ":", color="#6b7280", marker="s", lw=1.4, label="Peaks not coinciding only")
    ax.fill_between(k("no shared replica, sized").n_models, k("no shared replica, sized").deferral_months, k("no shared replica, 8").deferral_months, color="#059669", alpha=.25)
    ax.plot(k("no shared replica, 8").n_models, k("no shared replica, 8").deferral_months, "-", color="#059669", marker="o", lw=2, label="GPUs reassigned every 5 min, 8-GPU replicas")
    ax.plot(k("no shared replica, sized").n_models, k("no shared replica, sized").deferral_months, "-", color="#065f46", marker="^", lw=2, label="GPUs reassigned every 5 min, replicas sized per model")
    ax.axhspan(12, 18, color="#d97706", alpha=.10); ax.text(2.6, 15, "assumed chip lead time, 12–18 months", fontsize=7.5, va="center", color="#92400e")
    ax.set_title(f"Demand grows {G}× a year", fontsize=9.5, loc="left"); ax.set_ylim(0, 19); ax.set_xticks([3, 5, 10, 20, 30]); ax.set_xlim(2, 37)
    ax.set_xlabel("Number of models pooled"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e7eb", lw=.6)
axes[0].set_ylabel("GPU purchases deferred (months)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="lower center", ncol=2)
fig.suptitle("Without shared replicas, pooling defers purchases by under 1.5 months (3-month lead time)", fontsize=9.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.13, 1, 0.94)); fig.savefig(os.path.join(R, "fig18_deferral_pooling.png"), dpi=200)
print("written fig18_deferral_pooling.png")
