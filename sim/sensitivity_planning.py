"""Sensitivity of the purchase results to the planning and cost assumptions (one assumption varied at a time).

A. Deferral from pooling three models (gamma 0.15 and 0.23), planning model of ext_growth_year.py, growth 3x and
   10x a year, lead time 3 and 6 months, 200 paths. Varied: capacity-curve exponent b (0.75 / 0.849 / 1.0),
   monthly demand noise sigma (0.05 / 0.10 / 0.20), safety margin (0 / 10% / 20%), Holt smoothing (alpha 0.3 / 0.5 / 0.7).
B. Own or rent (ext_reserve_rent.py): own-cost per GPU-hour under installed cost $25k-$40k, life 3-5 years,
   running-cost markup x1.0-x2.0, against rent $1.80 / $3.49 / $7 -> range of the cost ratio r, and the owned share
   of the reference day's peak over that range.
Run from the project folder: python sim/sensitivity_planning.py -> risultati/sensitivity_planning.csv, sensitivity_rent.csv"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

B0, PATHS, MONTHS = 0.849, 200, 24


def deferral(G, L, gamma, b=B0, sigma=0.10, safety=0.10, alpha=0.5, beta=0.3, seed=0):
    need = lambda D, g: 40 * D ** b * (1 - g)
    def cum(g):
        rng = np.random.default_rng(seed); mu = np.log(G) / 12; cs = []
        for _ in range(PATHS):
            eps = rng.normal(0, sigma, MONTHS + L + 1); logD = np.cumsum(np.r_[0.0, np.full(MONTHS + L, mu)]) + eps; D = np.exp(logD)
            inst = need(D[0], 0.0) * (1 + safety); pipe = np.zeros(MONTHS + L + 1); lev, tr = logD[0], mu; o_ = []
            for m in range(MONTHS):
                inst += pipe[m]
                if m > 0: l0 = lev; lev = alpha * logD[m] + (1 - alpha) * (lev + tr); tr = beta * (lev - l0) + (1 - beta) * tr
                o = max(0.0, need(np.exp(lev + tr * L), g) * (1 + safety) - inst - pipe[m + 1:m + L + 1].sum()); pipe[m + L] += o; inst += o if L == 0 else 0.0; o_.append(o)
            cs.append(np.cumsum(o_))
        return np.mean(cs, axis=0)
    base, c = cum(0.0), cum(gamma); ref = base[11]; i = np.searchsorted(c, ref)
    return float(i + (ref - c[i - 1]) / (c[i] - c[i - 1]) - 12) if 0 < i < MONTHS else np.nan


VARS = {"b (capacity curve)": ("b", [0.75, B0, 1.0]), "sigma (demand noise)": ("sigma", [0.05, 0.10, 0.20]),
        "safety margin": ("safety", [0.0, 0.10, 0.20]), "alpha (Holt)": ("alpha", [0.3, 0.5, 0.7])}
rows = []
for name, (k, vals) in VARS.items():
    for v in vals:
        d = [deferral(G, L, g, **{k: v}) for G in (3, 10) for L in (3, 6) for g in (0.15, 0.23)]
        rows.append(dict(assumption=name, value=v, deferral_min=round(np.nanmin(d), 1), deferral_max=round(np.nanmax(d), 1)))
A = pd.DataFrame(rows); A.to_csv("risultati/sensitivity_planning.csv", index=False); print(A.to_string(index=False))
lo, hi = A.deferral_min.min(), A.deferral_max.max(); print(f"\noverall deferral range across all variations: {lo}-{hi} months (baseline 1.8-4.0)")

rr = pd.read_csv("risultati/ext_reserve_rent.csv"); ref = rr[rr.day == "Qwen2.5-72B (reference)"].set_index("r").owned_share
R = []
for cap in (25000, 30000, 40000):
    for life in (3, 4, 5):
        for mk in (1.0, 1.5, 2.0):
            c = cap / (life * 8760) * mk
            for p in (1.80, 3.49, 7.0):
                r = c / p; rg = ref.index[np.abs(ref.index - min(max(r, 0.1), 0.9)).argmin()]
                R.append(dict(installed_cost=cap, life_years=life, markup=mk, rent=p, own_cost_per_h=round(c, 2), r=round(r, 2), ref_owned_share=ref[rg] if r <= 0.95 else 0.0))
R = pd.DataFrame(R); R.to_csv("risultati/sensitivity_rent.csv", index=False)
for p in (1.80, 3.49, 7.0):
    s = R[R.rent == p]; print(f"rent ${p}: r {s.r.min()}-{s.r.max()}, reference owned share {100 * s.ref_owned_share.min():.0f}-{100 * s.ref_owned_share.max():.0f}%")
