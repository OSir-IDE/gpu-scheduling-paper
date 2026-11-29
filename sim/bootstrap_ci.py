"""Bootstrap 95% confidence intervals for the headline numbers that are medians or shares across cases.
Resamples the cases (days or windows) with replacement 10,000 times and takes the 2.5th and 97.5th percentiles.
With 6-12 cases the intervals are wide: that is the honest message. Run from the project folder:
python sim/bootstrap_ci.py -> risultati/bootstrap_ci.csv"""
import os, numpy as np, pandas as pd
rng = np.random.default_rng(0); B = 10_000
def ci(x, stat=np.median):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    bs = np.array([stat(rng.choice(x, len(x))) for _ in range(B)])
    return len(x), round(float(stat(x)), 1), round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)
rows = []
v = pd.read_csv("risultati/validation_summary.csv")
for col, lab in (("standard", "V.1 GPU-hour saving, standard autoscaler (%)"), ("forecast", "O.2 GPU-hour saving, forecast autoscaler (%)"),
                 ("clairvoyant", "V.2 GPU-hour saving, clairvoyant upper bound (%)")):
    x = v[col] if col != "clairvoyant" else v[v.standard.notna()][col]   # same 12 cases as V.1 in the register
    n, m, lo, hi = ci(x); rows.append(dict(result=lab, cases=n, statistic="median", value=m, ci_low=lo, ci_high=hi))
    n, m, lo, hi = ci(x, lambda x: 100 * np.mean(x > 0)); rows.append(dict(result=lab.replace("(%)", "- share of cases with a saving (%)"), cases=n, statistic="share", value=m, ci_low=lo, ci_high=hi))
for f, tag in (("ext_many_models_short.csv", "M.1 normal prompts"), ("ext_many_models.csv", "M.2 incl. long prompts")):
    mm = pd.read_csv(f"risultati/{f}")
    for N, g in mm.groupby("n_models"):
        n, m, lo, hi = ci(100 * g.saving); rows.append(dict(result=f"{tag}: pooling saving on GPUs to own, {int(N)} models (%)", cases=n, statistic="median", value=m, ci_low=lo, ci_high=hi))
if os.path.exists("risultati/analytic_queue.csv"):
    aq = pd.read_csv("risultati/analytic_queue.csv")
    n, m, lo, hi = ci(100 * (aq.simulator_gpus - aq.analytic_gpus) / aq.simulator_gpus)
    rows.append(dict(result="Q.1 simulator above the queueing formula (% of simulated GPUs)", cases=n, statistic="median", value=m, ci_low=lo, ci_high=hi))
df = pd.DataFrame(rows); df.to_csv("risultati/bootstrap_ci.csv", index=False); print(df.to_string(index=False))
