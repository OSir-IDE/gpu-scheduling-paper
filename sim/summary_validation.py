"""Summary of the validation campaign: one row per test, cheapest setting that meets 95% on time in every hour.
Reads risultati/validation_runs.csv plus the earlier day-level results; writes risultati/validation_summary.csv,
validation_pooling.csv, validation_queue.csv and fig13_validation.png (savings by test: robustness at a glance)."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "risultati"; v = pd.read_csv(os.path.join(R, "validation_runs.csv"))
ok = lambda d: d[(d.slo >= .95) & (d.worst_hour >= .95)]
rows = []
# earlier results (reference and other model days), for context
prev = pd.read_csv(os.path.join(R, "ext_forecast_summary.csv"))
for day, lab in (("Qwen2.5-72B (ref.)", "Reference: Qwen2.5-72B day, Qwen timings"), ("DeepSeek-R1", "DeepSeek-R1, April"), ("Qwen3-32B", "Qwen3-32B, September")):
    d = prev[(prev.day == day) & (prev.cold_s == 60)].set_index("scaler").saving_pct
    rows.append(dict(test=lab, group="earlier", standard=d.get("reactive"), forecast=d.get("forecast"), clairvoyant=d.get("oracle")))
A = v[v.kind == "A"]
for scen, d in A.groupby("scenario", sort=False):
    f = ok(d[d.scaler == "fixed"]); base = f.gpu_hours.min() if len(f) else np.nan
    r = dict(test=scen, group="validation", fixed_gpus=int(f.gpus.min()) if len(f) else None, fixed_gpu_hours=round(base, 1) if len(f) else None)
    for sc, name in (("reactive", "standard"), ("forecast", "forecast"), ("oracle", "clairvoyant")):
        g = ok(d[d.scaler == sc]); r[name] = round(100 * (1 - g.gpu_hours.min() / base), 1) if len(g) and not np.isnan(base) else None
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(os.path.join(R, "validation_summary.csv"), index=False); print(S.to_string(index=False))
# pooling with real clocks
P = []
for scen, parts in (("BurstGPT pooling", ("burst_conv", "burst_api", "burst_both")), ("Azure 2023 pooling", ("azure_code", "azure_conv", "azure_both")),
                    ("Azure 2023 pooling, 8-GPU replicas", ("azure_code", "azure_conv", "azure_both"))):
    d = v[(v.kind == "B") & (v.scenario == scen)]
    if not len(d): continue
    g = {t: ok(d[d.trace == t]).gpus.min() for t in parts}
    sep = g[parts[0]] + g[parts[1]]
    if np.isnan(sep) or np.isnan(g[parts[2]]):
        P.append(dict(test=scen, separate_gpus=None, shared_gpus=None, saving_pct=None, note="target not reachable at any size tested")); continue
    P.append(dict(test=scen, separate_gpus=int(sep), shared_gpus=int(g[parts[2]]), saving_pct=round(100 * (1 - g[parts[2]] / sep), 1), note=""))
P = pd.DataFrame(P); P.to_csv(os.path.join(R, "validation_pooling.csv"), index=False); print(P.to_string(index=False))
# queue order on Azure 2023
C = v[v.kind == "C"]; Q = []
for pol, d in C.groupby("scaler"):
    g = d[d.slo >= .95]; Q.append(dict(policy=pol, min_gpus=int(g.gpus.min()) if len(g) else None))
Q = pd.DataFrame(Q); Q.to_csv(os.path.join(R, "validation_queue.csv"), index=False); print(Q.to_string(index=False))
# figure: savings by test
S2 = S[S.test != "Incl. requests without token counts"].iloc[::-1].reset_index(drop=True)  # extreme case, reported separately
fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(S2) + 1.4))
COL = {"standard": "#d97706", "forecast": "#7c3aed", "clairvoyant": "#059669"}
for i, r in S2.iterrows():
    if r.group == "earlier": ax.axhspan(i - .5, i + .5, color="#eef2fb", lw=0)
    for k, m in (("standard", "o"), ("forecast", "s"), ("clairvoyant", "^")):
        x = r[k]
        if pd.isna(x): ax.text(-98, i, "×", color=COL[k], va="center", fontsize=9)
        else: ax.scatter(max(x, -100), i, color=COL[k], marker=m, s=46, zorder=3, label=k if i == 0 else None)
ax.axvline(0, color="#111827", lw=.8); ax.set_yticks(range(len(S2))); ax.set_yticklabels(S2.test, fontsize=8); ax.set_xlim(-102, 65)
ax.set_xlabel("GPU-hour saving vs. fixed provisioning (%) · × = never meets the target")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#e5e7eb", lw=.6)
h = [plt.Line2D([], [], color=COL[k], marker=m, ls="") for k, m in (("standard", "o"), ("forecast", "s"), ("clairvoyant", "^"))]
ax.legend(h, ["Standard autoscaler", "Forecast autoscaler (Holt)", "Clairvoyant autoscaler"], frameon=False, fontsize=8, loc="lower right")
ax.set_title("Robustness of the autoscaling result across timing models, engines, data sets and days\n24 h · 60 s start-up · 95% on time every hour (shaded: earlier results)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig13_validation.png"), dpi=200); print("written fig13")
