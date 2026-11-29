"""External check: does the simulated autoscaler follow the capacity the real platform used?
Counts the distinct Chutes instances that served Qwen2.5-72B in each hour of the reference day (observed) and
compares the hourly pattern with the replicas billed by our standard and clairvoyant autoscalers (simulated).
The GPUs behind one real instance are unknown, so only the shape is compared (correlation and peak/trough).
Run from the project folder: python sim/val_observed_instances.py -> risultati/val_observed_instances.csv, fig12"""
import glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.concat([pd.read_parquet(f, columns=["instance_id", "started_at"]) for f in sorted(glob.glob("dl/q24/rg*.parquet"))]).drop_duplicates()
t0 = pd.Timestamp("1970-04-19 20:00"); df = df[(df.started_at >= t0) & (df.started_at < t0 + pd.Timedelta(hours=24))]
hr = ((df.started_at - t0).dt.total_seconds() // 3600).astype(int)
obs = df.groupby(hr).instance_id.nunique().reindex(range(24), fill_value=0)
an = json.load(open("risultati/animation_data_24h.json"))
sim = {}
for k in ("reactive", "token_aware", "oracle"):
    p = an["policies"][k]; t = np.array(p["t"]); billed = np.array(p["active"]) + np.array(p["starting"]) + np.array(p["draining"])
    sim[k] = pd.Series(billed).groupby((t // 3600).astype(int).clip(0, 23)).mean().reindex(range(24))
dem = pd.Series(an["demand"]["tok_in"]).groupby(np.arange(len(an["demand"]["tok_in"])) // 60).sum().reindex(range(24))
out = pd.DataFrame({"hour": range(24), "observed_instances": obs.values, "sim_standard_replicas": sim["reactive"].values.round(2),
                    "sim_clairvoyant_replicas": sim["oracle"].values.round(2), "input_tokens": dem.values})
out.to_csv("risultati/val_observed_instances.csv", index=False)
for k in ("sim_standard_replicas", "sim_clairvoyant_replicas", "input_tokens"):
    print(f"correlation observed instances vs {k}: {np.corrcoef(out.observed_instances, out[k])[0,1]:.2f}")
print("observed peak/trough:", round(obs.max() / max(1, obs[obs > 0].min()), 1), " simulated standard peak/trough:", round(sim["reactive"].max() / sim["reactive"].min(), 1))
fig, ax = plt.subplots(figsize=(8.4, 3.4)); ax2 = ax.twinx()
ax.plot(out.hour, out.observed_instances, "o-", color="#13202D", label="Observed: Chutes instances serving Qwen2.5-72B")
ax2.plot(out.hour, out.sim_standard_replicas, "s--", color="#d97706", label="Simulated: standard autoscaler replicas")
ax2.plot(out.hour, out.sim_clairvoyant_replicas, "^--", color="#059669", label="Simulated: clairvoyant autoscaler replicas")
ax.set_xlabel("Hour of the 24-hour window"); ax.set_ylabel("Observed instances"); ax2.set_ylabel("Simulated replicas (8 GPUs)")
ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="lower center", ncol=2)
ax.set_title("Does the simulated fleet follow the real platform's fleet over the day? (shape only: GPUs per instance unknown)", fontsize=9, loc="left")
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig("risultati/fig12_observed_instances.png", dpi=200); print("written fig12")
