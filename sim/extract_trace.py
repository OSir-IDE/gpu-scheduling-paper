"""Estrae il trace di Qwen2.5-72B. Le richieste senza conteggio token (it/ot mancanti)
hanno comunque occupato le istanze: i loro token vengono imputati campionando
(bootstrap) dalla distribuzione empirica delle richieste complete."""
import sys, numpy as np, pandas as pd
rg, models_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
MODEL = sys.argv[4] if len(sys.argv) > 4 else "Qwen/Qwen2.5-72B-Instruct"
names = pd.read_csv(models_csv).set_index("chute_id").name
df = pd.read_parquet(rg); df = df[df.chute_id.map(names) == MODEL].sort_values("started_at")
ok = (df.it > 0) & (df.ot > 0)
rng = np.random.default_rng(0)
idx = rng.integers(0, ok.sum(), (~ok).sum())
df.loc[~ok, "it"] = df.loc[ok, "it"].values[idx]; df.loc[~ok, "ot"] = df.loc[ok, "ot"].values[idx]
t0 = df.started_at.min()
tr = pd.DataFrame({"arrival_s": (df.started_at - t0).dt.total_seconds(),
                   "input_tokens": df.it.clip(upper=32768).round().astype(int),
                   "output_tokens": df.ot.clip(upper=8192).round().astype(int),
                   "imputed": (~ok).values,
                   "obs_ttft_s": df.ttft,
                   "obs_latency_s": (df.completed_at - df.started_at).dt.total_seconds(),
                   "instance_id": df.instance_id})
tr.to_csv(out, index=False)
print(len(tr), "richieste;", f"{(~ok).mean():.0%} imputate;", round(tr.arrival_s.max()/60, 1), "min")
print("richieste senza token: latenza osservata p50 =", round(tr[tr.imputed].obs_latency_s.median(),2), "s, con token:", round(tr[~tr.imputed].obs_latency_s.median(),2))
