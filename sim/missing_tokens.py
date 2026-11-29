import sys, fsspec, pyarrow.parquet as pq, pandas as pd, numpy as np
URL="https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
with fsspec.open(URL, mode="rb", block_size=8*1024*1024, cache_type="readahead").open() as fh:
    pf = pq.ParquetFile(fh); t = pf.read_row_group(1500)
pq.write_table(t, "dl/rg1500_full.parquet")
df = t.to_pandas(); names = pd.read_csv("dl/chute_models.csv").set_index("chute_id").name
q = df[df.chute_id.map(names) == "Qwen/Qwen2.5-72B-Instruct"].copy()
q["lat"] = (q.completed_at - q.started_at).dt.total_seconds()
q["missing"] = ~((q.it > 0) & (q.ot > 0))
print("righe:", len(q), " mancanti:", q.missing.mean().round(3))
print("\nfunction_name x missing:\n", pd.crosstab(q.function_name, q.missing, margins=True).head(15))
for k, g in q.groupby("missing"):
    print(f"\nmissing={k}: n={len(g)}  ttft null={g.ttft.isna().mean():.3f}  completed null={g.completed_at.isna().mean():.3f}  "
          f"it null={g.it.isna().mean():.3f} it==0={(g.it==0).mean():.3f} ot==0={(g.ot==0).mean():.3f}  "
          f"lat p10/50/90={g.lat.quantile([.1,.5,.9]).round(2).tolist()}  utenti distinti={g.user_id.nunique()}  rehash>0={(g.rehash_round>0).mean():.3f}")
m = q[q.missing]
print("\nvalori it/ot nelle mancanti (prime combinazioni):\n", m.groupby([m.it.isna(), m.ot.isna(), m.it.fillna(-1).clip(upper=1), m.ot.fillna(-1).clip(upper=1)]).size())
top = m.user_id.value_counts(); print("\nquota del primo utente tra le mancanti:", round(top.iloc[0]/len(m),3), " top5:", round(top.head(5).sum()/len(m),3))
print("quota mancanti per i 5 utenti principali:", {u[:8]: round(q[q.user_id==u].missing.mean(),2) for u in top.head(5).index})
print("arrivi/min delle mancanti p50/p95:", m.groupby(((m.started_at-q.started_at.min()).dt.total_seconds()//60)).size().quantile([.5,.95]).tolist())
