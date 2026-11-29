"""Ricalcola dal Parquet ORIGINALE Harvard/Chutes le statistiche del trace e le confronta con il CSV estratto.
Uso: python sim/verify_raw_trace.py --row-group 1500 --csv sim/trace_rg1500.csv [--local file.parquet]
Senza --local legge solo quel row group (~15 MB) dal bucket pubblico tramite HTTP Range."""
import argparse, json, numpy as np, pandas as pd, pyarrow.parquet as pq
URL = "https://harvardsys-datasets.s3.us-east-1.amazonaws.com/2026_chutes_anonymized/chutes_trace.parquet"
ap = argparse.ArgumentParser(); ap.add_argument("--row-group", type=int, default=1500)
ap.add_argument("--csv", default="sim/trace_rg1500.csv"); ap.add_argument("--local"); ap.add_argument("--models", default="dl/chute_models.csv")
ap.add_argument("--out", default="risultati/verifica_trace_grezzo.json"); a = ap.parse_args()
if a.local: df = pq.read_table(a.local).to_pandas()
else:
    import fsspec
    with fsspec.open(URL, mode="rb", block_size=8*1024*1024, cache_type="readahead").open() as fh:
        pf = pq.ParquetFile(fh); df = pf.read_row_group(a.row_group).to_pandas()
names = pd.read_csv(a.models).set_index("chute_id").name
q = df[df.chute_id.map(names) == "Qwen/Qwen2.5-72B-Instruct"].sort_values("started_at")
ok = (q.it > 0) & (q.ot > 0); m = q[~ok]; v = q[ok]
lat = (q.completed_at - q.started_at).dt.total_seconds()
rep = {
  "row_group": a.row_group, "righe_row_group": len(df), "righe_qwen25_72b": len(q),
  "righe_senza_token": int((~ok).sum()), "quota_senza_token": round(float((~ok).mean()), 4),
  "durata_min": round((q.started_at.max() - q.started_at.min()).total_seconds()/60, 2),
  "senza_token": {"it_nulli": float(m.it.isna().mean()), "ot_nulli": float(m.ot.isna().mean()), "ttft_nulli": float(m.ttft.isna().mean()),
                  "completed_nulli": round(float(m.completed_at.isna().mean()), 4),
                  "latenza_p10_p50_p90_s": [round(float(x), 3) for x in lat[~ok].quantile([.1, .5, .9])],
                  "utenti_distinti": int(m.user_id.nunique()),
                  "quota_primo_utente": round(float(m.user_id.value_counts().iloc[0]/len(m)), 4),
                  "function_name": m.function_name.value_counts().to_dict(),
                  "arrivi_al_minuto_p50_p95": [float(x) for x in m.groupby((m.started_at - q.started_at.min()).dt.total_seconds()//60).size().quantile([.5, .95])]},
  "con_token": {"input_p50_p95_max": [float(x) for x in v.it.quantile([.5, .95, 1.0])], "output_p50_p95_max": [float(x) for x in v.ot.quantile([.5, .95, 1.0])],
                "latenza_p50_s": round(float(lat[ok].median()), 3), "ttft_p50_s": round(float(v.ttft.median()), 3), "utenti_distinti": int(v.user_id.nunique()),
                "quota_oltre_4096_token": round(float(((v.it + v.ot) > 4096).mean()), 4)},
}
c = pd.read_csv(a.csv); cv = c[~c.imputed]
checks = {
  "stesso_numero_righe": len(c) == len(q),
  "stesso_numero_senza_token": int(c.imputed.sum()) == rep["righe_senza_token"],
  "token_input_identici": bool(np.array_equal(cv.input_tokens.values, v.it.clip(upper=32768).round().astype(int).values)),
  "token_output_identici": bool(np.array_equal(cv.output_tokens.values, v.ot.clip(upper=8192).round().astype(int).values)),
  "arrivi_identici_entro_1us": bool(np.allclose(c.arrival_s.values, (q.started_at - q.started_at.min()).dt.total_seconds().values, atol=1e-6)),
  "righe_troncate_input_32768": int((v.it > 32768).sum()), "righe_troncate_output_8192": int((v.ot > 8192).sum()),
}
rep["confronto_con_csv"] = checks
json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
