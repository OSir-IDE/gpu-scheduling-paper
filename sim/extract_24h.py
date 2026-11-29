"""Build a 24-hour Qwen2.5-72B trace from the per-row-group extracts in dl/q24 (same rules as extract_trace.py:
input clipped at 32,768 and output at 8,192 tokens; rows without token counts kept and flagged as imputed).
Window: 1970-04-19 20:00 to 1970-04-20 20:00 (normalised trace clock; contains the reference window rg1500)."""
import glob, numpy as np, pandas as pd
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("dl/q24/rg*.parquet"))]).drop_duplicates().sort_values("started_at")
t0, t1 = pd.Timestamp("1970-04-19 20:00"), pd.Timestamp("1970-04-20 20:00")
df = df[(df.started_at >= t0) & (df.started_at < t1)]
ok = (df.it > 0) & (df.ot > 0)
rng = np.random.default_rng(0); idx = rng.integers(0, ok.sum(), (~ok).sum())
it = df.it.copy(); ot = df.ot.copy()
it[~ok] = df.it[ok].values[idx]; ot[~ok] = df.ot[ok].values[idx]
tr = pd.DataFrame({"arrival_s": (df.started_at - t0).dt.total_seconds(), "input_tokens": it.clip(upper=32768).round().astype(int),
                   "output_tokens": ot.clip(upper=8192).round().astype(int), "imputed": (~ok).values})
tr.to_csv("sim/trace_qwen25_72b_24h.csv", index=False)
v = tr[~tr.imputed]
print(f"{len(tr)} rows, {len(v)} with tokens ({len(v)/len(tr):.0%}); span {tr.arrival_s.max()/3600:.2f} h; "
      f"input p50 {v.input_tokens.median():.0f}, output p50 {v.output_tokens.median():.0f}")
