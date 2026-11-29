"""Who generates the traffic? User concentration of each 24-hour model day in the Chutes trace, and its link to the
day's peak-to-trough swing. Explains why the Qwen2.5-72B reference day swings about 30-fold: two API clients
switching on and off, not time zones (the trace clock is normalised, so hours are not real clock times).
Run from the project folder: python sim/user_concentration.py -> risultati/user_concentration.csv"""
import glob, pandas as pd
DAYS = {"Qwen2.5-72B (reference)": ("dl/q24", "1970-04-19 20:00"), "DeepSeek-R1 (April)": ("dl/m_deepseek_r1", "1970-04-19 20:00"),
        "Gemma-3-12B (June)": ("dl/m_gemma3_12b", "1970-06-22 23:00"), "Qwen3-32B (September)": ("dl/m_qwen3_32b", "1970-09-08 00:00")}
rows = []
for lab, (folder, start) in DAYS.items():
    df = pd.concat([pd.read_parquet(f, columns=["user_id", "started_at", "it", "ot"]) for f in sorted(glob.glob(f"{folder}/rg*.parquet"))]).drop_duplicates()
    t0 = pd.Timestamp(start); df = df[(df.started_at >= t0) & (df.started_at < t0 + pd.Timedelta(hours=24))]
    df = df.assign(tok=df.it.fillna(0) + df.ot.fillna(0), h=((df.started_at - t0).dt.total_seconds() // 3600).astype(int))
    u = df.groupby("user_id").tok.sum().sort_values(ascending=False); hourly = df.groupby("h").tok.sum().reindex(range(24), fill_value=0)
    rows.append(dict(day=lab, users=len(u), top1_share=round(u.iloc[0] / u.sum(), 3), top2_share=round(u.iloc[:2].sum() / u.sum(), 3),
                     top5_share=round(u.iloc[:5].sum() / u.sum(), 3), hourly_tokens_peak_over_trough=round(hourly.max() / max(1, hourly[hourly > 0].min()), 1)))
out = pd.DataFrame(rows); out.to_csv("risultati/user_concentration.csv", index=False); print(out.to_string(index=False))
