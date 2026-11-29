"""Build the traces for the validation campaign (saved as sim/val/<name>.npy: arrival_s, input, output tokens).
24-hour traces are thinned at random so their busiest hour carries the same GPU work as the Qwen2.5-72B
reference day (as in build_model_traces.py); a pooled trace and its parts share one thinning factor.
 - qwen_imputed: reference day INCLUDING requests without token counts (sizes drawn from complete requests)
 - burst_high / burst_mid / burst_low: BurstGPT (Azure OpenAI GPT, real clock, 61 days) "typical days", built by
   stacking all days of a weekday group by time of day (busiest, middle and quietest weekday groups)
 - burst_conv / burst_api / burst_both: BurstGPT chat vs. API traffic on the stacked all-days profile (real-clock pooling)
 - azure_code / azure_conv / azure_both: Azure LLM inference trace 2023, one real hour each, same hour
 - ds_jun / ds_sep: DeepSeek-R1 days in June and September from the Chutes trace (if downloaded)
Run from the project folder: python sim/prepare_validation.py"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import work_coeffs
a, b = work_coeffs(PerfModel("prof", 8)); os.makedirs("sim/val", exist_ok=True)
rng = np.random.default_rng(0)
def arr(t, i, o): return np.c_[np.asarray(t, float), np.asarray(i, float).clip(1, 32768), np.asarray(o, float).clip(1, 8192)]
def peak_work(T): return np.bincount((T[:, 0] // 3600).astype(int), weights=a * T[:, 1] + b * T[:, 2]).max()
def save(name, T): T = T[np.argsort(T[:, 0], kind="stable")]; np.save(f"sim/val/{name}.npy", T); info[name] = int(len(T)); return T
info = {}
ref = pd.read_csv("sim/trace_qwen25_72b_24h.csv"); R = arr(ref.arrival_s[~ref.imputed], ref.input_tokens[~ref.imputed], ref.output_tokens[~ref.imputed])
REF_PEAK = peak_work(R)
def thin(T, f): return T[rng.random(len(T)) < f]
# 1. reference day with the requests that lack token counts (already imputed in the csv)
save("qwen_imputed", arr(ref.arrival_s, ref.input_tokens, ref.output_tokens))
# 2. BurstGPT typical days
bg = pd.read_csv("dl/ext/burstgpt/BurstGPT_without_fails_1.csv")
bg = bg[(bg["Request tokens"] > 0) & (bg["Response tokens"] > 0)]
day = (bg.Timestamp // 86400).astype(int); tod = bg.Timestamp % 86400
groups = bg.groupby(day % 7).size().sort_values()
G = {"burst_low": [groups.index[0], groups.index[1]], "burst_mid": [groups.index[3], groups.index[4]], "burst_high": [groups.index[5], groups.index[6]]}
for name, wd in G.items():
    m = (day % 7).isin(wd).values
    T = arr(tod[m], bg["Request tokens"][m], bg["Response tokens"][m])
    f = min(1.0, REF_PEAK / peak_work(T)); save(name, thin(T, f)); info[name + "_sample"] = round(f, 4)
# 3. BurstGPT chat vs API, real clock, all days stacked
Tall = arr(tod, bg["Request tokens"], bg["Response tokens"]); f = min(1.0, REF_PEAK / peak_work(Tall))
keep = rng.random(len(Tall)) < f; conv = (bg["Log Type"] == "Conversation log").values
save("burst_both", Tall[keep]); save("burst_conv", Tall[keep & conv]); save("burst_api", Tall[keep & ~conv]); info["burst_pool_sample"] = round(f, 4)
# 4. Azure 2023, one hour each, same clock
az = {}
for k in ("code", "conv"):
    x = pd.read_csv(f"dl/ext/azure2023/AzureLLMInferenceTrace_{k}.csv"); x["t"] = pd.to_datetime(x.TIMESTAMP); az[k] = x
t0 = min(az["code"].t.min(), az["conv"].t.min())
for k, x in az.items():
    save(f"azure_{k}", arr((x.t - t0).dt.total_seconds(), x.ContextTokens, x.GeneratedTokens))
save("azure_both", np.vstack([np.load("sim/val/azure_code.npy"), np.load("sim/val/azure_conv.npy")]))
# 5. extra DeepSeek-R1 days (Chutes)
for name, folder, start in (("ds_jun", "dl/m_deepseek_r1_jun", "1970-06-22 23:00"), ("ds_sep", "dl/m_deepseek_r1_sep", "1970-09-08 00:00")):
    fs = sorted(glob.glob(f"{folder}/rg*.parquet"))
    if not fs: continue
    df = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates().sort_values("started_at")
    t0 = pd.Timestamp(start); df = df[(df.started_at >= t0) & (df.started_at < t0 + pd.Timedelta(hours=24)) & (df.it > 0) & (df.ot > 0)]
    if len(df) < 1000: continue
    T = arr((df.started_at - t0).dt.total_seconds(), df.it, df.ot)
    hw = np.bincount((T[:, 0] // 3600).astype(int), weights=a * T[:, 1] + b * T[:, 2], minlength=24)
    f = min(1.0, REF_PEAK / hw.max()); save(name, thin(T, f)); info[name + "_sample"] = round(f, 4); info[name + "_hours_with_traffic"] = int((hw > 0).sum())
json.dump(info, open("sim/val/info.json", "w"), indent=1); print(json.dumps(info, indent=1))
