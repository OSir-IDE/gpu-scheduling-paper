"""Build only the extra DeepSeek-R1 days (June, September) for the validation campaign, same rules as
prepare_validation.py part 5 (thinned to the reference peak-hour GPU work). Writes sim/val/ds_jun.npy, ds_sep.npy."""
import glob, json, sys, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import work_coeffs
a, b = work_coeffs(PerfModel("prof", 8)); rng = np.random.default_rng(0)
ref = pd.read_csv("sim/trace_qwen25_72b_24h.csv"); ref = ref[~ref.imputed]
REF_PEAK = np.bincount((ref.arrival_s // 3600).astype(int), weights=a * ref.input_tokens + b * ref.output_tokens).max()
for name, folder, start in (("ds_jun", "dl/m_deepseek_r1_jun", "1970-06-22 23:00"), ("ds_sep", "dl/m_deepseek_r1_sep", "1970-09-08 00:00")):
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{folder}/rg*.parquet"))]).drop_duplicates().sort_values("started_at")
    t0 = pd.Timestamp(start); df = df[(df.started_at >= t0) & (df.started_at < t0 + pd.Timedelta(hours=24)) & (df.it > 0) & (df.ot > 0)]
    T = np.c_[(df.started_at - t0).dt.total_seconds(), df.it.clip(1, 32768), df.ot.clip(1, 8192)].astype(float)
    hw = np.bincount((T[:, 0] // 3600).astype(int), weights=a * T[:, 1] + b * T[:, 2], minlength=24)
    f = min(1.0, REF_PEAK / hw.max()); T = T[rng.random(len(T)) < f]; T = T[np.argsort(T[:, 0], kind="stable")]
    np.save(f"sim/val/{name}.npy", T)
    print(name, f"{len(df):,} raw, sample {f:.3f} -> {len(T):,} requests; hours with traffic {(hw > 0).sum()}; peak/trough {hw.max() / max(hw[hw > 0].min(), 1e-9):.1f}")
