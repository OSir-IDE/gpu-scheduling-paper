"""Cross-check of the simulator with a closed-form queueing approximation (in the spirit of Ramani & Tantawi, 2026).
No event simulation: only per-block averages of the trace and the same GPU timing profile.
Per replica, for an arrival rate lam (requests/s, routing splits traffic evenly over n replicas):
  - prefill takes a share p = lam * E[in] * a of each second (a = replica-seconds per prefill token);
  - by Little's law B = lam * E[out] * TPOT requests are decoding at once;
  - TPOT = t_dec(B) / (1 - p), solved as a fixed point (t_dec = decode iteration time at batch B);
  - TTFT = own prefill time + waiting for the prefill server, an M/G/1 tail P(W > x) = p * exp(-(1-p) x / r),
    r = E[s^2] / (2 E[s]) (mean residual prefill time).
A request is on time if TTFT <= 2 s and TPOT <= 50 ms. The predicted minimum is the fewest 8-GPU replicas such
that every evaluation period (each hour for days, the whole window for 98-minute windows) has >= 95% on time,
with load taken in 1-minute blocks. Compared with the simulator's minimum fixed fleet for 15 cases.
Run from the project folder: python sim/analytic_queue.py -> risultati/analytic_queue.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "sim")
from perf_model import PerfModel; from autoscale import work_coeffs
from simulator import MAX_SEQS
PM = PerfModel("prof", 8); A, _ = work_coeffs(PM)
import os; BLK = float(os.environ.get("BLK", 60))
def load(src):
    if src.endswith(".npy"): T = np.load(f"sim/val/{src}")
    else:
        tr = pd.read_csv(f"sim/{src}"); tr = tr[~tr.imputed]; T = tr[["arrival_s", "input_tokens", "output_tokens"]].values
    return T.astype(float)
def tpot(lam, ein, eout, ctx):
    p = lam * ein * A
    if p >= 1: return np.inf, p
    t = 0.03
    for _ in range(60):
        B = min(MAX_SEQS, max(1.0, lam * eout * t))
        t_new = PM.iter_time(int(round(B)), B * ctx, []) / (1 - p)
        if lam * eout * t_new > MAX_SEQS: return np.inf, p          # batch limit reached: queue grows
        if abs(t_new - t) < 1e-6: break
        t = 0.5 * t + 0.5 * t_new
    return t_new, p
def on_time_share(blk, n):
    lam = len(blk) / BLK / n
    if lam == 0: return 1.0
    pin, pout = blk[:, 1], np.maximum(1, blk[:, 2])
    ein, eout = pin.mean(), pout.mean(); ctx = (pin + pout / 2).mean()
    tp, p = tpot(lam, ein, eout, ctx)
    if not np.isfinite(tp) or p >= 1: return 0.0
    s = pin * A; r = (s ** 2).mean() / (2 * s.mean())
    pw = np.where(s >= 2.0, 1.0, p * np.exp(-(1 - p) * np.clip(2.0 - s, 0, None) / r))
    ok_tpot = (tp <= 0.05) | (pout <= 1)
    return float(((1 - pw) * ok_tpot).mean())
def predict(T, period):
    blk_id = (T[:, 0] // BLK).astype(int); per = (T[:, 0] // period).astype(int)
    blocks = [(per[blk_id == b][0], T[blk_id == b]) for b in np.unique(blk_id)]
    for n in range(1, 80):
        ok, cnt = {}, {}
        for pr, blk in blocks:
            ok[pr] = ok.get(pr, 0) + on_time_share(blk, n) * len(blk); cnt[pr] = cnt.get(pr, 0) + len(blk)
        if all(ok[pr] / cnt[pr] >= 0.95 for pr in cnt if cnt[pr] >= 200): return n
    return None
CASES = [  # label, trace, evaluation period (s), simulator's minimum fixed GPUs (results register / CSVs)
    ("Window rg1500 (reference)", "trace_qwen25_72b.csv", 1e9, 40), ("Window rg1490", "trace_rg1490.csv", 1e9, 32),
    ("Window rg1501", "trace_rg1501.csv", 1e9, 40), ("Window rg1505", "trace_rg1505.csv", 1e9, 24),
    ("Day Qwen2.5-72B", "trace_qwen25_72b_24h.csv", 3600, 40), ("Day DeepSeek-R1 April", "trace_deepseek_r1_24h.csv", 3600, 32),
    ("Day Gemma-3-12B", "trace_gemma3_12b_24h.csv", 3600, 32), ("Day Qwen3-32B", "trace_qwen3_32b_24h.csv", 3600, 32),
    ("Day DeepSeek-R1 June", "ds_jun.npy", 3600, 32), ("Day DeepSeek-R1 September", "ds_sep.npy", 3600, 24),
    ("BurstGPT busy day", "burst_high.npy", 3600, 24, 4), ("BurstGPT middle day", "burst_mid.npy", 3600, 12, 4),
    ("BurstGPT quiet day", "burst_low.npy", 3600, 8, 4), ("Day Qwen2.5-72B, 4-GPU replicas", "trace_qwen25_72b_24h.csv", 3600, 44, 4)]
def main():
    rows = []
    global PM, A
    for case in CASES:
        lab, src, period, sim_gpus = case[:4]; tp = case[4] if len(case) > 4 else 8
        PM = PerfModel("prof", tp); A, _ = work_coeffs(PM)
        n = predict(load(src), period)
        rows.append(dict(case=lab, gpus_per_replica=tp, simulator_gpus=sim_gpus, analytic_gpus=tp * n if n else None,
                         diff_replicas=(n - sim_gpus // tp) if n else None)); print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv("risultati/analytic_queue.csv", index=False); print(df.to_string(index=False))
    d = df.diff_replicas.dropna()
    print(f"exact: {(d == 0).sum()}/{len(d)}, within one replica: {(d.abs() <= 1).sum()}/{len(d)}, corr {np.corrcoef(df.simulator_gpus, df.analytic_gpus)[0,1]:.2f}")

if __name__ == "__main__":
    main()
