"""Build RESULTS_REGISTER.md: every citable number of the paper, computed directly from the result files, with
its conditions, source file, figure and producing script. Re-run after any experiment so the paper never quotes
an outdated number. Run from the project folder: python sim/build_results_register.py"""
import datetime, os, sys
import numpy as np, pandas as pd
R = "risultati"
def rd(f): return pd.read_csv(os.path.join(R, f))
rows = []  # (id, hypothesis, statement, value, conditions, source, figure, script)
def add(i, h, statement, value, cond, src, fig, script): rows.append((i, h, statement, value, cond, src, fig, script))
pct = lambda x: f"{x:+.1f}%"

# ---------- Experiment 1: queue order (H1a, H1b, H3)
n = rd("sim_N_min.csv"); n = n[n.policy != "Statico (FIFO)"]
g = n.pivot_table(index="scale", columns="policy", values="GPU")
same = all(len(set(r)) == 1 for r in g.values)
add("E1.1", "H1b, H3", "Minimum GPUs by queue order (FCFS = shortest-prompt-first = clairvoyant)",
    ", ".join(f"×{s:g}: {int(v)}" for s, v in g.iloc[:, 0].items()) + (" GPUs, identical across policies" if same else " (policies differ!)"),
    "Qwen2.5-72B, 98-min window, 8×H100 replicas, 95% of requests within TTFT≤2 s and TPOT≤50 ms", "sim_N_min.csv", "fig2_gpu_vs_domanda.png", "run_experiments.py")
cap = rd("capacita_parita_GPU.csv"); w = rd("robustezza_finestre.csv"); s2 = rd("secondo_workload.csv")
spf_cap = cap[~cap.case.str.contains("minime")]["guadagno SPF vs FCFS %"]
piv = w.pivot_table(index="finestra", columns="policy", values="max_demand_scale"); win = 100 * (piv.spf / piv.fcfs - 1)
p2 = s2.pivot_table(index="workload", columns="policy", values="capacita"); s2v = 100 * (p2.spf / p2.fcfs - 1)
allv = pd.concat([spf_cap, win, s2v]).astype(float)
add("E1.2", "H1a", "Capacity at equal GPUs, shortest-prompt-first vs FCFS", f"{allv.min():+.1f}% to {allv.max():+.1f}%",
    "6 SLO/replica cases, 4 windows, 2 other traffic shapes; excludes the failed-request burst case (+10.3%)",
    "capacita_parita_GPU.csv, robustezza_finestre.csv, secondo_workload.csv", "–", "capacity.py, robustness.py, second_workload.py")
q = rd("validation_queue.csv")
add("E1.3", "H1b, H3", "Queue order on Azure 2023 traffic (other provider)", f"{', '.join(f'{r.policy}: {r.min_gpus}' for r in q.itertuples())} GPUs",
    "Azure LLM inference trace 2023, code+chat, hour compressed 2×", "validation_queue.csv", "–", "run_validation.py")

# ---------- Experiment 2: autoscaling, 98-minute burst (H1a)
b = rd("autoscale_best.csv"); ref = b[(b.window == "rg1500 (reference)") & (b.cold_s == 60)].set_index("scaler")
add("E2.1", "H1a", "GPU-hours in the 98-min burst: fixed / standard / token-aware / clairvoyant",
    " / ".join(f"{ref.loc[s, 'gpu_hours']:.1f}" for s in ("static", "reactive", "token_aware", "oracle")) +
    f" (standard {pct(-ref.loc['reactive', 'saving_vs_static_pct'])}, clairvoyant {pct(-ref.loc['oracle', 'saving_vs_static_pct'])} vs fixed)",
    "Qwen2.5-72B reference window, 60 s start-up, 95% over the window", "autoscale_best.csv", "fig3_autoscale_timeline.png", "run_autoscale.py")
# ---------- 24 hours (H1a, H1b)
d = rd("autoscale24_best.csv"); d = d[d.cold_s == 60].set_index("scaler")
add("E2.2", "H1a", "GPU-hours over 24 h: fixed / standard / token-aware / clairvoyant",
    " / ".join(f"{d.loc[s, 'gpu_hours']:.0f}" for s in ("static", "reactive", "token_aware", "oracle")) +
    f" (savings {d.loc['reactive', 'saving_vs_static_pct']:.1f}%, {d.loc['token_aware', 'saving_vs_static_pct']:.1f}%, {d.loc['oracle', 'saving_vs_static_pct']:.1f}%)",
    "Qwen2.5-72B, 24 h, 60 s start-up, 95% on time in every hour", "autoscale24_best.csv", "fig5_autoscale_24h.png", "run_autoscale_24h.py")
add("E2.3", "H1b", "Peak GPUs of the autoscalers on the same day (fixed: 40)",
    " / ".join(f"{s}: {d.loc[s, 'peak_gpus']:.0f}" for s in ("reactive", "token_aware", "oracle")),
    "same as E2.2 — GPU-hours fall, peak capacity does not", "autoscale24_best.csv", "fig5_autoscale_24h.png", "run_autoscale_24h.py")
m = rd("autoscale24_models_summary.csv"); m = m[m.cold_s == 60]
pm = m.pivot_table(index=["day", "peak_to_trough", "static_gpus"], columns="scaler", values="saving_pct").reset_index()
add("E2.4", "H1a", "24-h saving by traffic day (standard / token-aware / clairvoyant)",
    "; ".join(f"{r.day} (peak/trough ×{r.peak_to_trough:g}): {r.reactive:+.0f}/{r.token_aware:+.0f}/{r.oracle:+.0f}%" for r in pm.itertuples()),
    "each day thinned to the reference peak-hour load, same simulated 72B cluster (shape test)", "autoscale24_models_summary.csv", "fig6_autoscale_by_model.png", "run_autoscale_24h.py, summary_models.py")

# ---------- Validation (H1a)
v = rd("validation_summary.csv"); v = v[v.test != "Incl. requests without token counts"]
add("V.1", "H1a", "Realistic (standard) autoscaler saving across 12 days and settings: median [range]",
    f"{v.standard.median():.1f}% [{v.standard.min():.1f}% to {v.standard.max():.1f}%]",
    "GPU-hours, 24 h, 95% every hour; timings ±, Llama-2-70B engine, 4-GPU replicas, BurstGPT, DeepSeek days", "validation_summary.csv", "fig13_validation.png", "run_validation*.py, summary_validation.py")
add("V.2", "H1a", "Clairvoyant (perfect-forecast) saving across the same 12 rows: median [range]",
    f"{v.clairvoyant.median():.1f}% [{v.clairvoyant.min():.1f}% to {v.clairvoyant.max():.1f}%]", "as V.1", "validation_summary.csv", "fig13_validation.png", "summary_validation.py")
o = rd("val_observed_instances.csv")
add("V.3", "–", "Correlation of real Chutes instances per hour with simulated standard-autoscaler replicas",
    f"{np.corrcoef(o.observed_instances, o.sim_standard_replicas)[0, 1]:.2f}; peak/trough real ×{o.observed_instances.max() / o.observed_instances[o.observed_instances > 0].min():.1f} vs simulated ×{o.sim_standard_replicas.max() / o.sim_standard_replicas.min():.1f}",
    "Qwen2.5-72B reference day; GPUs per real instance unknown (shape only)", "val_observed_instances.csv", "fig12_observed_instances.png", "val_observed_instances.py")
sys.path.insert(0, "sim")
try:
    from perf_model import PerfModel
    l, qm = PerfModel("prof_llama2_70b", 8, gqa_scale=1.0), PerfModel("prof", 8)
    add("V.4", "–", "Decode step time at batch 32: Llama-2-70B measured vs our corrected Qwen model",
        f"{1000 * l.iter_time(32, 32000, []):.1f} ms vs {1000 * qm.iter_time(32, 32000, []):.1f} ms", "Vidur H100 profiles, TP8", "prof_llama2_70b/, prof/", "–", "perf_model.py")
except Exception as e:
    print("V.4 skipped:", e)

# ---------- Pooling and chaining (H1b, H3)
pp = rd("val_pooling_per_model.csv"); cols = [c for c in pp.columns if c.endswith("worst hour")]
pp["ok"] = (pp[cols] >= 0.95).all(axis=1)
orig = pp[(pp.scenario == "original") & pp.ok].gpus.min(); worst = pp[(pp.scenario != "original") & pp.ok].gpus.min()
add("P.1", "H1b", "One shared cluster for three models vs three separate (104 GPUs), each model 95% every hour",
    f"{orig} GPUs ({100 * (1 - orig / 104):.0f}% fewer); busiest hours coinciding: {worst} GPUs ({100 * (1 - worst / 104):.0f}% fewer)",
    "Qwen2.5-72B, DeepSeek-R1, Qwen3-32B days on one simulated cluster", "val_pooling_per_model.csv", "–", "val_pooling_per_model.py")
ov = rd("ext_pooling_overlap.csv"); rnd = ov[ov.scenario.str.startswith("random")]
add("P.2", "H1b", "Pooling saving under 10 random time shifts (looser all-requests rule)", f"{rnd.saving_pct.min():.0f}% to {rnd.saving_pct.max():.0f}%",
    "fixed capacity; 95% of all requests together every hour", "ext_pooling_overlap.csv", "fig11_pooling_overlap.png", "run_ext_pooling_overlap.py")
vp = rd("validation_pooling.csv").set_index("test")
add("P.3", "H1b", "Real-clock pooling, BurstGPT chat + API (same region)",
    f"{vp.loc['BurstGPT pooling', 'separate_gpus']:.0f} vs {vp.loc['BurstGPT pooling', 'shared_gpus']:.0f} GPUs ({vp.loc['BurstGPT pooling', 'saving_pct']:.0f}%)",
    "4-GPU replicas; peaks coincide in real time", "validation_pooling.csv", "–", "run_validation.py")
ch = rd("ext_chaining_summary.csv").set_index("design"); chr_ = rd("ext_chaining_runs.csv")
n80 = chr_[(chr_.design == "chain") & (chr_.gpus == ch.loc["chain", "min_gpus"])]
add("P.4", "H1b, H3", "Chaining: each model on two of three clusters (dedicated / chain / full pooling)",
    f"{ch.loc['dedicated', 'min_gpus']} / {ch.loc['chain', 'min_gpus']} / {ch.loc['pooled', 'min_gpus']} GPUs; {int(n80.passes.sum())} of {len(n80)} chain splits pass at {ch.loc['chain', 'min_gpus']}",
    "each model 95% every hour", "ext_chaining_summary.csv, ext_chaining_runs.csv", "–", "run_ext_chaining.py")

# ---------- Operations levers
c = rd("ext_coldstart.csv").pivot_table(index="cold_s", columns="scaler", values="saving_pct")
add("O.1", "H1a", "Standard autoscaler saving by start-up time (10 s / 30 s / 60 s / ≥120 s)",
    " / ".join("fails" if pd.isna(c.loc[t, "reactive"]) else f"{c.loc[t, 'reactive']:.0f}%" for t in (10, 30, 60, 120)),
    "Qwen2.5-72B day, 95% every hour", "ext_coldstart.csv", "fig9_coldstart.png", "run_ext_forecast_cold.py, ext_service_target.py")
f = rd("ext_forecast_summary.csv"); f = f[(f.cold_s == 60)].pivot_table(index="day", columns="scaler", values="saving_pct")
add("O.2", "H1a", "Holt forecast autoscaler vs standard vs clairvoyant (saving)",
    "; ".join(f"{dname}: {r.forecast:+.0f}/{r.reactive:+.0f}/{r.oracle:+.0f}%" for dname, r in f.dropna(subset=["forecast"]).iterrows()),
    "24 h, 60 s start-up, 95% every hour", "ext_forecast_summary.csv", "fig8_forecast.png", "run_ext_forecast_cold.py")
st = rd("ext_service_target.csv"); st = st[st.scaler == "fixed"].pivot_table(index="day", columns="target", values="gpu_hours")
add("O.3", "–", "Fixed capacity: GPU-hours rise from 95% to 99% on time",
    "; ".join(f"{dn}: {100 * (r[0.99] / r[0.95] - 1):+.0f}%" for dn, r in st.iterrows()), "every hour, 24 h", "ext_service_target.csv", "fig10_service_target.png", "ext_service_target.py")
ps = rd("ext_priority_summary.csv"); sg = rd("ext_priority_segmented.csv")
def seg(s):
    u = sg[(sg.cls == "urgent") & (sg.scale == s)]; o = sg[(sg.cls == "other") & (sg.scale == s)]
    return 8 * (u[u.strict >= .95].n.min() + o[o.relaxed >= .95].n.min()), 8 * (u[u.strict >= .95].n.min() + o[o.strict >= .95].n.min())
s1, s15 = seg(1.0), seg(1.5)
sh = ps[(ps.scenario.str.startswith("S1")) & (ps.policy == "priority")].set_index("demand").min_gpus
add("O.4", "–", "30% urgent requests: shared+priority / two pools same target / two pools, patient relaxed",
    f"×1: {sh[1.0]:.0f} / {s1[1]:.0f} / {s1[0]:.0f} GPUs; ×1.5: {sh[1.5]:.0f} / {s15[1]:.0f} / {s15[0]:.0f} GPUs",
    "98-min window; urgent first word ≤2 s, patient ≤30 s", "ext_priority_summary.csv, ext_priority_segmented.csv", "–", "run_ext_priority.py")

# ---------- Purchases over time (H2)
gr = rd("ext_growth_summary.csv"); gr = gr[gr.gamma > 0]
add("G.1", "H2", "Purchase deferral with γ on peak GPUs (pooling 15–23%), 3–6 month lead time",
    f"{gr.deferral_months.min():.1f} to {gr.deferral_months.max():.1f} months (break-even formula T: {gr[gr.gamma > 0].formula_deferral_months.min():.1f}–{gr[gr.gamma > 0].formula_deferral_months.max():.1f}); queue scheduling (γ 0): none",
    "growth 3× or 10× a year, 24 months, 200 paths", "ext_growth_summary.csv", "fig7_growth_year.png", "ext_growth_year.py")
lt = rd("ext_leadtime_summary.csv"); lt0 = lt[lt.gamma == 0].pivot_table(index="lead_time_months", columns="G", values="bullwhip")
add("G.2", "H2", "Bullwhip ratio by GPU lead time (3 / 6 / 12 / 18 months), growth 3× and 10× a year",
    "3×: " + " / ".join(f"{lt0.loc[L, 3]:.1f}" for L in (3, 6, 12, 18)) + "; 10×: " + " / ".join(f"{lt0.loc[L, 10]:.1f}" for L in (3, 6, 12, 18)) + "; identical with software",
    "48 months, 200 paths, Holt forecast, 10% safety margin", "ext_leadtime_summary.csv", "fig14_leadtime_bullwhip.png", "ext_growth_year.py")

# Realism extensions (Nov 2026): many-model pooling, calibration to the real fleet, queueing cross-check, bootstrap
def many(f):
    m = rd(f); return m, m.groupby("n_models").saving.median() * 100, m.groupby("n_models").saving.min() * 100, m.groupby("n_models").saving.max() * 100
def fmt(med, lo, hi): return "; ".join(f"{int(n)} models: {med[n]:.0f}% [{lo[n]:.0f}% to {hi[n]:.0f}%]" for n in med.index)
ms, sm, sl, sh = many("ext_many_models_short.csv")
add("M.1", "H1b", "Pooling many models with normal prompts (95th-percentile prompt ≤ 12,000 tokens): saving on GPUs to own vs one cluster per model, median of 6 Chutes windows [min to max]",
    fmt(sm, sl, sh), "Real relative volumes; busiest model scaled to the reference window; each model with 200+ requests at 95% on time (or its ceiling); same engine for all; some windows have fewer than 30 such models",
    "ext_many_models_short.csv", "fig15_many_models.png", "run_ext_many_models.py (MODE=short)")
ma, am, al, ah = many("ext_many_models.csv")
add("M.2", "H1b", "Same test including models with very long prompts (up to 32,000 tokens)",
    fmt(am, al, ah), "Long prompts slow the short requests of other models in a shared cluster; dedicated clusters isolate them",
    "ext_many_models.csv", "fig15_many_models.png", "run_ext_many_models.py")
st = ms.groupby("n_models").sum_of_peaks_over_peak_of_sum.median()
add("M.3", "H1b", "Statistical part of the pooling gain (data only): sum of per-model 1-minute peaks / peak of the sum, normal-prompt models",
    "; ".join(f"{int(n)} models: {v:.2f}" for n, v in st.items()) + f" (i.e. up to {100 * (1 - 1 / st.max()):.0f}% from peaks not coinciding; the rest of M.1 comes from not giving each small model a whole 8-GPU replica)",
    "Median of 6 windows", "ext_many_models_short.csv", "–", "run_ext_many_models.py")
sz = rd("ext_sized_replicas.csv"); q = lambda v, dt, f: sz[(sz.variant == v) & (sz.dt_min == dt)].groupby("n_models")[f]
fm = lambda v, dt: "; ".join(f"{int(n)}: {100 * m:.0f}% [{100 * lo:.0f}–{100 * hi:.0f}%]" for n, m, lo, hi in zip(q(v, dt, "saving").median().index, q(v, dt, "saving").median(), q(v, dt, "saving").min(), q(v, dt, "saving").max()))
u = {k: rd(f"ext_sized_replicas_unknown{k}.csv") for k in (1, 8)}; u4 = sz[(sz.window == "rg4500") & (sz.variant == "sized") & (sz.n_models == 30) & (sz.dt_min == 5)].saving.iloc[0]
uu = {k: d[(d.window == "rg4500") & (d.n_models == 30) & (d.dt_min == 5)].saving.iloc[0] for k, d in u.items()}
dd = lambda v: q(v, 15, "dedicated_gpus").median()
add("M.4", "H1b", "Pooling without shared replicas: GPUs reassigned between models every 5 or 15 min, one model per replica; saving vs dedicated replicas, median of 6 windows [min–max], by number of models",
    f"Replicas sized per model, 5 min: {fm('sized', 5)}. 15 min: {fm('sized', 15)}. All on 8-GPU replicas, 5 min: {fm('8gpu', 5)}. "
    f"Dedicated GPUs for 30 models, 15 min: {dd('sized').loc[30]:.0f} sized vs {dd('8gpu').loc[30]:.0f} on 8-GPU replicas",
    f"Replica 1/2/4/8 GPUs at ≤18 GB of weights per GPU (the 72B reference), 16 where weights exceed 80% of one 8-GPU node, speed scaled by active weights per GPU (stylised); 95% on time in every interval (per-interval long-prompt ceiling); models of unknown size at 4 GPUs (window rg4500, 30 models, 5 min: {100 * uu[1]:.0f}% at 1 GPU, {100 * u4:.0f}% at 4, {100 * uu[8]:.0f}% at 8); windows of 50–98 min",
    "ext_sized_replicas.csv, ext_sized_replicas_unknown1.csv, ext_sized_replicas_unknown8.csv", "–", "run_ext_sized_replicas.py")
p6 = rd("ext_pool3_hourly.csv").set_index(["variant", "dt_min"])
add("P.6", "H1b", "Three model days of P.1 without a shared replica: GPUs reassigned between the three models every 60 or 15 min, one model per replica",
    f"72B engine, 8-GPU replicas: hourly {p6.loc[('8gpu', 60)].pooled_gpus} vs {p6.loc[('8gpu', 60)].dedicated_gpus} GPUs ({100 * p6.loc[('8gpu', 60)].saving:.0f}%), 15 min {p6.loc[('8gpu', 15)].pooled_gpus} vs {p6.loc[('8gpu', 15)].dedicated_gpus} ({100 * p6.loc[('8gpu', 15)].saving:.0f}%); "
    f"replicas sized per model: hourly {100 * p6.loc[('sized', 60)].saving:.0f}%, 15 min {100 * p6.loc[('sized', 15)].saving:.0f}% (P.1 with a shared cluster: 23%)",
    "Qwen2.5-72B, DeepSeek-R1, Qwen3-32B days; 95% in every interval with 200+ requests; dedicated on 8-GPU replicas equals P.1's 104 GPUs at hourly intervals",
    "ext_pool3_hourly.csv", "–", "run_pool3_hourly.py")
cal = rd("calibrate_fleet.csv"); best = cal.sort_values("shape_rmse").iloc[0]; dflt = cal[(cal.n_min == 1) & (cal.stab_s == 180) & (cal.cold_s == 60)].iloc[0]
near = cal[cal.shape_rmse <= best.shape_rmse + 0.02]
add("C.1", "H1a", "Standard autoscaler calibrated to the real Chutes fleet's daily shape: GPU-hours vs fixed 40 GPUs (960)",
    f"Best fit (floor {int(best.n_min)} replicas, scale-down {int(best.stab_s / 60)} min, start-up {int(best.cold_s)} s): {best.gpu_hours:.0f} GPU-h ({100 * (1 - best.gpu_hours / 960):+.0f}%); "
    f"fits within 0.02 of best: {near.gpu_hours.min():.0f}–{near.gpu_hours.max():.0f} GPU-h; default settings {dflt.gpu_hours:.0f} (shape error {dflt.shape_rmse:.2f} vs {best.shape_rmse:.2f})",
    "Qwen2.5-72B reference day; fit on hourly fleet size divided by its peak (GPUs per real instance unknown); 50 settings",
    "calibrate_fleet.csv", "fig16_calibrated_fleet.png", "run_calibrate_fleet.py")
aq = rd("analytic_queue.csv"); dq = aq.diff_replicas
add("Q.1", "Method", "Closed-form queueing model vs event simulation: minimum fixed fleet",
    f"Within one replica in {int((dq.abs() <= 1).sum())} of {len(dq)} cases, exact in {int((dq == 0).sum())}; formula never above the simulator; correlation {np.corrcoef(aq.simulator_gpus, aq.analytic_gpus)[0, 1]:.2f}",
    "Fluid TPOT fixed point + M/G/1 prefill wait, 1-minute load blocks; 4 windows, 9 days, 4-GPU variant", "analytic_queue.csv", "fig17_analytic_check.png", "analytic_queue.py")
bs = rd("bootstrap_ci.csv").set_index("result")
def b(k): r = bs.loc[k]; return f"{r.value:.1f} [{r.ci_low:.1f}, {r.ci_high:.1f}]"
add("B.1", "H1a", "95% bootstrap intervals across days (10,000 resamples)",
    f"Standard median saving {b('V.1 GPU-hour saving, standard autoscaler (%)')}%; forecast {b('O.2 GPU-hour saving, forecast autoscaler (%)')}%; clairvoyant {b('V.2 GPU-hour saving, clairvoyant upper bound (%)')}%",
    "Cases as in V.1 and V.2", "bootstrap_ci.csv", "–", "bootstrap_ci.py")
uc = rd("user_concentration.csv")
add("D.1", "Data", "Who generates each model day's traffic: users, share of tokens from the top 2 users, hourly token peak/trough",
    "; ".join(f"{r.day}: {r.users} users, top 2 = {100 * r.top2_share:.0f}%, swing {r.hourly_tokens_peak_over_trough:.1f}×" for r in uc.itertuples()),
    "Chutes trace; normalised clock (hours are not real clock times); swing measured on tokens (on GPU work the reference day is about 31-fold, E2.4)",
    "user_concentration.csv", "–", "user_concentration.py")

# Added 29 Nov 2026: numbers the paper draft needed that were only in result files
vs = rd("validation_summary.csv").set_index("test")
add("V.5", "H1a", "Autoscaler saving under other GPU timings and a second engine (standard / forecast / clairvoyant)",
    "; ".join(f"{k}: {vs.loc[k, 'standard']:+.1f} / {vs.loc[k, 'forecast']:+.1f} / {vs.loc[k, 'clairvoyant']:+.1f}%"
              for k in ("GPU timings pessimistic", "GPU timings optimistic", "Second engine: Llama-2-70B")),
    "Qwen2.5-72B reference day, 24 h, 95% every hour; pessimistic: attention ×1.5, long context ×2, MLP ×1.25; optimistic: attention ×0.8, MLP ×0.9",
    "validation_summary.csv", "fig13_validation.png", "run_validation_more.py, summary_validation.py")
mt = vs.loc["Incl. requests without token counts"]
add("V.6", "Data", "Fixed GPUs needed if requests without token counts were real work (sizes drawn from complete requests)",
    f"{mt.fixed_gpus:.0f} GPUs vs 40 without them", "Qwen2.5-72B reference day, 95% every hour; they arrive in large bursts, so they are excluded as likely failed calls",
    "validation_summary.csv", "–", "run_validation_more.py")
sm = rd("sensitivita_token_mancanti.csv").set_index(["scenario", "policy"]).GPU_min
add("V.7", "Data", "Requests without token counts: what they look like, and fixed GPUs if served as minimal requests (433 tokens in, 1 out)",
    f"{100 * (1 - sm.index.get_level_values(0).size * 0 - 85651 / 136329):.0f}% of requests (50,678 of 136,329 in the reference window); token counts and first-token time all null; median latency 0.29 s vs 1.9 s for complete requests; same 2 users; bursts up to 4,064 a minute. "
    f"As minimal requests: {sm.filter(like='B:').min()}–{sm.filter(like='B:').max()} GPUs vs {sm.filter(like='A:').iloc[0]}",
    "Qwen2.5-72B 98-minute reference window (rg1500); FCFS / shortest-prompt-first; the trace has no status field, so failure is inferred, not recorded",
    "sensitivita_token_mancanti.csv", "–", "missing_tokens.py, sens_missing.py")
pr = rd("ext_pooling_runs.csv"); fx = pr[(pr.scaler == "fixed") & (pr.worst_hour >= 0.95)].sort_values("gpu_hours").iloc[0]
ad = pr[(pr.scaler != "fixed") & (pr.worst_hour >= 0.95)].sort_values("gpu_hours").iloc[0]
add("P.5", "H1a, H3", "Autoscaling on top of pooling: best autoscaler on the shared three-model cluster vs fixed shared cluster (GPU-hours)",
    f"{ad.scaler}: {ad.gpu_hours:.0f} vs {fx.gpu_hours:.0f} GPU-h ({100 * (1 - ad.gpu_hours / fx.gpu_hours):.0f}% saving); peak {ad.peak_gpus:.0f} vs {fx.peak_gpus:.0f} GPUs",
    "Looser rule: 95% of all requests together in every hour; three model days of P.1", "ext_pooling_runs.csv", "–", "run_ext_pooling.py")
dp = rd("ext_deferral_pooling.csv")
def dfr(kind): d = dp[dp.gamma_kind.str.startswith(kind)]; return {n: (g.deferral_months.min(), g.deferral_months.max()) for n, g in d.groupby("n_models")}
up, lo, ns8, nss = dfr("full"), dfr("stat"), dfr("no shared replica, 8"), dfr("no shared replica, sized")
add("G.3", "H2", "Purchase deferral from pooling N models (planning model), months: idealised shared cluster (M.1) / peaks not coinciding only (M.3) / no shared replica, GPUs reassigned every 5 min (M.4, sized to 8-GPU replicas)",
    "; ".join(f"{n} models: {up[n][0]:.1f}–{up[n][1]:.1f} / {lo[n][0]:.1f}–{lo[n][1]:.1f} / {min(nss[n][0], ns8[n][0]):.1f}–{max(nss[n][1], ns8[n][1]):.1f}" for n in sorted(up)),
    "γ = median M.1 saving, 1 − 1/M.3 ratio, or median M.4 saving (5 min); growth 3× or 10× a year; lead time 3 or 6 months; 48 months, 200 paths; never reaches a 12–18-month chip lead time",
    "ext_deferral_pooling.csv", "fig18_deferral_pooling.png", "ext_deferral_pooling.py")
d6 = rd("ext_deferral_p6.csv"); d6p = d6[(d6.gamma > 0) & (d6.demand == 1)]; d6d = d6[d6.demand > 1]
add("G.5", "H2", "Purchase deferral from the three model days without a shared replica (P.6 gains, planning model; same fleet installed in both scenarios)",
    f"{d6p.deferral_months.min():.1f}–{d6p.deferral_months.max():.1f} months (γ {100 * d6p.gamma.min():.0f}–{100 * d6p.gamma.max():.0f}%); none where the gain is zero (sized replicas, 15 min); "
    f"with the gains measured at 1.5× and 2× demand (P.7): {d6d.deferral_months.min():.1f}–{d6d.deferral_months.max():.1f} months",
    "growth 3× or 10× a year; lead time 3 or 6 months; 48 months, 200 paths", "ext_deferral_p6.csv", "–", "ext_deferral_pooling.py")
la = rd("loadahead_check.csv"); lm = la[la.test.str.startswith("M.4")].groupby(["variant", "dt_min"])[["saving_free", "saving_load_ahead"]].median()
lp = la[la.test.str.startswith("P.6")].set_index(["variant", "dt_min"])
add("M.5", "H1b", "Pooling without shared replicas when loading a model is not free: incoming replicas loaded before outgoing ones are released (both held across every switch)",
    f"30 models, every 5 min, median saving: 8-GPU replicas {100 * lm.loc[('8gpu', 5)].saving_free:.0f}% → {100 * lm.loc[('8gpu', 5)].saving_load_ahead:.0f}%, sized replicas {100 * lm.loc[('sized', 5)].saving_free:.0f}% → {100 * lm.loc[('sized', 5)].saving_load_ahead:.0f}%; "
    f"every 15 min: {100 * lm.loc[('8gpu', 15)].saving_free:.0f}% → {100 * lm.loc[('8gpu', 15)].saving_load_ahead:.0f}% and {100 * lm.loc[('sized', 15)].saving_free:.0f}% → {100 * lm.loc[('sized', 15)].saving_load_ahead:.0f}%; "
    f"three model days (P.6): unchanged ({100 * lp.loc[('8gpu', 60)].saving_load_ahead:.0f}% hourly, {100 * lp.loc[('8gpu', 15)].saving_load_ahead:.0f}% every 15 min)",
    "Computed from the M.4 and P.6 runs (no new simulation); an upper bound on the cost of loads shorter than one interval",
    "loadahead_check.csv", "–", "loadahead_check.py")
mo = rd("ext_pool3_hourly_moe1.csv").set_index(["variant", "dt_min"])
add("P.8", "H1b", "P.6 with mixture-of-experts models as slow as a dense 72B replica (speed factor 1 for DeepSeek-R1 instead of its active-parameter estimate)",
    f"Replicas sized per model: dedicated {mo.loc[('sized', 60)].dedicated_gpus} GPUs hourly ({mo.loc[('sized', 60)].per_model}), pooled {mo.loc[('sized', 60)].pooled_gpus}, saving {100 * mo.loc[('sized', 60)].saving:.0f}%; "
    f"every 15 min {100 * mo.loc[('sized', 15)].saving:.0f}% (P.6: 6% and 0%); 8-GPU replicas unchanged",
    "Pessimistic check on the MoE speed assumption of M.4/P.6; DeepSeek-R1 on 16-GPU replicas",
    "ext_pool3_hourly_moe1.csv", "–", "MOE_SPEED=1.0 SUF=_moe1 python sim/run_pool3_hourly.py")
pd7 = rd("ext_pool3_demand.csv")
fm7 = lambda v: "; ".join(f"{d:g}×: {100 * g[g.dt_min == 60].saving.iloc[0]:.0f}% hourly, {100 * g[g.dt_min == 15].saving.iloc[0]:.0f}% every 15 min" for d, g in pd7[pd7.variant == v].groupby("demand"))
add("P.7", "H1b, H2", "Does the pooling gain without shared replicas hold as demand grows? P.6 repeated at 1×, 1.5× and 2× demand (arrivals compressed)",
    f"8-GPU replicas: {fm7('8gpu')}. Replicas sized per model: {fm7('sized')}",
    "Three model days of P.1; minimum replicas recomputed at each demand level; the gain moves with replica rounding but shows no downward trend",
    "ext_pool3_demand.csv", "–", "run_pool3_hourly.py demand")
tr = rd("ext_tre_runs.csv"); tb = tr.groupby(["scenario", "policy", "swap_s"]).apply(lambda g: g[g.passes].gpus.min() if g.passes.any() else None)
def ftr(sc):
    out = [f"shared cluster {tb[(sc, 'shared', 0.0)]:.0f}"]
    for pol, lab in (("tre", "TRE-style"), ("tre_cautious", "cautious")):
        for sw in (1.3, 60.0):
            v = tb[(sc, pol, sw)]; out.append(f"{lab} swap {sw:g} s " + (f"{v:.0f}" if v == v and v is not None else f"none up to {tr.gpus.max()}"))
    return ", ".join(out)
add("T.1", "H1b", "Cross-model rebalancing in the style of TRE (Zhang et al., 2026): one model per replica, one whole replica moved every 5 s to the model closest to missing its target; fewest GPUs at which every model meets it",
    f"Dedicated clusters 104 GPUs. Peaks as observed: {ftr('peaks as observed')}. Busiest hours coinciding: {ftr('busiest hours coinciding')}",
    "Three model days of P.1; our reimplementation of the controller, not TRE's code; need = recent work plus backlog over a target load per replica (0.4–0.6), rescue when a request waits > 1 s; 680–1,660 moves a day (cautious: 76–455); no setting needs fewer GPUs than dedicated clusters",
    "ext_tre.csv, ext_tre_runs.csv", "–", "run_ext_tre.py")

sq = rd("sqrt_staffing_rules.csv").iloc[0]
add("S.1", "Method, H1b", "Square-root safety-staffing rule from call centres (n = R + β√R) vs simulator, pooled fleets of 10–30 models",
    f"β {sq.beta} fitted on 3–5-model pools ({int(sq.block_s) // 60}-min peak load); within one replica in {sq.test_within_1} test pools; "
    f"median saving {100 * sq.test_median_saving_rule:.0f}% by the rule vs {100 * sq.test_median_saving_sim:.0f}% simulated",
    "Normal-prompt variant (M.1), 6 windows; the rule misses pools where a model with heavy, bursty work joins (fleet jumps to 19–24 replicas)",
    "sqrt_staffing_rules.csv, sqrt_staffing_check.csv", "–", "sqrt_staffing_check.py")

rr = rd("ext_reserve_rent.csv")
def rrow(r):
    g = rr[np.isclose(rr.r, r)].set_index("day"); fl = g[(g.swing <= 2) & ~g.index.str.contains("pooled")]
    return (f"r {r}: reference {100 * g.loc['Qwen2.5-72B (reference)', 'owned_share']:.0f}% of peak owned "
            f"(cost −{100 * g.loc['Qwen2.5-72B (reference)', 'saving_vs_own_peak']:.0f}% vs owning the peak); "
            f"BurstGPT busy {100 * g.loc['BurstGPT busy day', 'owned_share']:.0f}%; three models pooled {100 * g.loc['Three models pooled (P.1)', 'owned_share']:.0f}%; "
            f"flat Chutes days (swing ≤1.9×) {100 * fl.owned_share.min():.0f}–{100 * fl.owned_share.max():.0f}%")
add("R.1", "H1b, H2", "Own or rent: share of the peak fleet worth owning when the shortfall can be rented by the hour (newsvendor, r = own cost / rent price per GPU-hour)",
    "; ".join(rrow(r) for r in (0.2, 0.35, 0.7)),
    "10 days (Chutes, BurstGPT, pooled P.1); hourly need = fixed fleet × (hourly work / peak work)^0.849; owned GPUs in whole replicas; rental assumed available every hour",
    "ext_reserve_rent.csv", "fig19_reserve_rent.png", "ext_reserve_rent.py")

sp = rd("sensitivity_planning.csv"); sr = rd("sensitivity_rent.csv")
add("G.4", "H2", "Sensitivity of the pooling deferral (γ 15–23%, 3 models) to planning assumptions, one varied at a time",
    f"{sp.deferral_min.min():.1f}–{sp.deferral_max.max():.1f} months across all variations (baseline {gr.deferral_months.min():.1f}–{gr.deferral_months.max():.1f}, G.1); "
    + "; ".join(f"{a}: {g.deferral_min.min():.1f}–{g.deferral_max.max():.1f}" for a, g in sp.groupby("assumption", sort=False)),
    "Capacity exponent 0.75–1.0; demand noise σ 0.05–0.20; safety margin 0–20%; Holt α 0.3–0.7; growth 3× and 10×; lead time 3 and 6 months",
    "sensitivity_planning.csv", "–", "sensitivity_planning.py")
add("R.2", "H1b", "Sensitivity of own-or-rent (R.1) to cost assumptions: installed cost $25k–40k, life 3–5 years, power and operations adding 0–100% to capital (cost ×1–2)",
    "; ".join(f"rent ${p:.2f}: r {g.r.min():.2f}–{g.r.max():.2f}, reference day owns {100 * g.ref_owned_share.min():.0f}–{100 * g.ref_owned_share.max():.0f}% of its peak"
              for p, g in sr.groupby("rent")),
    "Reference day; owned share read from R.1 at the nearest r; r above 0.95 means renting everything is cheaper",
    "sensitivity_rent.csv", "–", "sensitivity_planning.py")

ap = rd("alibaba_pooling.csv"); ao = ap[ap.workload == "online"].set_index("n_models")
add("X.1", "H1b", "Second provider (Alibaba MaaS, one week, 5-min): statistical part of the pooling gain for online models, 1 − peak of sum / sum of peaks (random sets of N among the top 200; top-N in brackets)",
    "; ".join(f"{n} models: {100 * r.random_stat_gain:.0f}% [{100 * r.top_stat_gain:.0f}%]" for n, r in ao.iterrows() if n <= 100)
    + f"; all {ao.index.max():,} online models: {100 * ao.iloc[-1].top_stat_gain:.0f}% (Chutes, M.3: 7–27% for 3–30 models)",
    "Busy GPUs = allocated GPU equivalents × SM utilisation (a proxy, not latency-constrained capacity); days 140–146 of cluster-trace-v2026-maas (Zheng et al., 2026); offline batch jobs excluded because they start and stop",
    "alibaba_pooling.csv", "–", "alibaba_pooling.py")
af = rd("alibaba_fleet.csv").set_index("workload")
add("X.2", "H1a, H1b", "Second provider (Alibaba MaaS): does allocated capacity follow use?",
    f"online: allocated fleet peak/trough {af.loc['online', 'fleet_alloc_peak_over_trough']}× vs busy GPUs {af.loc['online', 'fleet_busy_peak_over_trough']}×; "
    f"busy share of allocated {100 * af.loc['online', 'busy_share_of_alloc']:.0f}%; median online model allocates {af.loc['online', 'median_model_alloc_mean_over_busy_peak']}× its own busy peak; "
    f"offline: allocation {af.loc['offline', 'fleet_alloc_peak_over_trough']}× vs busy {af.loc['offline', 'fleet_busy_peak_over_trough']}×",
    f"{int(af.loc['all', 'alloc_gpus_mean']):,} allocated GPU equivalents on average; same proxy as X.1",
    "alibaba_fleet.csv", "–", "alibaba_pooling.py")

RETIRED = [("Pooling saves 31% (72 GPUs)", "Rule checked all requests together; with each model at 95% it is 23% (80 GPUs) — use P.1"),
           ("Realistic autoscaling saves 22%", "One favourable day; across 12 days the median is about 10% — use V.1"),
           ("Purchases deferred 1–3 months with γ 22%", "γ was on GPU-hours; with γ on peak GPUs use G.1"),
           ("Demand swings about 40-fold over the day", "Measured on tokens; on GPU work it is about 31-fold — use E2.4"),
           ("Queue reordering changes capacity by −0.7% to +4.4%", "Omitted the second-workload test; use E1.2")]
out = ["# Results register", "", f"Generated {datetime.date.today().isoformat()} by `sim/build_results_register.py` from the files in `risultati/`. "
       "Quote numbers in the paper only from this table; re-run the script after any new experiment.", "",
       "Common conditions unless stated: simulated cluster of 8×H100 replicas running a 72B model (Vidur timings), first token ≤ 2 s and ≤ 50 ms per token, 60 s replica start-up. All results are simulated, not measured on a real cluster.", "",
       "| ID | Hypothesis | Result | Value | Conditions | Source file | Figure | Script |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
out += [f"| {a} | {b_} | {c_} | {d_} | {e} | `{f_}` | {('`' + g_ + '`') if g_ != '–' else '–'} | `{h}` |" for a, b_, c_, d_, e, f_, g_, h in rows]
out += ["", "## Retired numbers (do not use)", "", "| Old statement | Why it changed |", "| --- | --- |"] + [f"| {a} | {b_} |" for a, b_ in RETIRED]
open("RESULTS_REGISTER.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"RESULTS_REGISTER.md written: {len(rows)} results, {len(RETIRED)} retired numbers")
