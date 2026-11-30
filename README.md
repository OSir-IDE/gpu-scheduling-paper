# Can LLM inference optimization defer AI-chip purchases? — Group 7

Trace-driven simulation and planning models behind the Group 7 paper for *International Operations and Global
Supply Chain*. The research question (as approved): *To what extent can software-based improvements in LLM inference
increase effective data-center capacity and delay GPU investment, and when might demand growth offset those savings?*

**Quote numbers only from [`RESULTS_REGISTER.md`](RESULTS_REGISTER.md)**, which is generated from the result files.

## What is in this folder

| Folder / file | Contents |
| --- | --- |
| `sim/` | All code: simulator, experiments, validation, figures (scripts listed below) |
| `prof/` | Vidur H100 timing profiles for Qwen-72B (attention, MLP, all-reduce) |
| `prof_llama2_70b/` | Vidur H100 timing profiles for Llama-2-70B (second engine, validation) |
| `sim/trace_*.csv`, `sim/val/*.npy` | Request traces extracted from the data sets (arrival time, input and output tokens) |
| `dl/` | Downloaded raw data: Chutes row groups, BurstGPT, Azure 2023 (about 1.3 GB; not needed to re-run experiments) |
| `risultati/` | All result tables (`.csv`) and figures (`fig*.png`) |
| `visuals/` | The animated replay page and its data (`build_replay.py` assembles it) |
| `deck/` | Source files of the slide deck |
| `RESULTS_REGISTER.md` | Every citable number with its conditions, file, figure and script |
| `analysis/`, `kit/`, `out_*/`, `*.zip`, `risultati/*.md` | Material from the first feasibility study and simulation (18 Nov 2026), partly in Italian |

**This public repository holds the code, the GPU timing profiles and every result table and figure.** It does not
redistribute the data sets (each has its own licence) or the paper text: `dl/`, `sim/trace_*.csv` and `sim/val/` are
rebuilt by the fetch and extract scripts below, and the folders of the early feasibility study, the slides and the
replay page are not included.

## Set-up

```
pip install -r requirements.txt
```

Run every command **from this folder** (scripts use paths relative to it). Tested on Windows 11, 20 cores, 32 GB RAM.
Scripts use all cores but two; set `POOL` to use fewer (needed for the Gemma-3-12B day, see below).

## Data sources

| Data | Source | How it is obtained | Used for |
| --- | --- | --- | --- |
| Harvard/Chutes LLM inference trace (2026) | public S3 bucket `harvardsys-datasets` | `sim/fetch_rg.py`, `sim/fetch_model_rgs.py` read single row groups (HTTP range requests) | All main experiments |
| Vidur H100 profiles | [github.com/microsoft/vidur](https://github.com/microsoft/vidur) | downloaded CSVs in `prof/`, `prof_llama2_70b/` | GPU timing model |
| BurstGPT (Azure OpenAI GPT traffic) | [github.com/HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT), release v2.0, `BurstGPT_without_fails_1.csv` | `dl/ext/burstgpt/` | Validation, real-clock pooling |
| Azure LLM inference trace 2023 | [github.com/Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) | `dl/ext/azure2023/` | Validation (queue order, pooling) |

Check each data set's licence before redistributing it.

## Reproducing the results

Approximate run times are on the machine above. Each script's docstring explains its method and assumptions.

| Result (register IDs) | Command | Time | Main outputs |
| --- | --- | --- | --- |
| Queue order, minimum GPUs (E1.1) | `python sim/run_experiments.py` | ~5 min | `sim_N_min.csv`, `fig1`, `fig2` |
| Capacity at equal GPUs (E1.2) | `python sim/capacity.py`; `python sim/robustness.py`; `python sim/second_workload.py` | ~15 min | `capacita_parita_GPU.csv`, `robustezza_finestre.csv`, `secondo_workload.csv` |
| Autoscaling, 98-min windows (E2.1) | `python sim/run_autoscale.py`, then `python sim/export_visuals.py` | ~5 min | `autoscale_best.csv`, `fig3`, `fig4` |
| Autoscaling, 24 h (E2.2–E2.3) | `python sim/run_autoscale_24h.py` | ~6 min | `autoscale24_best.csv`, `animation_data_24h.json`; Figure 5: `python sim/redraw_fig5.py` |
| Other model days (E2.4) | `python sim/build_model_traces.py`; `& .\sim\run_other_models.ps1`; `python sim/summary_models.py` | ~85 min (Gemma ~75, runs with `POOL=6`) | `autoscale24_best_*.csv`, `fig6` |
| Forecast and start-up time (O.1, O.2) | `python sim/run_ext_forecast_cold.py` | ~8 min | `ext_forecast_cold_runs.csv` |
| Service level, summaries (O.1–O.3) | `python sim/ext_service_target.py` | <1 min | `fig8`, `fig9`, `fig10` |
| Urgent vs. patient demand (O.4) | `python sim/run_ext_priority.py`; `python sim/run_ext_priority.py segmented` | ~3 min | `ext_priority_*.csv` |
| Pooling (P.1, P.2) | `python sim/run_ext_pooling.py`; `python sim/run_ext_pooling_overlap.py`; `python sim/val_pooling_per_model.py` | ~90 min | `ext_pooling_*.csv`, `val_pooling_per_model.csv`, `fig11` |
| Chaining (P.4) | `python sim/run_ext_chaining.py` | ~10 min | `ext_chaining_*.csv` |
| Purchases over time, lead times (G.1, G.2) | `python sim/ext_growth_year.py` | ~2 min | `ext_growth_summary.csv`, `ext_leadtime_summary.csv`, `fig7`, `fig14` |
| Validation (V.1–V.4, E1.3, P.3) | `python sim/prepare_validation.py`; `python sim/prepare_validation_ds.py`; `python sim/run_validation.py`; `python sim/run_validation_ds.py`; `python sim/run_validation_more.py`; `python sim/summary_validation.py` | ~60 min | `validation_*.csv`, `fig13` |
| Real fleet comparison (V.3) | `python sim/val_observed_instances.py` | <1 min | `val_observed_instances.csv`, `fig12` |
| Who generates the traffic (D.1) | `python sim/user_concentration.py` | ~1 min | `user_concentration.csv` |
| Three model days without shared replicas, and at 1.5× / 2× demand (P.6, P.7) | `python sim/run_pool3_hourly.py`; `python sim/run_pool3_hourly.py demand` | ~20 min each | `ext_pool3_hourly.csv`, `ext_pool3_demand.csv` |
| Loading not free, and slow MoE models (M.5, P.8) | `python sim/loadahead_check.py` (after M.4 and P.6); `MOE_SPEED=1.0 SUF=_moe1 python sim/run_pool3_hourly.py` | <1 min; ~25 min | `loadahead_check.csv`, `ext_pool3_hourly_moe1.csv` |
| Pooling with replicas sized per model, GPUs reassigned every 15 or 5 min (M.4) | `python sim/run_ext_sized_replicas.py` (after the data of M.1; `UNKNOWN_GPUS=1` or `8` with `WINDOWS=rg3000,rg4500 VARIANTS=sized` for the size check) | ~2 h | `ext_sized_replicas*.csv` |
| Pooling many models (M.1–M.3) | `python sim/run_ext_many_models.py`; `MODE=short python sim/run_ext_many_models.py` (uses `dl/rg*_full.parquet`) | ~25 min each | `ext_many_models*.csv` |
| Calibration to the real fleet (C.1) | `python sim/run_calibrate_fleet.py` (after `val_observed_instances.py`) | ~10 min | `calibrate_fleet.csv` |
| Queueing cross-check (Q.1) | `python sim/analytic_queue.py` | ~3 min | `analytic_queue.csv` |
| Deferral from pooling N models (G.3) | `python sim/ext_deferral_pooling.py` (after `run_ext_many_models.py`) | ~2 min | `ext_deferral_pooling.csv`, `fig18` |
| Square-root staffing check (S.1) | `python sim/sqrt_staffing_check.py` (after `MODE=short` many-model run) | ~3 min | `sqrt_staffing_check.csv`, `sqrt_staffing_rules.csv` |
| Own or rent (R.1) | `python sim/ext_reserve_rent.py` | ~1 min | `ext_reserve_rent.csv`, `fig19` |
| Sensitivity of purchase results (G.4, R.2) | `python sim/sensitivity_planning.py` (after `ext_reserve_rent.py`) | ~2 min | `sensitivity_planning.csv`, `sensitivity_rent.csv` |
| Second provider: Alibaba MaaS (X.1, X.2) | `python sim/alibaba_pooling.py` (uses the 28 MB summary `dl/alibaba_summary/model_5min.parquet`; rebuilding it needs the 15 GB trace from github.com/alibaba/clusterdata, cluster-trace-v2026-maas) | ~1 min | `alibaba_pooling.csv`, `alibaba_fleet.csv` |
| Bootstrap intervals (B.1) | `python sim/bootstrap_ci.py` (after the above) | seconds | `bootstrap_ci.csv` |
| Figures 15–17 | `python sim/plot_new_ext.py` | seconds | `fig15`, `fig16`, `fig17` |
| **Results register** | `python sim/build_results_register.py` | seconds | `RESULTS_REGISTER.md` |
| Compact paper PDF | export the doc tab "Paper (15 pages)" as Markdown to `paper/paper_15p.md`; `python paper/build_paper.py 12`; print `paper/paper_15p.html` with Edge (`msedge --headless --print-to-pdf`) | seconds | `paper/Group7_paper_compact.pdf` |
| Replay page | `python visuals/build_replay.py` | seconds | `visuals/gpu_cluster_replay.html`, `replay_data.json` |

`python sim/test_simulator.py` runs the unit tests of the simulator core; `python sim/test_planning.py` checks the planning model (a scenario against itself gives 0, a one-month shift gives 1, and without noise it reproduces the break-even formula for lead times 0, 1 and 3).

## Main limitations (see the paper's Limitations section)

- A simulator, not a real cluster: GPU timings are measured (Vidur), the cluster behaviour is our model.
- Other models' days are a demand-shape test on the same simulated 72B engine; one day per model.
- The Chutes trace clock is normalised, so hours are not real clock times.
- Autoscaling lowers GPU-hours, not the peak GPUs a buyer must own; only pooling lowers peak capacity.
- The purchase and lead-time results come from a monthly planning model fed by the simulation, not from observed procurement.
- Lead times and rental prices quoted in the paper come from analyst and market sources.
