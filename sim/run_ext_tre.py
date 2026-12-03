"""T.1: does a TRE-style cross-model rebalancer need fewer GPUs than dedicated clusters at the same latency target?

TRE (Zhang et al., arXiv:2609.29160, Sept 2026) shares a fixed GPU budget among co-hosted models: every few
seconds it moves one whole replica from the model with the most slack to the one closest to missing its latency
target (one move per tick, a floor of one replica per model); a moved replica stops taking new requests,
finishes the ones it holds, swaps model (sleep/wake, about 1.3 s in their measurements) and serves the receiver.
The paper reports lower tail latency at a fixed budget, not fewer GPUs. Here we ask the buyer's question:
the fewest GPUs at which every model meets its own target.

Setting (as P.1/P.6): three model days (Qwen2.5-72B, DeepSeek-R1, Qwen3-32B), same 72B engine, 8-GPU replicas;
target 95% on time (TTFT <= 2 s, TPOT <= 50 ms) for EACH model in every hour with 200+ requests.
Scenarios: peaks as observed, and the busiest hours made to coincide (shifts of P.1's worst case).
Policies, each at its fewest replicas meeting the target:
  dedicated  : one fixed cluster per model (P.1: 104 GPUs),
  shared     : one fixed cluster serving every model on every replica (idealised, P.1),
  tre        : one model per replica, rebalanced every 5 s (tre_cautious: a donor must keep 2 spare replicas). A model's need is its recent GPU work plus its
               backlog, divided by a target load per replica (knob, tuned); the model with the largest deficit
               receives one replica from the model with the largest surplus. Swap time 1.3 s (TRE) or 60 s
               (our cold start).
Run from the project folder: python sim/run_ext_tre.py -> risultati/ext_tre.csv"""
import os, sys, math, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "sim")
from perf_model import PerfModel
from autoscale import simulate_autoscale, work_coeffs
from simulator import Replica, Req, TOKEN_BUDGET, MAX_SEQS

FILES = ["trace_qwen25_72b_24h.csv", "trace_deepseek_r1_24h.csv", "trace_qwen3_32b_24h.csv"]
NAMES = ["Qwen2.5-72B", "DeepSeek-R1", "Qwen3-32B"]
SHIFTS = {"peaks as observed": (0, 0, 0), "busiest hours coinciding": (0, -13 * 3600, -9 * 3600)}
TICK, WINDOW, MIN_REQ, TARGET = 5.0, 30.0, 200, 0.95
DEDICATED = (5, 4, 4)          # replicas of the dedicated clusters, P.1 (104 GPUs)
BACKLOG_S, RESCUE_WAIT = 10.0, 1.0   # backlog cleared over 10 s; a request waiting > 1 s triggers rescue
_PM = None


def pm():
    global _PM
    if _PM is None: _PM = PerfModel("prof", 8)
    return _PM


def build(shifts):
    P = []
    for k, (f, s) in enumerate(zip(FILES, shifts)):
        tr = pd.read_csv(os.path.join("sim", f)); tr = tr[~tr.imputed]
        T = tr[["arrival_s", "input_tokens", "output_tokens"]].values.astype(float); T[:, 0] = (T[:, 0] + s) % 86400
        P.append(np.c_[T, np.full(len(T), k)])
    C = np.vstack(P); return C[np.argsort(C[:, 0], kind="stable")]


def worst_hours(arr, ok, lab):
    """Worst hourly on-time share of each model (hours with 200+ requests of that model)."""
    hr = (arr // 3600).astype(int); out = []
    for k in range(len(NAMES)):
        m = lab == k; n = np.bincount(hr[m], minlength=24); g = np.bincount(hr[m], weights=ok[m], minlength=24)
        out.append(float((g / np.maximum(n, 1))[n >= MIN_REQ].min()))
    return out


class Slot:
    def __init__(s, rep, model):
        s.rep, s.model, s.state, s.ready, s.to = rep, model, "active", 0.0, None


def simulate_tre(C, n, knob, swap, margin=1):
    """n replicas, each serving one model; returns per-model worst hour and the number of moves."""
    a, b = work_coeffs(pm()); work = a * C[:, 1] + b * C[:, 2]
    arr, lab = C[:, 0], C[:, 3].astype(int); K = len(NAMES)
    cumk = [np.r_[0.0, np.cumsum(np.where(lab == k, work, 0.0))] for k in range(K)]
    taken, finished = set(), []

    def new_rep(t):
        r = Replica(pm(), "fcfs", TOKEN_BUDGET, MAX_SEQS); r._taken = taken; r.clock = t; return r

    # start from the split of the dedicated clusters (P.1: 5, 4, 4 replicas), scaled to the budget
    hw = np.array(DEDICATED, dtype=float)
    alloc = np.maximum(1, np.floor(n * hw / hw.sum())).astype(int)
    while alloc.sum() < n: alloc[np.argmax(n * hw / hw.sum() - alloc)] += 1
    while alloc.sum() > n: alloc[np.argmax(alloc)] -= 1
    slots = [Slot(new_rep(0.0), k) for k in range(K) for _ in range(alloc[k])]
    moves = 0

    def advance_all(t):
        for s in slots:
            if s.state == "loading" and s.ready <= t:
                s.state, s.model = "active", s.to; s.rep.clock = max(s.rep.clock, s.ready)
            if s.state in ("active", "draining"): s.rep.advance(t, finished)
            if s.state == "draining" and not s.rep.running and s.rep.nwait == 0:
                s.state, s.ready = "loading", max(t, s.rep.clock) + swap

    def control(t):
        nonlocal moves
        i0, i1 = np.searchsorted(arr, [t - WINDOW, t])
        need, have = np.zeros(K), np.zeros(K)
        for s in slots: have[s.to if s.state in ("draining", "loading") else s.model] += 1
        for k in range(K):
            rate = (cumk[k][i1] - cumk[k][i0]) / WINDOW
            backlog = sum(sum(work[r.i] for r in s.rep.fifo if r.i not in taken) for s in slots if s.model == k and s.state == "active")
            need[k] = math.ceil((rate + backlog / BACKLOG_S) / knob)
            oldest = min((r.arr for s in slots if s.model == k and s.state == "active" for r in s.rep.fifo if r.i not in taken), default=t)
            if t - oldest > RESCUE_WAIT: need[k] = max(need[k], have[k] + 1)    # rescue: a request is close to missing TTFT
        deficit = need - have
        rec = int(np.argmax(deficit))
        if deficit[rec] <= 0: return
        donors = [k for k in range(K) if k != rec and have[k] - need[k] >= margin and
                  sum(1 for s in slots if s.model == k and s.state == "active") > 1]
        if not donors: return
        don = max(donors, key=lambda k: have[k] - need[k])
        cand = [s for s in slots if s.model == don and s.state == "active"]
        s = min(cand, key=lambda x: x.rep.load_at(t))
        s.state, s.to = "draining", rec; moves += 1

    next_tick = TICK
    for i in range(len(arr)):
        t = arr[i]
        while next_tick <= t:
            advance_all(next_tick); control(next_tick); next_tick += TICK
        advance_all(t)
        act = [s for s in slots if s.model == lab[i] and s.state == "active"]
        if not act: act = [s for s in slots if s.model == lab[i] and s.state == "draining"]   # floor guard
        min(act, key=lambda x: x.rep.load_at(t)).rep.enqueue(Req(i, t, int(C[i, 1]), int(C[i, 2])))
    for s in slots: s.rep.advance(1e12, finished)
    res = np.array([(r.arr, r.first - r.arr, (r.done - r.first) / max(1, r.pout - 1), r.pout, r.i) for r in finished])
    res = res[np.argsort(res[:, 4])]
    ok = (res[:, 1] <= 2.0) & ((res[:, 2] <= 0.05) | (res[:, 3] <= 1))
    return worst_hours(res[:, 0], ok, lab[res[:, 4].astype(int)]), moves


def job(j):
    scen, policy, n, knob, swap = j; C = build(SHIFTS[scen]); t0 = time.time()
    if policy == "shared":
        res, _ = simulate_autoscale(C[:, :3], pm(), "fixed", None, n0=n, n_max=64)
        ok = (res[:, 1] <= 2.0) & ((res[:, 3] <= 0.05) | (res[:, 4] <= 1))
        wh, moves = worst_hours(res[:, 0], ok, C[res[:, 6].astype(int), 3].astype(int)), 0
    else:
        wh, moves = simulate_tre(C, n, knob, swap, margin=2 if policy == "tre_cautious" else 1)
    return dict(scenario=scen, policy=policy, replicas=n, gpus=8 * n, knob=knob, swap_s=swap, moves=moves,
                worst_hour_min=round(min(wh), 4), **{f"worst_{nm}": round(w, 4) for nm, w in zip(NAMES, wh)},
                passes=min(wh) >= TARGET, secs=round(time.time() - t0))


if __name__ == "__main__":
    J = [(s, "shared", n, None, 0.0) for s in SHIFTS for n in range(9, 14)]
    J += [(s, pol, n, k, sw) for s in SHIFTS for pol in ("tre", "tre_cautious") for n in range(11, 15) for k in (0.4, 0.5, 0.6) for sw in (1.3, 60.0)]
    rows = []
    with Pool(int(os.environ.get("POOL", 8))) as p:
        for i, r in enumerate(p.imap_unordered(job, J), 1):
            rows.append(r); print(time.strftime("%H:%M:%S"), f"{i}/{len(J)}", r["scenario"], r["policy"], r["gpus"], r["knob"], r["swap_s"], "->", r["worst_hour_min"], "moves", r["moves"], flush=True)
    df = pd.DataFrame(rows).sort_values(["scenario", "policy", "swap_s", "knob", "gpus"]); df.to_csv("risultati/ext_tre_runs.csv", index=False)
    best = df[df.passes].groupby(["scenario", "policy", "swap_s"]).gpus.min().reset_index()
    best.to_csv("risultati/ext_tre.csv", index=False); print(best.to_string(index=False))
