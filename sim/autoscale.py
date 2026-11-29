"""Extension 1: GPU allocation over time (autoscaling).

Same cluster model as simulator.py (8xH100 replicas, continuous batching, FCFS queue,
join-shortest-queue routing), but the number of replicas changes during the window.

Autoscalers (one tuning knob each, swept to find the cheapest setting that meets the SLO):
  fixed        : constant N replicas (static provisioning, the old baseline)
  reactive     : "standard" concurrency autoscaler (Knative/KServe style): replicas =
                 ceil(requests in system, averaged over the last 60 s / target per replica)
  token_aware  : workload-aware: replicas = ceil(GPU work arriving per second (prefill and
                 decode tokens weighted by their cost in the performance model) / target
                 utilisation) + a term for the backlog
  forecast     : like token_aware, but on a Holt (level + trend) exponential-smoothing forecast of the
                 work rate, projected to when a replica started now would be serving (a realistic forecaster)
  oracle       : like token_aware, but it sees the arrivals of the window in which new capacity
                 would be ready (clairvoyant, an upper bound, not a real policy)

Scale-up: new replicas serve traffic after COLD seconds (model loading). A replica that is
draining can be reactivated at once. Scale-down: one stabilisation window (the maximum of the
desired counts of the last STAB seconds), then drain; a draining replica is billed until it is empty.
Cost metric: GPU-hours billed (8 GPUs per replica, from start request to switch-off).
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import Replica, Req, metrics, TOKEN_BUDGET, MAX_SEQS, KV_CAPACITY

GPUS_PER_REPLICA = 8
TICK = 15.0       # control interval (s)
WINDOW = 60.0     # measurement window (s)
STAB = 180.0      # scale-down stabilisation window (s)
N_MIN, N_MAX = 1, 16
HOLT_ALPHA, HOLT_BETA = 0.5, 0.3   # smoothing weights of the forecast autoscaler (level, trend)


class Slot:
    """A replica plus its life cycle: starting -> active -> draining -> off."""
    def __init__(s, rep, t_req, ready):
        s.rep, s.t_req, s.ready, s.state, s.t_off = rep, t_req, ready, "starting", None


def work_coeffs(pm):
    """Replica-seconds per prefill token and per decode token, in a typical batched regime."""
    a = pm.iter_time(0, 0, [(TOKEN_BUDGET, 0)]) / TOKEN_BUDGET
    b = pm.iter_time(64, 64 * 1500, []) / 64
    return a, b


def simulate_autoscale(trace, pm, scaler, knob, cold=60.0, n0=5, demand_scale=1.0, policy="fcfs", n_min=N_MIN, n_max=N_MAX, gpus_per_replica=GPUS_PER_REPLICA, kv_cap=KV_CAPACITY, stab=STAB):
    arr = trace[:, 0] / demand_scale
    pin, pout = trace[:, 1].astype(int), np.maximum(1, trace[:, 2].astype(int))
    a, b = work_coeffs(pm)
    work = a * pin + b * pout                      # replica-seconds of work per request
    cum = np.concatenate([[0.0], np.cumsum(work)])
    taken, finished = set(), []

    def new_rep(t):
        r = Replica(pm, policy, TOKEN_BUDGET, MAX_SEQS); r._taken = taken; r.kv_cap = kv_cap; r.clock = t
        return r

    slots = [Slot(new_rep(0.0), 0.0, 0.0) for _ in range(n0)]
    for s_ in slots: s_.state = "active"
    fc = {"L": None, "T": 0.0}                      # Holt forecaster state (forecast scaler)
    hist = []                                       # (t, desired) for stabilisation
    timeline = []                                   # (t, replicas billed, replicas active)
    conc_samples = []

    def advance_all(t):
        for s_ in slots:
            if s_.state in ("active", "draining") or (s_.state == "starting" and s_.ready <= t):
                if s_.state == "starting":
                    s_.state = "active"; s_.rep.clock = max(s_.rep.clock, s_.ready)
                s_.rep.advance(t, finished)
                if s_.state == "draining" and not s_.rep.running and s_.rep.nwait == 0:
                    last = max([r.done for r in s_.rep.last_done], default=s_.t_drain)
                    s_.state, s_.t_off = "off", max(s_.t_drain, min(last, t))

    def window_work(t0, t1):
        i0, i1 = np.searchsorted(arr, [t0, t1])
        return (cum[i1] - cum[i0]) / max(1e-9, t1 - t0)

    def control(t):
        live = [s_ for s_ in slots if s_.state in ("active", "starting")]
        active = [s_ for s_ in slots if s_.state == "active"]
        conc = sum(s_.rep.load_at(t) for s_ in active)
        conc_samples.append((t, conc))
        if scaler == "fixed":
            desired = n0
        elif scaler == "reactive":
            recent = [c for (tt, c) in conc_samples if tt > t - WINDOW]
            desired = math.ceil(np.mean(recent) / knob)
        else:
            if scaler == "token_aware":
                rate = window_work(t - WINDOW, t)
            elif scaler == "forecast":
                # Holt's double exponential smoothing of the observed work rate (level + trend),
                # projected to the moment a replica started now would be serving
                obs = window_work(t - WINDOW, t)
                if fc["L"] is None:
                    fc["L"], fc["T"] = obs, 0.0
                else:
                    L0 = fc["L"]
                    fc["L"] = HOLT_ALPHA * obs + (1 - HOLT_ALPHA) * (L0 + fc["T"])
                    fc["T"] = HOLT_BETA * (fc["L"] - L0) + (1 - HOLT_BETA) * fc["T"]
                rate = max(0.0, fc["L"] + fc["T"] * (cold + WINDOW / 2) / TICK)
            else:  # oracle: the window in which a replica started now would be serving
                rate = max(window_work(t, t + WINDOW), window_work(t + cold, t + cold + WINDOW))
            backlog = sum(sum(work[r.i] for r in s_.rep.fifo if r.i not in taken) for s_ in active)
            desired = math.ceil((rate + backlog / 60.0) / knob)
        desired = int(min(n_max, max(n_min, desired)))
        hist.append((t, desired))
        target = max(d for (tt, d) in hist if tt > t - stab) if scaler != "fixed" else desired
        n_live = len(live)
        if target > n_live:
            need = target - n_live
            for s_ in slots:                         # reactivate draining replicas first (no cold start)
                if need and s_.state == "draining":
                    s_.state = "active"; need -= 1
            for _ in range(need):
                slots.append(Slot(new_rep(t + cold), t, t + cold))
        elif target < n_live:
            extra = n_live - target
            for s_ in sorted(live, key=lambda x: (x.state != "starting", x.rep.load_at(t))):
                if not extra: break
                if s_.state == "starting":            # cancel a start that has not finished
                    s_.state, s_.t_off = "off", t
                else:
                    s_.state, s_.t_drain = "draining", t
                extra -= 1
        timeline.append((t, sum(s_.state != "off" for s_ in slots),
                         sum(s_.state == "active" for s_ in slots),
                         sum(s_.state == "starting" for s_ in slots),
                         sum(s_.state == "draining" for s_ in slots),
                         sum(s_.rep.load_at(t) for s_ in slots if s_.state in ("active", "draining"))))

    next_tick = TICK
    for i in range(len(arr)):
        t = arr[i]
        while next_tick <= t:
            advance_all(next_tick); control(next_tick); next_tick += TICK
        advance_all(t)
        active = [s_ for s_ in slots if s_.state == "active"]
        rp = min(active, key=lambda x: x.rep.load_at(t)).rep
        rp.enqueue(Req(i, t, int(pin[i]), int(pout[i])))
    t_end = arr[-1]
    for s_ in slots:
        if s_.state != "off":
            s_.rep.advance(1e12, finished)
            if s_.t_off is None: s_.t_off = t_end
    out = np.zeros((len(finished), 7))
    for j, r in enumerate(finished):
        out[j] = (r.arr, r.first - r.arr, r.done - r.arr, (r.done - r.first) / max(1, r.pout - 1), r.pout, r.adm - r.arr, r.i)
    out = out[np.argsort(out[:, 6])]
    gpu_s = sum((min(s_.t_off, t_end) - min(s_.t_req, t_end)) for s_ in slots) * gpus_per_replica
    return out, dict(gpu_hours=gpu_s / 3600, hours=t_end / 3600, timeline=np.array(timeline),
                     peak_replicas=max(x[1] for x in timeline) if timeline else n0)
