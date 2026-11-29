"""Simulatore a eventi discreti di un cluster di repliche LLM (vLLM-like):
continuous batching + chunked prefill, routing join-shortest-queue,
politiche di coda: fcfs | spf (shortest-prompt-first) | sjf_oracle (prompt+output noti),
con anti-starvation (aging): chi aspetta piu' di AGING_S secondi passa davanti."""
import heapq, math
from collections import deque
import numpy as np

TOKEN_BUDGET = 2048     # max token per iterazione (chunked prefill, stile vLLM)
MAX_SEQS = 256          # max richieste in esecuzione per replica
KV_CAPACITY = 1_200_000 # token di KV-cache per replica (8xH100, Qwen2.5-72B bf16 GQA ~320 KB/token)
AGING_S = 5.0
PRIORITY_AGING_S = 60.0  # priority policy: a waiting non-urgent request jumps ahead only after 60 s
ADAPTIVE_TARGET_S = 0.045  # tempo d'iterazione obiettivo (sotto SLO TPOT 50 ms)
MIN_CHUNK = 256
_TAB_CACHE = {}
CAUSAL_ROUTING = True

class Req:
    __slots__ = ("i","arr","pin","pout","pre_left","ctx","dec_left","first","done","adm","u")
    def __init__(s, i, arr, pin, pout):
        s.i, s.arr, s.pin, s.pout = i, arr, pin, pout
        s.pre_left, s.ctx, s.dec_left = pin, 0, pout - 1
        s.first = s.done = s.adm = None
        s.u = 0  # 1 = urgent request (priority policy)

class Replica:
    def __init__(s, pm, policy, token_budget=TOKEN_BUDGET, max_seqs=MAX_SEQS):
        s.pm, s.policy, s.clock = pm, policy, 0.0
        s.budget, s.max_seqs = token_budget, max_seqs
        s.kv_cap = KV_CAPACITY
        s.outstanding = 0  # token assegnati e non ancora completati (per routing token-aware)
        s.stats = dict(pops=0, reordered=0, blocked_kv=0, blocked_seqs=0, iters_with_queue=0, iters=0)
        s.adaptive = token_budget == "adaptive"
        if s.adaptive and id(pm) in _TAB_CACHE: s.tab = _TAB_CACHE[id(pm)]
        elif s.adaptive:  # tabella: per n decode, max token per iterazione con iter_time <= target
            tgt = ADAPTIVE_TARGET_S; s.tab = []
            for nd in range(MAX_SEQS + 1):
                lo, hi = 0, 4096
                while lo < hi:
                    mid = (lo + hi + 1)//2
                    if pm.iter_time(nd, nd*1000, [(mid, 0)]) <= tgt: lo = mid
                    else: hi = mid - 1
                s.tab.append(max(MIN_CHUNK, nd + lo))
            _TAB_CACHE[id(pm)] = s.tab
        s.running, s.heap, s.fifo, s.nwait, s.kv = [], [], deque(), 0, 0
        s.last_done = []  # richieste completate nell'ultimo passo (possibile done > tempo corrente)
    def load_at(s, t):
        """Richieste nel sistema al tempo t. L'ultima iterazione eseguita puo' terminare dopo t:
        le richieste che completano in quell'iterazione sono ancora in servizio al tempo t
        (correzione del bug di causalita' segnalato nell'audit indipendente)."""
        return len(s.running) + s.nwait + sum(1 for r in s.last_done if r.done > t)
    def outstanding_at(s, t):
        return s.outstanding + sum(r.pin + r.pout for r in s.last_done if r.done > t)
    def enqueue(s, r):
        key = {"fcfs": r.arr, "static": r.arr, "spf": r.pin, "sjf_oracle": r.pin + r.pout,
               "priority": (0.0 if r.u else 1e9) + r.arr}[s.policy]
        s.outstanding += r.pin + r.pout
        heapq.heappush(s.heap, (key, r.arr, r.i, r)); s.fifo.append(r); s.nwait += 1
    def _pop(s, now):
        taken = s._taken
        while s.fifo and s.fifo[0].i in taken: s.fifo.popleft()
        if s.policy != "fcfs" and s.fifo and now - s.fifo[0].arr > (PRIORITY_AGING_S if s.policy == "priority" else AGING_S):
            r = s.fifo[0]
        else:
            while s.heap[0][3].i in taken: heapq.heappop(s.heap)
            r = s.heap[0][3]
        return r
    def _take(s, r):
        st = s.stats; st["pops"] += 1
        while s.fifo and s.fifo[0].i in s._taken: s.fifo.popleft()
        if s.fifo and s.fifo[0] is not r: st["reordered"] += 1
        s._taken.add(r.i); s.nwait -= 1; r.adm = s.clock
    def advance(s, t_until, finished):
        """Esegue iterazioni finche' clock < t_until."""
        while s.clock < t_until:
            if not s.running and s.nwait == 0:
                s.clock = t_until; return
            if s.running and (s.nwait == 0 or s.policy == "static") and all(r.pre_left == 0 for r in s.running):
                # solo decode: salto multiplo di iterazioni (fast-forward)
                n = len(s.running); sc = sum(r.ctx for r in s.running)
                ex = sum(max(0, r.ctx - 4096) for r in s.running)
                dt = s.pm.iter_time(n, sc, [], ex)
                k = min(min(r.dec_left for r in s.running), max(1, math.ceil((t_until - s.clock)/dt)))
                dt = s.pm.iter_time(n, sc + n*k/2, [], ex + sum(k/2 for r in s.running if r.ctx + k > 4096))
                s.clock += k*dt
                still = []; s.last_done = []
                for r in s.running:
                    r.dec_left -= k; r.ctx += k
                    if r.dec_left <= 0:
                        r.done = s.clock; s.kv -= (r.pin + r.pout); s.outstanding -= r.pin + r.pout; finished.append(r); s.last_done.append(r)
                    else: still.append(r)
                s.running = still
                continue
            s._iteration(finished)
    def _iteration(s, finished):
        now = s.clock
        dec = [r for r in s.running if r.pre_left == 0]
        budget = (s.tab[min(len(dec), MAX_SEQS)] if s.adaptive else s.budget) - len(dec)
        chunks, pre = [], []
        for r in s.running:
            if r.pre_left > 0 and budget > 0:
                c = min(r.pre_left, budget); chunks.append((c, r.ctx)); pre.append((r, c)); budget -= c
        s.stats["iters"] += 1
        if s.nwait: s.stats["iters_with_queue"] += 1
        if s.policy == "static":  # batching statico: nuovo batch solo quando il precedente e' finito
            budget = 10**9 if not s.running else 0
        if budget > 0 and s.nwait and len(s.running) >= s.max_seqs: s.stats["blocked_seqs"] += 1
        while budget > 0 and s.nwait and len(s.running) < s.max_seqs:
            r = s._pop(now)
            if s.kv + r.pin + r.pout > s.kv_cap: s.stats["blocked_kv"] += 1; break
            s._take(r); s.running.append(r); s.kv += r.pin + r.pout
            c = min(r.pre_left, budget); chunks.append((c, 0)); pre.append((r, c)); budget -= c
        dt = s.pm.iter_time(len(dec), sum(r.ctx for r in dec), chunks, sum(max(0, r.ctx - 4096) for r in dec))
        s.clock = now + dt
        still = []; s.last_done = []
        for r in dec:
            r.dec_left -= 1; r.ctx += 1
        for r, c in pre:
            r.pre_left -= c; r.ctx += c
            if r.pre_left == 0: r.first = s.clock
        for r in s.running:
            if r.pre_left == 0 and r.dec_left <= 0:
                if r.first is None: r.first = s.clock
                r.done = s.clock; s.kv -= (r.pin + r.pout); s.outstanding -= r.pin + r.pout; finished.append(r); s.last_done.append(r)
            else: still.append(r)
        s.running = still

def simulate(trace, pm, n_replicas, policy, demand_scale=1.0, token_budget=TOKEN_BUDGET, max_seqs=MAX_SEQS, routing="count", kv_cap=KV_CAPACITY, return_stats=False, urgent=None):
    """trace: array (arrival_s, input_tokens, output_tokens). demand_scale>1 comprime i tempi."""
    reps = [Replica(pm, policy, token_budget, max_seqs) for _ in range(n_replicas)]
    taken = set()
    for rp in reps: rp._taken = taken; rp.kv_cap = kv_cap
    finished = []
    arr = trace[:, 0] / demand_scale
    for i in range(len(trace)):
        t = arr[i]
        for rp in reps: rp.advance(t, finished)
        if CAUSAL_ROUTING:
            rp = min(reps, key=(lambda x: x.load_at(t)) if routing == "count" else (lambda x: x.outstanding_at(t)))
        else:  # versione originale (con bug), mantenuta solo per il confronto di regressione
            rp = min(reps, key=(lambda x: len(x.running) + x.nwait) if routing == "count" else (lambda x: x.outstanding))
        rq = Req(i, t, int(trace[i, 1]), max(1, int(trace[i, 2])))
        if urgent is not None: rq.u = int(urgent[i])
        rp.enqueue(rq)
    for rp in reps: rp.advance(1e12, finished)
    out = np.zeros((len(finished), 7))
    for j, r in enumerate(finished):
        out[j] = (r.arr, r.first - r.arr, r.done - r.arr, (r.done - r.first)/max(1, r.pout - 1), r.pout, r.adm - r.arr, r.i)
    out = out[np.argsort(out[:, 6])]
    if return_stats:
        st = {k: sum(rp.stats[k] for rp in reps) for k in reps[0].stats}
        return out, st
    return out  # arrival, ttft, e2e, tpot, out_tokens

def metrics(res, ttft_slo=2.0, tpot_slo=0.05):
    ttft, tpot = res[:, 1], res[:, 3]
    ok = (ttft <= ttft_slo) & ((tpot <= tpot_slo) | (res[:, 4] <= 1))
    return {"slo_attainment": ok.mean(), "fail_ttft": (ttft > ttft_slo).mean(), "fail_tpot": ((tpot > tpot_slo) & (res[:, 4] > 1)).mean(), "ttft_p50": np.median(ttft), "ttft_p95": np.quantile(ttft, .95),
            "tpot_p50_ms": 1000*np.median(tpot[res[:, 4] > 1]), "e2e_p50": np.median(res[:, 2]),
            "goodput_rps": ok.sum() / (res[:, 0].max() - res[:, 0].min())}
