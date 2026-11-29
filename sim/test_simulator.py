"""Test unitari del simulatore. Esecuzione: python sim/test_simulator.py"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulator as S

class ConstPM:  # ogni iterazione dura esattamente 1 s
    def iter_time(self, n_decode, sum_ctx, chunks, *a, **k): return 1.0

def run(trace, n, pol="fcfs", **kw):
    return S.simulate(np.array(trace, float), ConstPM(), n, pol, **kw)

def test_controesempio_causalita():
    # 2 repliche, arrivi t=0 e t=0.5, 1 token in / 1 out: la seconda deve andare sulla replica libera
    S.CAUSAL_ROUTING = False; old = run([[0, 1, 1], [0.5, 1, 1]], 2)
    S.CAUSAL_ROUTING = True;  new = run([[0, 1, 1], [0.5, 1, 1]], 2)
    assert abs(old[1, 1] - 1.5) < 1e-9, old   # comportamento con bug riprodotto
    assert abs(new[1, 1] - 1.0) < 1e-9, new   # corretto: TTFT 1.0 s

def test_conservazione_e_ordine():
    rng = np.random.default_rng(1)
    tr = np.c_[np.sort(rng.uniform(0, 50, 400)), rng.integers(1, 3000, 400), rng.integers(1, 300, 400)]
    for pol in ["fcfs", "spf", "sjf_oracle", "static"]:
        kw = dict(max_seqs=16, token_budget=10**9) if pol == "static" else {}
        r = run(tr, 3, pol, **kw)
        assert len(r) == len(tr) and np.array_equal(r[:, 6], np.arange(len(tr)))   # ogni richiesta esce una volta
        assert (r[:, 1] > 0).all() and (r[:, 2] >= r[:, 1] - 1e-9).all()          # TTFT > 0, E2E >= TTFT
        assert (r[:, 5] >= -1e-9).all() and (r[:, 5] <= r[:, 1] + 1e-9).all()     # attesa in coda in [0, TTFT]

def test_tempi_esatti_singola_richiesta():
    # prefill 100 token in 1 iterazione (budget 2048) + 9 decode -> TTFT 1 s, E2E 10 s, TPOT 1 s
    r = run([[0, 100, 10]], 1)
    assert np.allclose(r[0, 1:4], [1, 10, 1]), r

def test_chunked_prefill():
    # prompt da 5000 token con budget 2048 -> 3 iterazioni di prefill
    r = run([[0, 5000, 1]], 1)
    assert abs(r[0, 1] - 3) < 1e-9, r

def test_spf_riordina():
    # una replica occupata da un prompt lungo; in coda arrivano lungo poi corto: SPF serve prima il corto
    tr = [[0, 4096, 2], [0.1, 4000, 2], [0.2, 10, 2]]
    f = run(tr, 1, "fcfs", max_seqs=1); s = run(tr, 1, "spf", max_seqs=1)
    assert s[2, 1] < f[2, 1] and s[1, 1] > f[1, 1]

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"): fn(); print("OK", name)
