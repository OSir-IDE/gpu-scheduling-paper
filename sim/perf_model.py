"""Performance model per-iterazione di Qwen2.5-72B su un replica H100 (tensor parallel),
calibrato sui profili misurati pubblicati da Vidur (Qwen-72B, H100).
Tempi in secondi."""
import numpy as np, pandas as pd
from pathlib import Path

N_LAYERS, D_MODEL = 80, 8192
GQA_DECODE_SCALE = 8 / 64   # Qwen2.5-72B: 8 KV head (GQA) vs 64 del profilo Qwen-72B (MHA)
CPU_OVERHEAD_S = 0.002      # overhead fisso per iterazione (scheduling, sampling)

class PerfModel:
    PROFILED_CTX = 4096   # contesto massimo misurato nei profili Vidur

    def __init__(self, prof_dir, tp=8, attn_long_mult=1.0, attn_mult=1.0, mlp_mult=1.0, gqa_scale=GQA_DECODE_SCALE):
        """Moltiplicatori per l'analisi di sensitivita':
        attn_long_mult: costo attention per la parte di contesto oltre 4096 token (fuori dominio dei profili)
        attn_mult: costo attention complessivo; mlp_mult: costo MLP; gqa_scale: correzione GQA sul decode."""
        p = Path(prof_dir); self.tp = tp
        self.m_long, self.m_attn, self.m_mlp, self.gqa = attn_long_mult, attn_mult, mlp_mult, gqa_scale
        m = pd.read_csv(p/"mlp.csv"); m = m[m.num_tensor_parallel_workers == tp]
        cols = [c for c in m.columns if c.startswith("time_stats.") and c.endswith(".median")]
        g = m.assign(t=m[cols].sum(axis=1)).groupby("num_tokens").t.median()
        self.mlp_x, self.mlp_y = g.index.values.astype(float), g.values
        hi = g[g.index >= 2048]; self.mlp_slope = np.polyfit(hi.index, hi.values, 1)[0]
        a = pd.read_csv(p/"attention.csv"); a = a[a.num_tensor_parallel_workers == tp]
        tcols = lambda k: [c for c in a.columns if c.startswith("time_stats.") and c.endswith(".median") and (k in c)]
        d = a[~a.is_prefill].copy()
        d["t"] = d[tcols("")].fillna(0).sum(axis=1)
        X = np.c_[np.ones(len(d)), d.batch_size, d.batch_size*d.kv_cache_size]
        self.dec = np.linalg.lstsq(X, d.t.values, rcond=None)[0]
        q = a[a.is_prefill].copy()
        q["t"] = q[tcols("")].fillna(0).sum(axis=1)
        c, k = q.prefill_chunk_size.astype(float), q.kv_cache_size.astype(float)
        X = np.c_[np.ones(len(q)), c, c*(k + c/2)]
        self.pre = np.linalg.lstsq(X, q.t.values, rcond=None)[0]
        ar = pd.read_csv(p/"allreduce.csv"); ar = ar[ar.num_workers == tp].groupby("size")["time_stats.all_reduce.median"].median()
        self.ar_x, self.ar_y = np.log(ar.index.values.astype(float)), ar.values

    def _mlp(self, n):
        if n <= self.mlp_x[-1]: return np.interp(n, self.mlp_x, self.mlp_y)
        return self.mlp_y[-1] + self.mlp_slope*(n - self.mlp_x[-1])
    def _ar(self, n):
        return np.interp(np.log(max(n, 1)*D_MODEL*2), self.ar_x, self.ar_y, right=None)

    def iter_time(self, n_decode, sum_ctx_decode, prefill_chunks, sum_excess_decode=0.0):
        """n_decode: richieste in decode; sum_ctx_decode: somma dei token in KV-cache delle decode;
        prefill_chunks: lista di (chunk_tokens, tokens_gia_in_cache)."""
        n_tok = n_decode + sum(c for c, _ in prefill_chunks)
        if n_tok == 0: return 0.0
        ms = self.m_mlp*self._mlp(n_tok) + 2*self._ar(n_tok)
        if n_decode:
            eff_ctx = sum_ctx_decode + (self.m_long - 1.0)*sum_excess_decode
            ms += self.m_attn*self.gqa*max(0.0, self.dec[0] + self.dec[1]*n_decode + self.dec[2]*eff_ctx)
        for c, k in prefill_chunks:
            quad = self.pre[2]*c*(k + c/2)
            f = max(0.0, k + c - self.PROFILED_CTX)/(k + c)
            ms += self.m_attn*max(0.0, self.pre[0] + self.pre[1]*c + quad*(1 - f + f*self.m_long))
        return N_LAYERS*ms/1000 + CPU_OVERHEAD_S

if __name__ == "__main__":
    import sys
    for tp in (4, 8):
        pm = PerfModel(sys.argv[1], tp)
        print(f"TP{tp}: decode coef={pm.dec.round(6)} prefill coef={pm.pre.round(8)}")
        for b in (1, 8, 32, 64):
            print(f"   decode batch={b:3d} ctx=1000 -> TPOT {pm.iter_time(b, b*1000, [])*1000:6.1f} ms")
        for c in (512, 2048):
            print(f"   prefill {c} tok -> {pm.iter_time(0,0,[(c,0)])*1000:6.1f} ms")
