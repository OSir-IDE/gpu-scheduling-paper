"""M.5 / P.8: what if reassigning GPUs is not instant? Uses the runs of M.4 and P.6 (no new simulation).

In M.4 and P.6 a model gives up or receives replicas at the start of each interval at no cost. If loading a model
takes time, a cautious operator loads the incoming replicas before releasing the outgoing ones ("load ahead"), so
across each boundary between intervals i-1 and i every model holds max(need(i-1), need(i)) GPUs. The pool must
own the peak of that sum. Dedicated clusters are unchanged (they never move). This bounds the cost of loading
from above for loads shorter than one interval: a load of a few seconds (Prism, 2026) costs far less.
Run from the project folder: python sim/loadahead_check.py -> risultati/loadahead_check.csv"""
import numpy as np, pandas as pd


def pool(rows, key, gpus):
    L = max(len(x) for x in rows[key])
    mat = np.array([np.pad(np.array(x) * g, (0, L - len(x))) for x, g in zip(rows[key], gpus)])
    ded = int(mat.max(axis=1).sum()); free = int(mat.sum(axis=0).max())
    ahead = np.maximum(mat, np.c_[mat[:, :1], mat[:, :-1]])          # hold both sides of every boundary
    return ded, free, int(ahead.sum(axis=0).max())


out = []
R = pd.read_json("risultati/ext_sized_replicas_runs.json")
for (w, v), G in R.groupby(["window", "variant"]):
    G = G[G["rank"] < 30]
    for dt in (15, 5):
        d, f, a = pool(G, f"need_{dt}", G.gpus_per_replica)
        out.append(dict(test="M.4 (30 models)", window=w, variant=v, dt_min=dt, dedicated=d, pooled_free_switch=f, pooled_load_ahead=a))
P = pd.read_json("risultati/ext_pool3_hourly_runs.json")
for v, G in P.groupby("variant"):
    for dt in (60, 15):
        d, f, a = pool(G, f"need_{dt}", [1] * len(G))                  # P.6 runs already store GPUs
        out.append(dict(test="P.6 (3 model days)", window="-", variant=v, dt_min=dt, dedicated=d, pooled_free_switch=f, pooled_load_ahead=a))
O = pd.DataFrame(out)
O["saving_free"] = (1 - O.pooled_free_switch / O.dedicated).round(3); O["saving_load_ahead"] = (1 - O.pooled_load_ahead / O.dedicated).round(3)
O.to_csv("risultati/loadahead_check.csv", index=False)
print(O[O.test.str.startswith("P.6")].to_string(index=False))
print(O[O.test.str.startswith("M.4")].groupby(["variant", "dt_min"])[["saving_free", "saving_load_ahead"]].median())
