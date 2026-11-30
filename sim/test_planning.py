"""Checks of the monthly planning model (ext_deferral_pooling.py), run from the project folder:
python sim/test_planning.py
1. a scenario compared with itself is deferred by 0 months;
2. the same order path shifted one month later is deferred by exactly 1 month;
3. without demand noise, with lead time 0, 1 or 3 months, the model reproduces the break-even formula
   T = 12 ln(1/(1-gamma)) / (b ln G) (Section 6.3), because both scenarios start from the same installed fleet;
4. with lead time 0, orders are delivered at once (no order is placed twice)."""
import os
import numpy as np

src = open(os.path.join("sim", "ext_deferral_pooling.py"), encoding="utf8").read()
ns = {}
exec(src[:src.index("mm = pd.read_csv")].replace('os.path.dirname(os.path.dirname(os.path.abspath(__file__)))', '"."'), ns)
cum, deferral, b = ns["cum_orders"], ns["deferral"], ns["b"]

base = cum(3, 3, 0.0)
assert abs(deferral(base, base[11])) < 1e-9, "a scenario compared with itself must give 0"
assert abs(deferral(np.r_[0.0, base[:-1]], base[11]) - 1.0) < 1e-9, "a one-month shift must give 1"

ns["SIGMA"], ns["PATHS"] = 0.0, 1
for G in (3, 10):
    for g in (0.07, 0.13, 0.23):
        T = 12 * np.log(1 / (1 - g)) / (b * np.log(G))
        for L in (0, 1, 3):
            d = deferral(cum(G, L, g), cum(G, L, 0.0)[11])
            assert abs(d - T) < 0.05, f"G={G} gamma={g} L={L}: model {d:.3f} vs formula {T:.3f}"
o = np.diff(np.r_[0.0, cum(3, 0, 0.0)])
assert o[2] < 1.2 * o[1] and o[3] < 1.2 * o[2], "L = 0 must not re-order: monthly orders grow only with demand"
print("planning model checks passed")
