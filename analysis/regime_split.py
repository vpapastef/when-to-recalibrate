"""Gate results for the two injected shift regimes separately."""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
"""VIS and HID separately.

The main table averages the two injected regimes. They stress the native head in
different ways (a visible mean and variance jump from the evaluation midpoint
versus a hidden one-sided drift across the whole window), so this reports the
signal and the gate under each regime on its own.
"""
import numpy as np
from scipy.stats import spearmanr
from _gate import load, arrays, regret, gate_zero, fixed_regrets, cut_pct

PS, SERIES, DATASET = load()
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "timesfm", "gbm_quantile", "chronos-t5-tiny"]

print("=" * 92)
print("Injected regimes separately (gate = supervision-free tau=0)")
print("=" * 92)
print(f"{'head':20s}{'regime':>9s}{'%ACIwin':>9s}{'rho':>7s}{'R_raw':>8s}{'R_ACI':>8s}"
      f"{'R_gate':>8s}{'cut%':>7s}")
for h in HEADS:
    for rg in [("VIS",), ("HID",), ("VIS", "HID")]:
        ser, gap, raw, rec = arrays(PS, SERIES, h, regimes=rg)
        rho = spearmanr(gap, raw - rec).correlation
        g0 = gate_zero(gap, raw, rec)
        r_raw, r_rec, r_g = regret(raw, raw, rec), regret(rec, raw, rec), regret(g0, raw, rec)
        bf = min(r_raw, r_rec)
        cut = "   n/a" if bf < 1e-6 else f"{cut_pct(bf, r_g):6.1f}"
        print(f"{h:20s}{'+'.join(rg):>9s}{np.mean(raw - rec > 0):9.2f}{rho:+7.2f}"
              f"{r_raw:8.4f}{r_rec:8.4f}{r_g:8.4f}{cut:>7s}")
