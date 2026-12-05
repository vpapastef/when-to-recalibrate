"""Interval coverage and width under shift, by head and policy."""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
"""Interval quality under shift: per-series coverage and interval width.

Gating skips recalibration on the raw-favoring series, so the question is whether
that costs coverage. Reports the 80% interval's empirical coverage (mean, spread
and per-series extremes) and mean scaled interval width for each policy.
"""
import numpy as np
from _gate import load, arrays, gate_zero, RAW, ACI, PID, SHIFT

PS, SERIES, DATASET = load()
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "timesfm", "gbm_quantile", "chronos-t5-tiny"]


def field(head, ser, arm, key):
    return np.array([np.mean([PS[head][s][r][arm][key] for r in SHIFT]) for s in ser])


print("=" * 96)
print("80% interval coverage and width under shift (nominal coverage 0.80)")
print("=" * 96)
print(f"{'head':20s}{'policy':>9s}{'cov':>7s}{'sd':>7s}{'min':>7s}{'max':>7s}"
      f"{'|cov-.8|':>10s}{'width':>8s}{'series<0.7':>11s}")
for h in HEADS:
    ser, gap, raw, rec = arrays(PS, SERIES, h)
    g0 = gate_zero(gap, raw, rec)
    picks_aci = np.isclose(g0, rec)
    cov = {nm: field(h, ser, arm, "cov80") for arm, nm in [(RAW, "raw"), (ACI, "ACI"), (PID, "PID")]}
    wid = {nm: field(h, ser, arm, "msiw80") for arm, nm in [(RAW, "raw"), (ACI, "ACI"), (PID, "PID")]}
    cov["gate"] = np.where(picks_aci, cov["ACI"], cov["raw"])
    wid["gate"] = np.where(picks_aci, wid["ACI"], wid["raw"])
    for nm in ["raw", "ACI", "PID", "gate"]:
        c, w = cov[nm], wid[nm]
        print(f"{h:20s}{nm:>9s}{c.mean():7.3f}{c.std():7.3f}{c.min():7.3f}{c.max():7.3f}"
              f"{np.mean(np.abs(c - 0.8)):10.3f}{w.mean():8.3f}{int(np.sum(c < 0.7)):11d}")
    print(f"{'':20s}{'gate vs ACI':>9s}{cov['gate'].mean() - cov['ACI'].mean():+7.3f}"
          f"{'':21s}{'':10s}{wid['gate'].mean() - wid['ACI'].mean():+8.3f}")
