"""The same signal under three thresholding rules: fixed, leave-one-series-out and leave-one-dataset-out."""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
"""What the threshold costs in supervision.

Three gates on the same signal, differing only in what they need to know:
  tau=0    recalibrate iff the pre-shift gap is positive. No supervision.
  LOSO     threshold learned on the other 46 series, which requires their
           shift-time outcomes.
  LODO     threshold learned on the other datasets, the stricter test of whether
           a learned threshold transfers beyond related series.
Also reports the spread of the learned threshold, which is what makes it fragile.
"""
import numpy as np
from _gate import (load, arrays, regret, gate_zero, gate_loso, gate_lodo,
                   fixed_regrets, cut_pct)

PS, SERIES, DATASET = load()
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "timesfm", "gbm_quantile", "chronos-t5-tiny"]


def show_cut(best_fixed, r):
    """Regret cut is undefined when the best fixed policy is already optimal."""
    return "   n/a" if best_fixed < 1e-6 else f"{cut_pct(best_fixed, r):6.1f}"


print("=" * 104)
print("Supervision ablation: the same signal under three thresholding rules")
print("=" * 104)
print(f"{'head':20s}{'best fixed':>11s}{'R_best':>8s}"
      f"{'R_tau0':>8s}{'cut%':>7s}{'R_LOSO':>8s}{'cut%':>7s}{'R_LODO':>8s}{'cut%':>7s}"
      f"{'supervision needed':>22s}")
for h in HEADS:
    ser, gap, raw, rec = arrays(PS, SERIES, h)
    fx, _ = fixed_regrets(PS, SERIES, h, raw, rec)
    nb = min(fx, key=fx.get)
    bf = fx[nb]
    r0 = regret(gate_zero(gap, raw, rec), raw, rec)
    gl, taus = gate_loso(gap, raw, rec)
    rl = regret(gl, raw, rec)
    rd = regret(gate_lodo(gap, raw, rec, ser, DATASET), raw, rec)
    print(f"{h:20s}{nb:>11s}{bf:8.4f}"
          f"{r0:8.4f}{show_cut(bf, r0):>7s}{rl:8.4f}{show_cut(bf, rl):>7s}"
          f"{rd:8.4f}{show_cut(bf, rd):>7s}")
print("\ntau=0 needs no shift-time outcomes; LOSO needs them for 46 series; "
      "LODO needs them for 9 datasets.")

print("\nLearned-threshold spread (CRPS units; a stable rule would show one value):")
print(f"{'head':20s}{'median':>10s}{'min':>10s}{'max':>10s}{'distinct':>9s}{'frac<=0':>9s}")
for h in HEADS:
    ser, gap, raw, rec = arrays(PS, SERIES, h)
    _, taus = gate_loso(gap, raw, rec)
    fin = taus[np.isfinite(taus)]
    lo = f"{fin.min():+.5f}" if len(fin) else "  -inf"
    hi = f"{fin.max():+.5f}" if len(fin) else "  -inf"
    print(f"{h:20s}{np.median(taus):+10.5f}{lo:>10s}{hi:>10s}"
          f"{len(set(np.round(taus, 6))):9d}{np.mean(taus <= 0):9.2f}")
