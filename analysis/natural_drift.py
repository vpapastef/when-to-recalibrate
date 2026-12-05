"""Tests the gate on un-injected data, predicting the late natural window from the early one."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Gate evaluated on natural, un-injected drift.

Splits each series' natural evaluation window into an early half, from which the
pre-shift statistic is computed, and a late half used as the future target, then
tests whether the early-window statistic predicts per-series recalibration value
in the late window.
"""
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = ROOT
PS = json.load(open(f"{ROOT}/analysis/perstep_results.json"))
RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base", "gbm_quantile"]
HEADS = [h for h in LADDER if h in PS]
rng = np.random.default_rng(0)

def perm_p(x, y, rho, n=5000):
    return (sum(abs(spearmanr(x, rng.permutation(y)).correlation) >= abs(rho) for _ in range(n))+1)/(n+1)

print(f"{'head':20s}{'n':>4s}{'rho(early->late)':>17s}{'p':>7s}{'reg_raw':>9s}{'reg_aci':>9s}"
      f"{'reg_t0':>9s}{'cut%':>7s}{'reg_LOSO':>9s}{'cut%':>7s}")
for h in HEADS:
    sig, lr, la = [], [], []
    for s, regs in PS[h].items():
        nat = regs.get("NAT", {})
        if RAW not in nat or ACI not in nat: continue
        pr, pa = nat[RAW].get("_pb_steps"), nat[ACI].get("_pb_steps")
        if pr is None or pa is None: continue
        pr, pa = np.array(pr), np.array(pa); T = len(pr); h2 = T // 2
        sig.append(float(np.mean(pr[:h2]) - np.mean(pa[:h2])))
        lr.append(float(np.mean(pr[h2:]))); la.append(float(np.mean(pa[h2:])))
    sig, lr, la = map(np.array, (sig, lr, la))
    late_gap = lr - la; rho = spearmanr(sig, late_gap).correlation; p = perm_p(sig, late_gap, rho)
    oracle = np.minimum(lr, la); gate = np.empty(len(lr))
    for i in range(len(lr)):
        tr = [j for j in range(len(lr)) if j != i]; bt, br = 0.0, np.inf
        for tau in np.r_[-np.inf, np.sort(sig[tr]), np.inf]:
            r = np.mean((np.where(sig[tr] > tau, la[tr], lr[tr]) - oracle[tr]) / lr[tr])
            if r < br: br, bt = r, tau
        gate[i] = la[i] if sig[i] > bt else lr[i]
    gate0 = np.where(sig > 0, la, lr)
    reg = lambda c: float(np.mean((c - oracle) / lr))
    rr, ra, rg, rg0 = reg(lr), reg(la), reg(gate), reg(gate0)
    bf = min(rr, ra)
    cut = (bf - rg) / max(bf, 1e-9) * 100
    cut0 = (bf - rg0) / max(bf, 1e-9) * 100
    print(f"{h:20s}{len(sig):4d}{rho:+17.3f}{p:7.3f}{rr:9.4f}{ra:9.4f}"
          f"{rg0:9.4f}{cut0:7.1f}{rg:9.4f}{cut:7.1f}")
print("\nGenuine natural-drift test: early-natural online-gap -> LATE natural window (no injection).")
print("Positive rho + gate cut => the gate transfers to un-injected natural drift.")
