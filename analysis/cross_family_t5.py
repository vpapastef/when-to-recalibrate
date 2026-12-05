"""Predictability and gate regret for the Chronos-T5 head, which runs at a shorter context than the Bolt heads."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Per-series predictability for the Chronos-T5 head.

This head runs at context 128 rather than 384, so it is analysed on its own
internal predictability and reported separately from the matched context-384
heads; the gate is a within-head rule, so the test is self-contained.
"""
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = ROOT
R = json.load(open(f"{ROOT}/full_results.json"))
T5 = json.load(open(f"{ROOT}/analysis/t5_ctx128_results.json"))
HEAD = "chronos-t5-tiny"
PS = T5[HEAD]
SERIES = [s for s in R["series_meta"] if s in PS]
RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
rng = np.random.default_rng(0)
print(f"{HEAD} @ctx128: {len(SERIES)}/{len(R['series_meta'])} series analyzed", flush=True)

def feats(s):
    nat, vis, hid = PS[s]["NAT"], PS[s]["VIS"], PS[s]["HID"]
    rs = 0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]); as_ = 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"])
    return (nat[RAW]["cal_err"], nat[RAW]["crps"]-nat[ACI]["crps"], rs, as_)

def perm_p(x, y, rho, n=3000):
    return (sum(abs(spearmanr(x, rng.permutation(y)).correlation) >= abs(rho) for _ in range(n))+1)/(n+1)

F = np.array([feats(s) for s in SERIES], float)
calerr, nat_gap, raw, aci = F.T
shift_gap = raw - aci
pwin = float(np.mean(shift_gap > 0)); het = min(pwin, 1-pwin)
r_ng = spearmanr(nat_gap, shift_gap).correlation; p_ng = perm_p(nat_gap, shift_gap, r_ng)
r_ce = spearmanr(calerr, shift_gap).correlation; p_ce = perm_p(calerr, shift_gap, r_ce)

oracle = np.minimum(raw, aci); gate = np.empty(len(raw))
for i in range(len(raw)):
    tr = [j for j in range(len(raw)) if j != i]
    best_tau, best_r = 0.0, np.inf
    for tau in np.r_[-np.inf, np.sort(nat_gap[tr]), np.inf]:
        r = np.mean((np.where(nat_gap[tr] > tau, aci[tr], raw[tr]) - oracle[tr]) / raw[tr])
        if r < best_r: best_r, best_tau = r, tau
    gate[i] = aci[i] if nat_gap[i] > best_tau else raw[i]
reg = lambda c: float(np.mean((c - oracle) / raw))
reg_g, reg_r, reg_a = reg(gate), reg(raw), reg(aci)
gain = (min(reg_r, reg_a) - reg_g) / max(min(reg_r, reg_a), 1e-9) * 100
gate_best = reg_g < min(reg_r, reg_a) - 1e-5

print(f"  NAT calErr (mean)     : {calerr.mean():.3f}   sd(NATgap): {np.std(nat_gap):.4f}")
print(f"  %ACI-win / HET-idx    : {pwin:.2f} / {het:.2f}")
print(f"  rho(NATgap->shift)    : {r_ng:+.3f}  [perm-p {p_ng:.3f}]")
print(f"  rho(calErr->shift)    : {r_ce:+.3f}  [perm-p {p_ce:.3f}]")
print(f"  LOO gate regret-cut   : {gain:+.1f}%   gate beats both: {gate_best}")

print("\n" + "=" * 80)
predictable = p_ng < 0.05 and abs(r_ng) >= 0.30
heterogeneous = het >= 0.15
if predictable and heterogeneous and gate_best:
    verdict = "CONFIRMS mechanism: T5 head is heterogeneous+predictable -> gate helps (as the rule predicts)."
elif not predictable and not gate_best:
    verdict = "CONFIRMS mechanism: T5 head not pre-shift-predictable -> gate correctly ABSTAINS (like TimesFM)."
elif not heterogeneous and not gate_best:
    verdict = "CONFIRMS mechanism: T5 head ~homogeneous -> fixed policy optimal, gate adds nothing (like GBM)."
else:
    verdict = "TENSION with mechanism: re-examine (predictable=%s heterogeneous=%s gate_best=%s)." % (
        predictable, heterogeneous, gate_best)
print("  " + verdict)
print(f"  => T5-tiny(ctx128) is one more point on the predictability curve: "
      f"predictable={predictable}, gate_helps={gate_best}.")
