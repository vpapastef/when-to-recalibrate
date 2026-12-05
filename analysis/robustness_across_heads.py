"""Predictability and gate regret across heads, with a leave-one-series-out threshold."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Gate across the Chronos-Bolt size ladder.

Merges full_results.json with extra_heads_results.json to evaluate the
per-series gate on the tiny, mini, small and base heads.
"""
import json
import numpy as np
from scipy.stats import spearmanr

R = json.load(open(f"{ROOT}/full_results.json"))
EX = json.load(open(f"{ROOT}/analysis/extra_heads_results.json"))
PS = dict(R["per_series"]); PS.update(EX)
SMETA = R["series_meta"]; SERIES = list(SMETA); RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base", "timesfm", "gbm_quantile"]
MODELS = [m for m in LADDER if m in PS]
rng = np.random.default_rng(0)

def dataset_of(s):
    m = SMETA.get(s, {})
    return str(m.get("dataset", s)) if isinstance(m, dict) else s

def feats(m, s):
    nat, vis, hid = PS[m][s]["NAT"], PS[m][s]["VIS"], PS[m][s]["HID"]
    rs = 0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]); as_ = 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"])
    return (nat[RAW]["cal_err"], abs(nat[RAW]["cov80"]-0.80), nat[RAW]["crps"]-nat[ACI]["crps"], rs, as_, dataset_of(s))

def perm_p(x, y, rho, n=3000):
    return (sum(abs(spearmanr(x, rng.permutation(y)).correlation) >= abs(rho) for _ in range(n))+1)/(n+1)

print(f"{'head':22s} {'natCalErr':>9s} {'%ACIwin':>8s} {'rho_calErr':>10s}{'(p)':>7s} {'rho_NATgap':>10s}{'(p)':>7s} "
      f"{'LOOgate<both':>12s} {'perDS':>6s}")
for m in MODELS:
    F = np.array([feats(m, s)[:5] for s in SERIES], float)
    ds = np.array([feats(m, s)[5] for s in SERIES])
    calerr, cov_dev, nat_gap, raw, aci = F.T
    shift_gap = raw - aci; oracle = np.minimum(raw, aci); mean_calerr = calerr.mean()
    r_ce = spearmanr(calerr, shift_gap).correlation; p_ce = perm_p(calerr, shift_gap, r_ce)
    r_ng = spearmanr(nat_gap, shift_gap).correlation; p_ng = perm_p(nat_gap, shift_gap, r_ng)
    gate = np.empty(len(F))
    for i in range(len(F)):
        tr = [j for j in range(len(F)) if j != i]
        best_tau, best_r = 0.0, np.inf
        for tau in np.r_[-np.inf, np.sort(nat_gap[tr]), np.inf]:
            r = np.mean((np.where(nat_gap[tr] > tau, aci[tr], raw[tr]) - oracle[tr]) / raw[tr])
            if r < best_r: best_r, best_tau = r, tau
        gate[i] = aci[i] if nat_gap[i] > best_tau else raw[i]
    def reg(c): return float(np.mean((c - oracle) / raw))
    gate_best = reg(gate) < min(reg(raw), reg(aci)) - 1e-5
    perds = sum(np.mean((gate[ds == d]-oracle[ds == d])/raw[ds == d]) <= min(
        np.mean((raw[ds == d]-oracle[ds == d])/raw[ds == d]), np.mean((aci[ds == d]-oracle[ds == d])/raw[ds == d]))+1e-9
        for d in set(ds))
    print(f"{m:22s} {mean_calerr:9.3f} {np.mean(shift_gap>0):8.2f} {r_ce:+10.3f}{p_ce:7.3f} {r_ng:+10.3f}{p_ng:7.3f} "
          f"{str(gate_best):>12s} {perds:2d}/{len(set(ds)):2d}")

print("\n" + "=" * 90)
chronos = [m for m in MODELS if m.startswith("chronos-bolt")]
gen = []
for m in chronos:
    F = np.array([feats(m, s)[:5] for s in SERIES], float); calerr, cov_dev, nat_gap, raw, aci = F.T
    shift_gap = raw-aci; oracle = np.minimum(raw, aci)
    r_ng = spearmanr(nat_gap, shift_gap).correlation
    if perm_p(nat_gap, shift_gap, r_ng) < 0.05 and abs(r_ng) >= 0.30: gen.append(m)
print(f"  Chronos-Bolt heads with SIGNIFICANT per-series pre-shift signal (|rho|>=.30, p<.05): {gen}")
print(f"  ==> {'gate generalizes across the ladder (>=2 heads)' if len(gen)>=2 else 'gate is ~base-only'}")
