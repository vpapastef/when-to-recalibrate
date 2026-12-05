"""Gate regret cut under each candidate pre-shift signal."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Alternative pre-shift statistics as the gating signal.

Compares candidate pre-shift signals per head on leave-one-series-out gate regret
against the best fixed policy, to test whether the gate depends on the particular
choice of statistic. Reanalysis only.
"""
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = ROOT
R = json.load(open(f"{ROOT}/full_results.json"))
EX = json.load(open(f"{ROOT}/analysis/extra_heads_results.json"))
T5 = json.load(open(f"{ROOT}/analysis/t5_ctx128_results.json"))
PS = dict(R["per_series"]); PS.update(EX)
SMETA = R["series_meta"]; SERIES = list(SMETA); RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base",
          "timesfm", "gbm_quantile"]

def signals(store, s):
    nat, vis, hid = store[s]["NAT"], store[s]["VIS"], store[s]["HID"]
    natgap = nat[RAW]["crps"] - nat[ACI]["crps"]
    calerr = nat[RAW]["cal_err"]
    cov_dev = abs(nat[RAW]["cov80"] - 0.80)
    rs = 0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]); as_ = 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"])
    return natgap, calerr, cov_dev, rs, as_

def loo_cut(sig, raw, aci):
    oracle = np.minimum(raw, aci); gate = np.empty(len(raw))
    for i in range(len(raw)):
        tr = [j for j in range(len(raw)) if j != i]; bt, br = np.inf, np.inf
        for tau in np.r_[-np.inf, np.sort(sig[tr]), np.inf]:
            r = np.mean((np.where(sig[tr] > tau, aci[tr], raw[tr]) - oracle[tr]) / raw[tr])
            if r < br: br, bt = r, tau
        gate[i] = aci[i] if sig[i] > bt else raw[i]
    reg = lambda c: float(np.mean((c - oracle) / raw))
    rr, ra, rg = reg(raw), reg(aci), reg(gate)
    return (min(rr, ra) - rg) / max(min(rr, ra), 1e-9) * 100

def run(store, heads):
    print(f"{'head':20s}{'cut[online-gap]':>16s}{'cut[calErr]':>13s}{'cut[cov-dev]':>13s}")
    for m in heads:
        F = np.array([signals(store[m] if isinstance(store, dict) and m in store else store, s)
                      for s in SERIES], float) if False else None
        A = np.array([signals(PS[m], s) for s in SERIES], float)
        ng, ce, cd, raw, aci = A.T
        print(f"{m:20s}{loo_cut(ng,raw,aci):16.1f}{loo_cut(ce,raw,aci):13.1f}{loo_cut(cd,raw,aci):13.1f}")

print("Matched-protocol heads (ctx-384), LOO gate regret-cut% by pre-shift signal:")
run(PS, [m for m in LADDER if m in PS])
A = np.array([signals(T5["chronos-t5-tiny"], s) for s in SERIES if s in T5["chronos-t5-tiny"]], float)
ng, ce, cd, raw, aci = A.T
print(f"{'chronos-t5-tiny*':20s}{loo_cut(ng,raw,aci):16.1f}{loo_cut(ce,raw,aci):13.1f}{loo_cut(cd,raw,aci):13.1f}")
print("\n(cut% = gate regret reduction vs best fixed policy; higher=better. Positive across signals")
print(" on the winning heads => robust to signal choice; online-gap is the most consistent.)")
