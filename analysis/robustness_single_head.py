"""Compares alternative pre-shift statistics within a single head."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Leave-one-series-out gate and per-dataset breakdown.

Evaluates the gate with a leave-one-series-out threshold, compares alternative
pre-shift statistics as the gating signal, and reports per-dataset results.
Reanalysis of full_results.json only.
"""
import json
import numpy as np
from scipy.stats import spearmanr

R = json.load(open(f"{ROOT}/full_results.json"))
PS = R["per_series"]; MODELS = R["config"]["models"]; SERIES = list(R["series_meta"].keys())
SMETA = R.get("series_meta", {}); RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
rng = np.random.default_rng(0)

def dataset_of(s):
    m = SMETA.get(s, {})
    if isinstance(m, dict):
        for k in ("dataset", "source", "ds", "group"):
            if k in m: return str(m[k])
    for d in ("|", "/", "::", "__", "#"):
        if d in s: return s.split(d)[0]
    return "".join(c for c in s if not c.isdigit()).rstrip("_-. ")

def feats(m, s):
    nat, vis, hid = PS[m][s]["NAT"], PS[m][s]["VIS"], PS[m][s]["HID"]
    rs = 0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]); as_ = 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"])
    return dict(calerr=nat[RAW]["cal_err"], cov_dev=abs(nat[RAW]["cov80"]-0.80),
                nat_gap=nat[RAW]["crps"]-nat[ACI]["crps"], raw=rs, aci=as_, ds=dataset_of(s))

def perm_p(x, y, rho, n=5000):
    c = sum(abs(spearmanr(x, rng.permutation(y)).correlation) >= abs(rho) for _ in range(n))
    return (c+1)/(n+1)

for m in MODELS:
    F = [feats(m, s) for s in SERIES]
    calerr = np.array([f["calerr"] for f in F]); cov_dev = np.array([f["cov_dev"] for f in F])
    nat_gap = np.array([f["nat_gap"] for f in F]); raw = np.array([f["raw"] for f in F])
    aci = np.array([f["aci"] for f in F]); ds = np.array([f["ds"] for f in F])
    shift_gap = raw - aci; oracle = np.minimum(raw, aci)
    print(f"\n=== {m}  (n={len(F)}, {len(set(ds))} datasets, ACI-wins={np.mean(shift_gap>0):.2f}) ===")
    for name, x in [("calErr", calerr), ("cov80_dev", cov_dev), ("NAT_gap", nat_gap)]:
        rho = spearmanr(x, shift_gap).correlation
        print(f"  rho({name:9s}, shift_gap) = {rho:+.3f}   perm-p={perm_p(x, shift_gap, rho):.3f}")
    def regret(c): return float(np.mean((c - oracle)/raw))
    gate = np.empty(len(F))
    for i in range(len(F)):
        tr = [j for j in range(len(F)) if j != i]
        taus = np.r_[-np.inf, np.sort(nat_gap[tr]), np.inf]
        best_tau, best_r = 0.0, np.inf
        for tau in taus:
            c = np.where(nat_gap[tr] > tau, aci[tr], raw[tr])
            r = np.mean((c - oracle[tr])/raw[tr])
            if r < best_r: best_r, best_tau = r, tau
        gate[i] = aci[i] if nat_gap[i] > best_tau else raw[i]
    print(f"  LOO regret: always-raw={regret(raw):.4f}  always-ACI={regret(aci):.4f}  "
          f"GATE(LOO-tau)={regret(gate):.4f}  gate<both={regret(gate)<min(regret(raw),regret(aci))-1e-5}")
    per_ds_gate_best = []
    for d in sorted(set(ds)):
        idx = ds == d
        rr, ra, rg = np.mean((raw[idx]-oracle[idx])/raw[idx]), np.mean((aci[idx]-oracle[idx])/raw[idx]), np.mean((gate[idx]-oracle[idx])/raw[idx])
        per_ds_gate_best.append(rg <= min(rr, ra)+1e-9)
    print(f"  per-dataset: gate <= both fixed on {sum(per_ds_gate_best)}/{len(per_ds_gate_best)} datasets")
