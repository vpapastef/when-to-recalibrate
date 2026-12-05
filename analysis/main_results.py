"""The headline per-head results: predictability of the shift-time outcome and the regret cut from gating."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Main tables for the manuscript.

Matched-protocol heads (context 384) from full_results.json and
extra_heads_results.json; the context-128 T5 head is reported separately.
Regret is measured against the per-series oracle min(raw, ACI), and always-ACI
and always-PID are included as fixed-policy comparators.
"""
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = ROOT
R = json.load(open(f"{ROOT}/full_results.json"))
EX = json.load(open(f"{ROOT}/analysis/extra_heads_results.json"))
PS = dict(R["per_series"]); PS.update(EX)
SMETA = R["series_meta"]; SERIES = list(SMETA)
RAW, ACI, PID = "0_NATIVE", "2_ONLINE_ACI", "3_PID"
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base",
          "timesfm", "gbm_quantile"]
MODELS = [m for m in LADDER if m in PS]
rng = np.random.default_rng(0)

def has_pid(m):
    return all(PID in PS[m][s]["NAT"] for s in SERIES)

def feats(m, s):
    nat, vis, hid = PS[m][s]["NAT"], PS[m][s]["VIS"], PS[m][s]["HID"]
    rs = 0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]); as_ = 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"])
    pd = 0.5*(vis.get(PID, vis[ACI])["crps"]+hid.get(PID, hid[ACI])["crps"]) if PID in vis else np.nan
    return (nat[RAW]["cal_err"], nat[RAW]["crps"]-nat[ACI]["crps"], rs, as_, pd)

def perm_p(x, y, rho, n=5000):
    return (sum(abs(spearmanr(x, rng.permutation(y)).correlation) >= abs(rho) for _ in range(n))+1)/(n+1)

def loo_gate(nat_gap, raw, aci):
    oracle = np.minimum(raw, aci); gate = np.empty(len(raw))
    for i in range(len(raw)):
        tr = [j for j in range(len(raw)) if j != i]
        bt, br = 0.0, np.inf
        for tau in np.r_[-np.inf, np.sort(nat_gap[tr]), np.inf]:
            r = np.mean((np.where(nat_gap[tr] > tau, aci[tr], raw[tr]) - oracle[tr]) / raw[tr])
            if r < br: br, bt = r, tau
        gate[i] = aci[i] if nat_gap[i] > bt else raw[i]
    return gate, oracle

rows = []
print(f"{'head':20s}{'nCal':>6s}{'%ACIw':>6s}{'HET':>5s}{'rNATg':>7s}{'p':>6s}"
      f"{'regRAW':>8s}{'regACI':>8s}{'regPID':>8s}{'regGATE':>8s}{'cut%':>6s}{'best':>6s}")
for m in MODELS:
    F = np.array([feats(m, s) for s in SERIES], float)
    calerr, nat_gap, raw, aci, pid = F.T
    shift_gap = raw - aci; pwin = float(np.mean(shift_gap > 0)); het = min(pwin, 1-pwin)
    r_ng = spearmanr(nat_gap, shift_gap).correlation; p_ng = perm_p(nat_gap, shift_gap, r_ng)
    gate, oracle = loo_gate(nat_gap, raw, aci)
    reg = lambda c: float(np.nanmean((c - oracle) / raw))
    rr, ra, rp, rg = reg(raw), reg(aci), (reg(pid) if has_pid(m) else float('nan')), reg(gate)
    fixed = [x for x in [rr, ra, rp] if not np.isnan(x)]
    cut = (min(fixed) - rg) / max(min(fixed), 1e-9) * 100
    best = rg < min(fixed) - 1e-5
    rows.append(dict(m=m, ncal=calerr.mean(), pwin=pwin, het=het, r_ng=r_ng, p_ng=p_ng,
                     rr=rr, ra=ra, rp=rp, rg=rg, cut=cut, best=best))
    print(f"{m:20s}{calerr.mean():6.3f}{pwin:6.2f}{het:5.2f}{r_ng:+7.2f}{p_ng:6.3f}"
          f"{rr:8.4f}{ra:8.4f}{rp:8.4f}{rg:8.4f}{cut:6.1f}{str(best):>6s}")

het = np.array([r["het"] for r in rows]); gain = np.array([max(r["cut"], 0.0) for r in rows])
rabs = np.array([abs(r["r_ng"]) for r in rows])
print(f"\nAcross-head (n={len(rows)}): rho(gate-cut, |rNATgap|)={spearmanr(rabs,gain).correlation:+.2f}  "
      f"rho(gate-cut, HET)={spearmanr(het,gain).correlation:+.2f}")

T5 = json.load(open(f"{ROOT}/analysis/t5_ctx128_results.json"))["chronos-t5-tiny"]
ser = [s for s in SERIES if s in T5]
def t5feats(s):
    nat, vis, hid = T5[s]["NAT"], T5[s]["VIS"], T5[s]["HID"]
    return (nat[RAW]["cal_err"], nat[RAW]["crps"]-nat[ACI]["crps"],
            0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]), 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"]))
Ft = np.array([t5feats(s) for s in ser], float); ce, ng, rw, ac = Ft.T
sg = rw - ac; g, orc = loo_gate(ng, rw, ac)
reg = lambda c: float(np.mean((c-orc)/rw)); rr, ra, rgg = reg(rw), reg(ac), reg(g)
r_ng = spearmanr(ng, sg).correlation
print(f"\nT5-tiny@ctx128 ({len(ser)} series): calErr {ce.mean():.3f}  %ACIwin {np.mean(sg>0):.2f}  "
      f"rNATgap {r_ng:+.3f} [p {perm_p(ng,sg,r_ng):.3f}]  regRAW {rr:.4f} regACI {ra:.4f} "
      f"regGATE {rgg:.4f}  cut {(min(rr,ra)-rgg)/min(rr,ra)*100:.1f}%")

ds = {}
for s in SERIES:
    d = SMETA[s].get("dataset", s) if isinstance(SMETA[s], dict) else s
    ds[d] = ds.get(d, 0) + 1
print(f"\nInventory: {len(SERIES)} series across {len(ds)} datasets: "
      + ", ".join(f"{k}({v})" for k, v in sorted(ds.items())))
