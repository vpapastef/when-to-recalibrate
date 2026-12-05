"""Interval coverage under shift, and the pooled within-head significance of the predictability correlation."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Interval coverage under gating, and within-head significance.

Reports mean coverage and absolute deviation from nominal for the raw, ACI and
gated policies per head, and the within-head correlation between the pre-shift
statistic and realised recalibration value.
"""
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = ROOT
R = json.load(open(f"{ROOT}/full_results.json"))
EX = json.load(open(f"{ROOT}/analysis/extra_heads_results.json"))
PS = dict(R["per_series"]); PS.update(EX)
SMETA = R["series_meta"]; SERIES = list(SMETA); RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base",
          "timesfm", "gbm_quantile"]
MODELS = [m for m in LADDER if m in PS]
rng = np.random.default_rng(0)

def perm_p(x, y, rho, n=5000):
    return (sum(abs(spearmanr(x, rng.permutation(y)).correlation) >= abs(rho) for _ in range(n))+1)/(n+1)

def rows(m):
    out = []
    for s in SERIES:
        nat, vis, hid = PS[m][s]["NAT"], PS[m][s]["VIS"], PS[m][s]["HID"]
        ng = nat[RAW]["crps"] - nat[ACI]["crps"]
        rc = 0.5*(vis[RAW]["crps"]+hid[RAW]["crps"]); ac = 0.5*(vis[ACI]["crps"]+hid[ACI]["crps"])
        rcov = 0.5*(vis[RAW]["cov80"]+hid[RAW]["cov80"]); acov = 0.5*(vis[ACI]["cov80"]+hid[ACI]["cov80"])
        out.append((ng, rc, ac, rcov, acov))
    return np.array(out, float)

print("=== (A) 80% interval coverage under shift (nominal 0.80) ===")
print(f"{'head':20s}{'cov_raw':>9s}{'cov_aci':>9s}{'cov_gate':>9s}{'|dev|raw':>9s}{'|dev|aci':>9s}{'|dev|gate':>10s}")
per_head_p = []
pooled_ng, pooled_sg = [], []
for m in MODELS:
    A = rows(m); ng, rc, ac, rcov, acov = A.T
    oracle = np.minimum(rc, ac); gate_arm = np.empty(len(rc)); gate_cov = np.empty(len(rc))
    for i in range(len(rc)):
        tr = [j for j in range(len(rc)) if j != i]; bt, br = 0.0, np.inf
        for tau in np.r_[-np.inf, np.sort(ng[tr]), np.inf]:
            r = np.mean((np.where(ng[tr] > tau, ac[tr], rc[tr]) - oracle[tr]) / rc[tr])
            if r < br: br, bt = r, tau
        pick_aci = ng[i] > bt
        gate_cov[i] = acov[i] if pick_aci else rcov[i]
    dev = lambda c: np.mean(np.abs(c - 0.80))
    print(f"{m:20s}{rcov.mean():9.3f}{acov.mean():9.3f}{gate_cov.mean():9.3f}"
          f"{dev(rcov):9.3f}{dev(acov):9.3f}{dev(gate_cov):10.3f}")
    sg = rc - ac
    r_ng = spearmanr(ng, sg).correlation; per_head_p.append(perm_p(ng, sg, r_ng))
    ngz = (ng - ng.mean())/(ng.std()+1e-9); sgz = (sg - sg.mean())/(sg.std()+1e-9)
    pooled_ng += list(ngz); pooled_sg += list(sgz)

print("\n=== (B) pooled within-head significance (blunts the n=6 across-head weakness) ===")
pn, ps = np.array(pooled_ng), np.array(pooled_sg)
rp = spearmanr(pn, ps).correlation
print(f"pooled within-head Spearman(natgap, shift-gap), head-standardized: rho={rp:+.3f}  "
      f"(n={len(pn)} series-head pairs)  perm-p={perm_p(pn, ps, rp):.4f}")
chi2 = -2*np.sum(np.log(np.clip(per_head_p, 1e-8, 1)))
from scipy.stats import chi2 as chi2dist
fp = 1 - chi2dist.cdf(chi2, df=2*len(per_head_p))
print(f"Fisher's combined test over {len(per_head_p)} per-head permutation p-values: "
      f"chi2={chi2:.1f}, df={2*len(per_head_p)}, combined p={fp:.2e}")
