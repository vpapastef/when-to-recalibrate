"""Applies the supervision-free gate under three different recalibrators."""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
"""Does the gate depend on ACI, or on the idea?

The same supervision-free rule (recalibrate iff the pre-shift gap is positive)
is applied with the gap and the action space defined by three different
recalibrators: ACI, Conformal-PID, and an offline isotonic recalibration.
Per-series paired tests against the best fixed policy, Holm-corrected across
heads within each recalibrator.
"""
import numpy as np
from scipy.stats import spearmanr, wilcoxon, binomtest
from _gate import (load, arrays, regret, per_series_regret, gate_zero,
                   cut_pct, ACI, PID, ISO)

rng = np.random.default_rng(0)
B = 20000
PS, SERIES, DATASET = load()
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "timesfm", "gbm_quantile", "chronos-t5-tiny"]
ARMS = [(ACI, "ACI"), (PID, "PID"), (ISO, "isotonic")]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: (np.isnan(ps[i]), ps[i]))
    out = [float("nan")] * len(ps)
    m = sum(not np.isnan(p) for p in ps)
    run = 0.0
    k = 0
    for i in order:
        if np.isnan(ps[i]):
            continue
        run = max(run, min(1.0, (m - k) * ps[i]))
        out[i] = run
        k += 1
    return out


print("=" * 108)
print("The supervision-free gate under three recalibrators")
print("=" * 108)
for arm, nm in ARMS:
    rows = []
    for h in HEADS:
        if arm not in PS[h][[s for s in SERIES if s in PS[h]][0]]["NAT"]:
            continue
        ser, gap, raw, rec = arrays(PS, SERIES, h, arm=arm)
        rho = spearmanr(gap, raw - rec).correlation
        g0 = gate_zero(gap, raw, rec)
        r_raw, r_rec, r_g = regret(raw, raw, rec), regret(rec, raw, rec), regret(g0, raw, rec)
        bf_cost = raw if r_raw <= r_rec else rec
        bf_name = "raw" if r_raw <= r_rec else nm
        d = per_series_regret(bf_cost, raw, rec) - per_series_regret(g0, raw, rec)
        nz = d[np.abs(d) > 1e-15]
        bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        w = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
        sg = binomtest(int(np.sum(nz > 0)), len(nz), 0.5).pvalue if len(nz) else float("nan")
        rows.append(dict(h=h, rho=rho, r_raw=r_raw, r_rec=r_rec, r_g=r_g, bf=min(r_raw, r_rec),
                         bfn=bf_name, mean=d.mean(), lo=lo, hi=hi, w=w, sg=sg,
                         nz=len(nz), wins=int(np.sum(nz > 0))))
    for r, hv in zip(rows, holm([r["w"] for r in rows])):
        r["holm"] = hv
    print(f"\n  gate over {{raw, {nm}}}")
    print(f"  {'head':20s}{'rho':>7s}{'R_raw':>8s}{'R_' + nm:>9s}{'R_gate':>8s}{'cut%':>7s}"
          f"{'delta [95% CI]':>26s}{'Wilc':>7s}{'Holm':>7s}{'sign':>7s}{'n/wins':>9s}")
    for r in rows:
        ci = "%+.5f [%+.5f,%+.5f]" % (r["mean"], r["lo"], r["hi"])
        cut = "   n/a" if r["bf"] < 1e-6 else f"{cut_pct(r['bf'], r['r_g']):6.1f}"
        print(f"  {r['h']:20s}{r['rho']:+7.2f}{r['r_raw']:8.4f}{r['r_rec']:9.4f}{r['r_g']:8.4f}"
              f"{cut:>7s}{ci:>26s}{r['w']:7.3f}{r['holm']:7.3f}{r['sg']:7.3f}"
              f"{str(r['nz']) + '/' + str(r['wins']):>9s}")
