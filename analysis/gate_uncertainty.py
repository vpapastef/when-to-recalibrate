"""Per-head gate results with permutation tests, paired bootstrap intervals and a Holm correction across heads."""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
"""Main table: per-head gate results with uncertainty.

For each head: pre-shift predictability, the regret of the three fixed policies,
the regret of the supervision-free gate (tau=0) and of the learned leave-one-
series-out threshold, and the paired uncertainty of the gate's advantage over the
best fixed policy (bootstrap CI over series, Wilcoxon signed-rank and sign test on
the per-series regret differences, Holm-corrected across heads).
"""
import numpy as np
from scipy.stats import spearmanr, wilcoxon, binomtest, rankdata
from _gate import (load, arrays, regret, per_series_regret, gate_zero, gate_loso,
                   fixed_regrets, cut_pct, PID)

B = 20000
rng = np.random.default_rng(0)
PS, SERIES, DATASET = load()
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "timesfm", "gbm_quantile", "chronos-t5-tiny"]


def perm_p(x, y, rho, n=200000):
    """Two-sided permutation p for Spearman rho. Ranks are computed once and the
    permutation distribution is built by shuffling them, so 2e5 permutations are
    affordable and the p-value is stable to the third decimal."""
    r = np.random.default_rng(12345)
    rx = rankdata(x); ry = rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
    perms = np.array([r.permutation(ry) for _ in range(n)])
    null = perms @ rx
    return float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n + 1))


def paired(per_bf, per_gate):
    """Bootstrap CI on the mean regret difference, plus paired tests on the
    series where the gate and the fixed policy actually differ."""
    d = per_bf - per_gate
    n = len(d)
    r = np.random.default_rng(20260911)
    bs = d[r.integers(0, n, size=(B, n))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    nz = d[np.abs(d) > 1e-15]
    wins = int(np.sum(nz > 0))
    w = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
    sgn = binomtest(wins, len(nz), 0.5).pvalue if len(nz) else float("nan")
    return dict(mean=float(d.mean()), lo=lo, hi=hi, ndiff=len(nz), wins=wins,
                wilcoxon=w, sign=sgn)


rows = []
for h in HEADS:
    ser, gap, raw, rec = arrays(PS, SERIES, h)
    shift_gap = raw - rec
    rho = spearmanr(gap, shift_gap).correlation
    p_rho = perm_p(gap, shift_gap, rho)
    fx, pid = fixed_regrets(PS, SERIES, h, raw, rec)
    name_bf = min(fx, key=fx.get)
    bf_cost = {"raw": raw, "ACI": rec, "PID": pid}[name_bf]
    g0 = gate_zero(gap, raw, rec)
    gl, _ = gate_loso(gap, raw, rec)
    per_bf = per_series_regret(bf_cost, raw, rec)
    rows.append(dict(head=h, n=len(ser), calerr=np.mean([PS[h][s]["NAT"]["0_NATIVE"]["cal_err"] for s in ser]),
                     pwin=float(np.mean(shift_gap > 0)), rho=rho, p_rho=p_rho, fx=fx, bf=name_bf,
                     r0=regret(g0, raw, rec), rl=regret(gl, raw, rec),
                     t0=paired(per_bf, per_series_regret(g0, raw, rec)),
                     tl=paired(per_bf, per_series_regret(gl, raw, rec))))

_ps = sorted((r["p_rho"], i) for i, r in enumerate(rows))
_run = 0.0
for _k, (_p, _i) in enumerate(_ps):
    _run = max(_run, min(1.0, (len(_ps) - _k) * _p))
    rows[_i]["p_rho_holm"] = _run

for key in ("t0", "tl"):
    ps = sorted((r[key]["wilcoxon"], i) for i, r in enumerate(rows) if np.isfinite(r[key]["wilcoxon"]))
    m = len(ps)
    run = 0.0
    for k, (p, i) in enumerate(ps):
        run = max(run, min(1.0, (m - k) * p))
        rows[i][key]["holm"] = run
    for r in rows:
        r[key].setdefault("holm", float("nan"))

print("=" * 122)
print("Per-head gate results with uncertainty (47 series; shift CRPS = mean of VIS and HID)")
print("=" * 122)
print(f"{'head':20s}{'calErr':>7s}{'%ACIw':>7s}{'rho':>7s}{'p':>7s}"
      f"{'R_raw':>8s}{'R_ACI':>8s}{'R_PID':>8s}{'R_tau0':>8s}{'cut%':>7s}"
      f"{'delta [95% CI]':>26s}{'Wilc':>7s}{'Holm':>7s}{'ndiff':>7s}")
print(f"{'':20s}{'':14s}{'(rho p, Holm-corrected across heads shown as pH)':>0s}")
for r in rows:
    t = r["t0"]
    bfv = r["fx"][r["bf"]]
    ci = "%+.5f [%+.5f,%+.5f]" % (t["mean"], t["lo"], t["hi"])
    print(f"{r['head']:20s}{r['calerr']:7.3f}{r['pwin']:7.2f}{r['rho']:+7.2f}{r['p_rho']:7.3f}"
          f"{r['fx']['raw']:8.4f}{r['fx']['ACI']:8.4f}{r['fx']['PID']:8.4f}{r['r0']:8.4f}"
          f"{cut_pct(bfv, r['r0']):7.1f}{ci:>26s}"
          f"{t['wilcoxon']:7.3f}{t['holm']:7.3f}{t['ndiff']:7d}"
          f"   pH={r['p_rho_holm']:.3f}")

print("\nSame heads, learned leave-one-series-out threshold (the submitted rule):")
print(f"{'head':20s}{'R_LOSO':>8s}{'cut%':>7s}{'delta [95% CI]':>26s}{'Wilc':>7s}{'Holm':>7s}{'ndiff':>7s}{'wins':>6s}")
for r in rows:
    t = r["tl"]
    bfv = r["fx"][r["bf"]]
    ci = "%+.5f [%+.5f,%+.5f]" % (t["mean"], t["lo"], t["hi"])
    print(f"{r['head']:20s}{r['rl']:8.4f}{cut_pct(bfv, r['rl']):7.1f}{ci:>26s}"
          f"{t['wilcoxon']:7.3f}{t['holm']:7.3f}{t['ndiff']:7d}{t['wins']:6d}")

print("\nAbsolute shift-time CRPS (mean over series), tau=0 gate:")
print(f"{'head':20s}{'raw':>10s}{'ACI':>10s}{'gate':>10s}{'oracle':>10s}{'gate-oracle':>12s}{'% of raw':>9s}")
for h in HEADS:
    ser, gap, raw, rec = arrays(PS, SERIES, h)
    g0 = gate_zero(gap, raw, rec)
    orc = np.minimum(raw, rec)
    print(f"{h:20s}{raw.mean():10.4f}{rec.mean():10.4f}{g0.mean():10.4f}{orc.mean():10.4f}"
          f"{(g0 - orc).mean():12.5f}{(g0 - orc).mean() / raw.mean() * 100:9.3f}")
