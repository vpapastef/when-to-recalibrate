#!/usr/bin/env python3
"""Tests whether any summary from the over-adaptation probe separates the (head, learning rate) cells where gating reduces regret from those where it does not."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _gate import load, regret, gate_zero, cut_pct, RAW, ACI, PID, SHIFT

probe = json.load(open(os.path.join(HERE, "overadaptation_probe.json")))
exp = json.load(open(os.path.join(HERE, "expanded_results.json")))
_, SERIES47, _ = load()
S47 = set(SERIES47)

STATS = ["clip_frac", "ac1", "excursion", "max_excursion", "abs_step", "sd", "reversal"]
cells = []
for head in sorted(probe):
    for g in sorted(probe[head], key=float):
        d = exp.get(head, {}).get(g, {}).get("0", {})
        names = [n for n in sorted(d) if n in S47 and "NAT" in d[n]
                 and all(r in d[n] for r in SHIFT)]
        if len(names) < 40:
            continue
        gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in names])
        raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in names])
        rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in names])
        pid = np.array([np.mean([d[n][r][PID]["crps"] for r in SHIFT]) for n in names])
        bf = min(regret(raw, raw, rec), regret(rec, raw, rec), regret(pid, raw, rec))
        r0 = regret(gate_zero(gap, raw, rec), raw, rec)
        cut = None if bf < 1e-6 else cut_pct(bf, r0)
        pv = probe[head][g]
        st = {k: float(np.mean([v[k] for v in pv.values() if k in v])) for k in STATS}
        cells.append(dict(head=head, gamma=float(g), cut=cut, n=len(names), **st))

print(f"{'head':20s}{'gamma':>7s}{'cut%':>9s}" + "".join(f"{k:>12s}" for k in STATS))
for c in cells:
    cut = "  n/a" if c["cut"] is None else f"{c['cut']:8.1f}"
    print(f"{c['head']:20s}{c['gamma']:7.2f}{cut:>9s}" +
          "".join(f"{c[k]:12.4f}" for k in STATS))

scored = [c for c in cells if c["cut"] is not None]
pays = [c for c in scored if c["cut"] > 0]
fails = [c for c in scored if c["cut"] <= 0]
print(f"\ncells: {len(scored)}  gating pays in {len(pays)}, fails in {len(fails)}")

print("\nseparation test: is there one threshold, across heads, with every failing")
print("cell on one side and every working cell on the other?")
for k in STATS:
    lo_fail = min(c[k] for c in fails); hi_pay = max(c[k] for c in pays)
    hi_fail = max(c[k] for c in fails); lo_pay = min(c[k] for c in pays)
    tol = 1e-6 * max(abs(lo_fail), abs(hi_pay), 1e-9)
    if lo_fail > hi_pay + tol:
        verdict = f"SEPARATES (every failing cell > {hi_pay:.4f} >= every working cell)"
    elif hi_fail + tol < lo_pay:
        verdict = f"SEPARATES inverted (every failing cell < {lo_pay:.4f})"
    else:
        overlap = sum(1 for c in pays if c[k] >= lo_fail)
        verdict = f"overlaps ({overlap} working cell(s) at or above the lowest failing cell)"
    print(f"  {k:14s} fails [{lo_fail:.4f}, {hi_fail:.4f}]  pays [{lo_pay:.4f}, {hi_pay:.4f}]  -> {verdict}")
