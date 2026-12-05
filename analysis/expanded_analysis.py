#!/usr/bin/env python3
"""Per-head results on the expanded run: predictability, regret, paired tests, and sensitivity to the ACI learning rate and to the shift realization."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon, binomtest, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from _gate import RAW, ACI, PID, SHIFT, regret, per_series_regret, gate_zero, cut_pct

EXP = os.path.join(HERE, "expanded_results.json")
MS = os.path.join(HERE, "multiseed_results.json")
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "gbm_quantile"]


def arrays(store, head, gamma, seed):
    """Pre-shift gap, shift-time raw and recalibrated CRPS, for one cell."""
    d = store.get(head, {}).get(str(gamma), {}).get(str(seed), {})
    names = sorted(d)
    keep = [n for n in names if "NAT" in d[n] and all(r in d[n] for r in SHIFT)]
    gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in keep])
    raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in keep])
    rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in keep])
    pid = np.array([np.mean([d[n][r][PID]["crps"] for r in SHIFT]) for n in keep])
    return keep, gap, raw, rec, pid


def perm_p(x, y, rho, n=200000, seed=12345):
    r = np.random.default_rng(seed)
    rx = rankdata(x); ry = rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
    null = np.array([r.permutation(ry) for _ in range(n)]) @ rx
    return float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n + 1))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out = [float("nan")] * len(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def paired(per_bf, per_gate, seed=20260911, B=20000):
    d = per_bf - per_gate
    r = np.random.default_rng(seed)
    bs = d[r.integers(0, len(d), size=(B, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    nz = d[np.abs(d) > 1e-15]
    w = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
    sg = binomtest(int(np.sum(nz > 0)), len(nz), 0.5).pvalue if len(nz) else float("nan")
    return d.mean(), lo, hi, w, sg, len(nz), int(np.sum(nz > 0))


def report(store, gamma, seed, title):
    print("\n" + "=" * 118)
    print(f"{title}   (gamma={gamma}, seed={seed})")
    print("=" * 118)
    print(f"{'head':20s}{'n':>5s}{'rho':>7s}{'p':>8s}{'pHolm':>8s}{'R_raw':>9s}{'R_ACI':>9s}"
          f"{'R_gate':>9s}{'cut%':>8s}{'delta [95% CI]':>26s}{'Wilc':>7s}{'n/wins':>9s}")
    rows, ps = [], []
    for h in HEADS:
        keep, gap, raw, rec, pid = arrays(store, h, gamma, seed)
        if len(keep) < 10:
            continue
        rho = spearmanr(gap, raw - rec).correlation
        p = perm_p(gap, raw - rec, rho)
        g0 = gate_zero(gap, raw, rec)
        fx = {"raw": regret(raw, raw, rec), "ACI": regret(rec, raw, rec), "PID": regret(pid, raw, rec)}
        nb = min(fx, key=fx.get); bf = fx[nb]
        bf_cost = {"raw": raw, "ACI": rec, "PID": pid}[nb]
        r0 = regret(g0, raw, rec)
        st = paired(per_series_regret(bf_cost, raw, rec), per_series_regret(g0, raw, rec))
        rows.append((h, len(keep), rho, p, fx, r0, bf, st)); ps.append(p)
    for (h, n, rho, p, fx, r0, bf, st), ph in zip(rows, holm(ps)):
        cut = "   n/a" if bf < 1e-6 else f"{cut_pct(bf, r0):7.1f}"
        ci = "%+.5f [%+.5f,%+.5f]" % (st[0], st[1], st[2])
        print(f"{h:20s}{n:5d}{rho:+7.2f}{p:8.4f}{ph:8.4f}{fx['raw']:9.4f}{fx['ACI']:9.4f}"
              f"{r0:9.4f}{cut:>8s}{ci:>26s}{st[3]:7.3f}{f'{st[5]}/{st[6]}':>9s}")
    return rows


if os.path.exists(EXP):
    store = json.load(open(EXP))
    gammas = sorted({g for h in store for g in store[h]}, key=float)
    report(store, 0.03, 0, "EXPANDED SERIES SET")
    print("\n" + "=" * 118)
    print("ACI LEARNING-RATE SENSITIVITY: gate regret cut (%) and rho, per gamma")
    print("=" * 118)
    print(f"{'head':20s}" + "".join(f"{'g=' + g:>14s}" for g in gammas))
    for h in HEADS:
        cells = []
        for g in gammas:
            keep, gap, raw, rec, pid = arrays(store, h, g, 0)
            if len(keep) < 10:
                cells.append("      --"); continue
            rho = spearmanr(gap, raw - rec).correlation
            r0 = regret(gate_zero(gap, raw, rec), raw, rec)
            bf = min(regret(raw, raw, rec), regret(rec, raw, rec), regret(pid, raw, rec))
            c = "n/a" if bf < 1e-6 else f"{cut_pct(bf, r0):.0f}%"
            cells.append(f"{rho:+.2f}/{c:>5s}")
        print(f"{h:20s}" + "".join(f"{c:>14s}" for c in cells))
    print("  (cell = rho / gate regret cut against the best fixed policy)")
else:
    print(f"no expanded results yet at {EXP}")

if os.path.exists(MS):
    ms = json.load(open(MS))
    print("\n" + "=" * 118)
    print("SHIFT-REALIZATION STABILITY (original 47 series, gamma=0.03)")
    print("=" * 118)
    seeds = sorted({s for h in ms for g in ms[h] for s in ms[h][g]}, key=int)
    print(f"{'head':20s}" + "".join(f"{'seed ' + s:>16s}" for s in seeds))
    for h in HEADS:
        cells = []
        for s in seeds:
            keep, gap, raw, rec, pid = arrays(ms, h, 0.03, s)
            if len(keep) < 10:
                cells.append("        --"); continue
            rho = spearmanr(gap, raw - rec).correlation
            r0 = regret(gate_zero(gap, raw, rec), raw, rec)
            bf = min(regret(raw, raw, rec), regret(rec, raw, rec), regret(pid, raw, rec))
            c = "n/a" if bf < 1e-6 else f"{cut_pct(bf, r0):.0f}%"
            cells.append(f"{rho:+.2f}/{c:>5s}")
        print(f"{h:20s}" + "".join(f"{c:>16s}" for c in cells))
    print("  (cell = rho / gate regret cut; seed 0 is the realization used in the main study)")
