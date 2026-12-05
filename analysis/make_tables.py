#!/usr/bin/env python3
"""Emits the manuscript's predictability and payoff tables as LaTeX, computed from the cached per-series results."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon, binomtest, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _gate import (load, arrays, regret, per_series_regret, gate_zero,
                   fixed_regrets, cut_pct, RAW, ACI, PID, SHIFT)

EXPANDED = os.path.join(HERE, "expanded_results.json")
MULTISEED = os.path.join(HERE, "multiseed_results.json")
DISPLAY = [("chronos-bolt-tiny", "Chronos-Bolt-tiny"),
           ("chronos-bolt-mini", "Chronos-Bolt-mini"),
           ("chronos-bolt-small", "Chronos-Bolt-small"),
           ("chronos-bolt-base", "Chronos-Bolt-base"),
           ("timesfm", "TimesFM-2.5"),
           ("gbm_quantile", "gbm (non-FM)"),
           ("chronos-t5-tiny", "Chronos-T5-tiny$^{*}$")]


def perm_p(x, y, rho, n=200000, seed=12345):
    r = np.random.default_rng(seed)
    rx = rankdata(x); ry = rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
    return float((np.sum(np.abs(np.array([r.permutation(ry) for _ in range(n)]) @ rx)
                         >= abs(rho)) + 1) / (n + 1))


def holm(ps):
    ok = [(p, i) for i, p in enumerate(ps) if p == p]
    out = [float("nan")] * len(ps); run = 0.0
    for k, (p, i) in enumerate(sorted(ok)):
        run = max(run, min(1.0, (len(ok) - k) * p)); out[i] = run
    return out


def paired(per_bf, per_gate, seed=20260911, B=20000):
    d = per_bf - per_gate
    r = np.random.default_rng(seed)
    bs = d[r.integers(0, len(d), size=(B, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    nz = d[np.abs(d) > 1e-15]
    w = wilcoxon(nz).pvalue if len(nz) >= 6 else float("nan")
    return d.mean(), lo, hi, w, len(nz), int(np.sum(nz > 0))


def cell(gap, raw, rec, pid):
    rho = spearmanr(gap, raw - rec).correlation
    p = perm_p(gap, raw - rec, rho)
    fx = {"raw": regret(raw, raw, rec), "ACI": regret(rec, raw, rec)}
    if pid is not None:
        fx["PID"] = regret(pid, raw, rec)
    nb = min(fx, key=fx.get); bf = fx[nb]
    cost = {"raw": raw, "ACI": rec, "PID": pid}[nb]
    g0 = gate_zero(gap, raw, rec); r0 = regret(g0, raw, rec)
    st = paired(per_series_regret(cost, raw, rec), per_series_regret(g0, raw, rec))
    return dict(n=len(raw), rho=rho, p=p, R=r0,
                cut=(None if bf < 1e-6 else cut_pct(bf, r0)), st=st)


def fmt_p(p, ph):
    s = "$<$.001" if p < 1e-3 else f"{p:.3f}".lstrip("0")
    h = "$<$.001" if ph < 1e-3 else f"{ph:.3f}".lstrip("0")
    return s, h


def main():
    PS, SERIES, _ = load()
    left, right = {}, {}
    for key, _ in DISPLAY:
        ser, gap, raw, rec = arrays(PS, SERIES, key)
        _, pid = fixed_regrets(PS, SERIES, key, raw, rec)
        left[key] = cell(gap, raw, rec, pid)

    if os.path.exists(EXPANDED):
        st = json.load(open(EXPANDED))
        for key, _ in DISPLAY:
            d = st.get(key, {}).get("0.03", {}).get("0", {})
            names = [n for n in sorted(d) if "NAT" in d[n] and all(r in d[n] for r in SHIFT)]
            if len(names) < 100:
                continue
            gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in names])
            raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in names])
            rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in names])
            pid = np.array([np.mean([d[n][r][PID]["crps"] for r in SHIFT]) for n in names])
            right[key] = cell(gap, raw, rec, pid)

    for block in (left, right):
        keys = [k for k, _ in DISPLAY if k in block]
        for k, ph in zip(keys, holm([block[k]["p"] for k in keys])):
            block[k]["ph"] = ph

    def prow(key, disp, fields):
        cells = []
        for block in (left, right):
            c = block.get(key)
            if c is None:
                cells += ["--"] * len(fields); continue
            p, ph = fmt_p(c["p"], c["ph"])
            m, lo, hi, w, nz, wins = c["st"]
            vals = {"rho": f"${c['rho']:+.2f}$", "p": p, "ph": ph,
                    "cut": ("n/a" if c["cut"] is None else f"${c['cut']:.1f}$"),
                    "ci": f"${m:+.4f}$ [${lo:+.4f}$, ${hi:+.4f}$]",
                    "win": (f"${wins}/{nz}$" if nz else "--"),
                    "w": ("$<$.001" if w == w and w < 1e-3 else (f"{w:.2f}".lstrip("0") if w == w else "--"))}
            cells += [vals[f] for f in fields]
        return f"{disp} & " + " & ".join(cells) + r" \\"

    print("% ---- Table A: predictability ----")
    print(r"\begin{tabular}{lcc|cc}")
    print(r"\toprule")
    print(r" & \multicolumn{2}{c|}{$47$ series} & \multicolumn{2}{c}{$159$ series} \\")
    print(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    print(r"head & $\rho(\natgap)$ & $p_{\text{H}}$ & $\rho(\natgap)$ & $p_{\text{H}}$ \\")
    print(r"\midrule")
    for key, disp in DISPLAY:
        print(prow(key, disp, ["rho", "ph"]))
    print(r"\bottomrule")
    print(r"\end{tabular}")

    print()
    print("% ---- Table B: gate payoff ----")
    print(r"\begin{tabular}{lccc|ccc}")
    print(r"\toprule")
    print(r" & \multicolumn{3}{c|}{$47$ series} & \multicolumn{3}{c}{$159$ series} \\")
    print(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}")
    print(r"head & cut\% & $\Delta$ [95\% CI] & wins & cut\% & $\Delta$ [95\% CI] & wins \\")
    print(r"\midrule")
    for key, disp in DISPLAY:
        print(prow(key, disp, ["cut", "ci", "win"]))
    print(r"\bottomrule")
    print(r"\end{tabular}")

    if os.path.exists(MULTISEED):
        ms = json.load(open(MULTISEED))
        seeds = sorted({sd for h in ms for g in ms[h] for sd in ms[h][g]}, key=int)
        print()
        print("% ---- Table C: shift-realization stability ----")
        print(r"\begin{tabular}{l" + "cc" * (len(seeds) + 1) + "}")
        print(r"\toprule")
        hdr = [r"\multicolumn{2}{c}{realization " + sd + "}" for sd in ["0"] + seeds]
        print(" & " + " & ".join(hdr) + r" \\")
        print(r"head & $\rho$ & cut\% " + "& $\\rho$ & cut\\% " * len(seeds) + r"\\")
        print(r"\midrule")
        for key, disp in DISPLAY:
            c0 = left.get(key)
            if c0 is None or key not in ms:
                continue
            cells = [f"${c0['rho']:+.2f}$",
                     ("n/a" if c0["cut"] is None else f"${c0['cut']:.1f}$")]
            for sd in seeds:
                d = ms[key].get("0.03", {}).get(sd, {})
                names = [n for n in sorted(d) if "NAT" in d[n] and all(r in d[n] for r in SHIFT)]
                if len(names) < 40:
                    cells += ["--", "--"]; continue
                gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in names])
                raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in names])
                rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in names])
                pid = np.array([np.mean([d[n][r][PID]["crps"] for r in SHIFT]) for n in names])
                c = cell(gap, raw, rec, pid)
                cells += [f"${c['rho']:+.2f}$",
                          ("n/a" if c["cut"] is None else f"${c['cut']:.1f}$")]
            print(f"{disp} & " + " & ".join(cells) + r" \\")
        print(r"\bottomrule")
        print(r"\end{tabular}")

    sys.stderr.write("\nsanity (not part of the table):\n")
    for key, disp in DISPLAY:
        for nm, block in (("47", left), ("159", right)):
            c = block.get(key)
            if c:
                m, lo, hi, w, nz, wins = c["st"]
                sys.stderr.write(f"  {disp:22s} n={c['n']:3d} ({nm:>3s})  rho={c['rho']:+.2f} "
                                 f"p={c['p']:.4f} pH={c['ph']:.4f} R_gate={c['R']:.4f} "
                                 f"wilcoxon={w:.3f} wins={wins}/{nz}\n")


if __name__ == "__main__":
    main()
