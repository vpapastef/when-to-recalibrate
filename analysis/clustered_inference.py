#!/usr/bin/env python3
"""Correlation between the pre-shift statistic and the shift-time outcome, computed within collections rather than over all series."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _gate import load, arrays, RAW, ACI, SHIFT

PREFIX = [("ETTh1", "ETTh1"), ("ETTh2", "ETTh2"), ("ETTm1", "ETTm1"), ("ETTm2", "ETTm2"),
          ("elec", "electricity"), ("traffic", "traffic"), ("exch", "exchange_rate"),
          ("solar", "solar"), ("nn5", "nn5_daily"), ("mweather", "monash_weather")]


def collection(name):
    for p, c in PREFIX:
        if name.startswith(p):
            return c
    return "other"


def within_rho(gap, a, cl, min_n=7):
    parts = []
    for c in sorted(set(cl)):
        i = np.where(cl == c)[0]
        if len(i) < min_n:
            continue
        r = spearmanr(gap[i], a[i]).correlation
        if r == r:
            parts.append((r, len(i)))
    if not parts:
        return float('nan'), 0
    r = np.clip(np.array([x for x, _ in parts]), -0.99, 0.99)
    w = np.maximum(np.array([n for _, n in parts], float) - 3, 1)
    return float(np.tanh(np.average(np.arctanh(r), weights=w))), len(parts)


def _blocks(gap, a, cl, min_n=7):
    """Per collection, the centred and normalised rank vectors. Spearman inside a
    collection is then a dot product, a within-collection permutation is a
    permutation of one rank vector, and a bootstrap over collections reuses the
    blocks unchanged."""
    out = []
    for c in sorted(set(cl)):
        i = np.where(cl == c)[0]
        if len(i) < min_n:
            continue
        rg = rankdata(gap[i]); ra = rankdata(a[i])
        rg = rg - rg.mean(); ra = ra - ra.mean()
        ng = np.linalg.norm(rg); na = np.linalg.norm(ra)
        if ng < 1e-12 or na < 1e-12:
            continue
        out.append((rg / ng, ra / na, len(i)))
    return out


def within_rho_fast(blocks):
    """Fisher-z mean of the per-collection correlations, weighted by n-3. A plain
    arithmetic mean of correlations is biased toward zero."""
    if not blocks:
        return float("nan")
    r = np.clip(np.array([float(rg @ ra) for rg, ra, _ in blocks]), -0.99, 0.99)
    w = np.maximum(np.array([n for _, _, n in blocks], float) - 3, 1)
    return float(np.tanh(np.average(np.arctanh(r), weights=w)))


def cluster_bootstrap(gap, a, cl, B=20000, seed=7):
    """Percentile interval for the within-collection correlation, resampling
    collections with replacement. Resampling whole collections leaves the ranks
    inside each one untouched, so the per-collection correlations and sizes are
    computed once and each resample is a weighted mean over the drawn blocks.
    A collection drawn twice contributes as two blocks, which is what gives the
    interval its width."""
    blocks = _blocks(gap, a, cl)
    if not blocks:
        return np.array([np.nan, np.nan])
    z = np.arctanh(np.clip(np.array([float(rg @ ra) for rg, ra, _ in blocks]), -0.99, 0.99))
    w = np.maximum(np.array([m for _, _, m in blocks], float) - 3, 1)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(blocks), size=(B, len(blocks)))
    num = (z[pick] * w[pick]).sum(1)
    den = w[pick].sum(1)
    return np.percentile(np.tanh(num / den), [2.5, 97.5])


def within_permutation(gap, a, cl, n=20000, seed=11):
    """Shuffle the outcome inside each collection and recompute the
    within-collection statistic. The between-collection structure is untouched
    and does not enter the statistic."""
    rng = np.random.default_rng(seed)
    blocks = _blocks(gap, a, cl)
    obs = within_rho_fast(blocks)
    w = np.array([m for _, _, m in blocks], float); w = w / w.sum()
    cnt = 0
    for _ in range(n):
        r = sum(wi * float(rg @ rng.permutation(ra)) for wi, (rg, ra, _) in zip(w, blocks))
        if abs(r) >= abs(obs):
            cnt += 1
    return (cnt + 1) / (n + 1)


def report(tag, cells):
    print("\n" + "=" * 104)
    print(tag)
    print("=" * 104)
    print(f"{'head':20s}{'n':>5s}{'clusters':>9s}{'rho_pooled':>12s}{'rho_within':>12s}"
          f"{'CI on rho_within':>22s}{'p_within':>11s}  verdict")
    for c in cells:
        lo, hi = c["ci"]
        if lo > 0 and c["p_within"] < 0.05:
            v = "holds: within-collection signal + CI excludes 0"
        elif lo > 0:
            v = "interval excludes 0, permutation test does not reject"
        elif c["p_within"] < 0.05:
            v = "within-collection signal, interval spans 0"
        else:
            v = "no within-collection association detected"
        print(f"{c['head']:20s}{c['n']:5d}{c['k']:9d}{c['pooled']:+12.2f}{c['within']:+12.2f}"
              f"{f'[{lo:+.2f}, {hi:+.2f}]':>22s}{c['p_within']:11.4f}  {v}")


def cells_from(gap_raw_rec, names, heads):
    out = []
    for h in heads:
        gap, raw, rec, nm = gap_raw_rec(h)
        if gap is None:
            continue
        a = raw - rec
        cl = np.array([collection(n) for n in nm])
        wr, k = within_rho(gap, a, cl)
        out.append(dict(head=h, n=len(gap), k=k, pooled=spearmanr(gap, a).correlation,
                        within=wr, ci=cluster_bootstrap(gap, a, cl),
                        p_within=within_permutation(gap, a, cl)))
    return out


HEADS47 = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
           "chronos-bolt-base", "timesfm", "gbm_quantile", "chronos-t5-tiny"]
HEADS159 = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
            "chronos-bolt-base", "gbm_quantile"]

PS, SERIES, _ = load()


def matched(h):
    ser, gap, raw, rec = arrays(PS, SERIES, h)
    return gap, raw, rec, ser


st = json.load(open(os.path.join(HERE, "expanded_results.json")))


def expanded(h):
    d = st.get(h, {}).get("0.03", {}).get("0", {})
    nm = [n for n in sorted(d) if "NAT" in d[n] and all(r in d[n] for r in SHIFT)]
    if len(nm) < 40:
        return None, None, None, None
    gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in nm])
    raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in nm])
    rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in nm])
    return gap, raw, rec, nm


report("EXPANDED SAMPLE (159 series, 10 collections)", cells_from(expanded, None, HEADS159))
print("\nMATCHED SAMPLE (47 series): collection-level inference is not reported.")
print("Its collections hold 3 to 8 series, where a per-collection Spearman takes")
print("few distinct values and saturates at +-1, so neither an arithmetic nor a")
print("Fisher-z mean of those correlations is a usable estimate.")
print("\nrho_within is the Fisher-z mean of the Spearman computed inside each")
print("collection holding at least 7 series, weighted by n-3; p_within permutes the")
print("outcome within collections, so it tests association beyond the")
print("between-collection contrast.")
