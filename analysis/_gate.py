"""Shared helpers for the gate analyses: loads the cached per-series results and computes regret and the thresholding rules."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Shared loaders and gate primitives used by the analysis scripts.

Provides the per-series result loader, the pre-shift statistic and shift-time
costs for a head, the normalized CRPS regret, the threshold search, and the two
gate rules (fixed at zero, and learned leave-one-series-out or
leave-one-dataset-out).
"""
import json
import numpy as np

RAW, ISO, ACI, PID = "0_NATIVE", "1_ISOTONIC", "2_ONLINE_ACI", "3_PID"
SHIFT = ("VIS", "HID")
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
          "chronos-bolt-base", "timesfm", "gbm_quantile"]


def load():
    """Per-series results for every head, the series list, and each series' dataset."""
    R = json.load(open(f"{ROOT}/full_results.json"))
    PS = dict(R["per_series"])
    PS.update(json.load(open(f"{ROOT}/analysis/extra_heads_results.json")))
    PS.update(json.load(open(f"{ROOT}/analysis/t5_ctx128_results.json")))
    meta = R["series_meta"]
    series = list(meta)
    dataset = {s: (meta[s].get("dataset", s) if isinstance(meta[s], dict) else s) for s in series}
    return PS, series, dataset


def arrays(PS, series, head, arm=ACI, regimes=SHIFT):
    """Pre-shift gap, shift-time raw CRPS, shift-time recalibrated CRPS."""
    ser = [s for s in series if s in PS[head]]
    gap = np.array([PS[head][s]["NAT"][RAW]["crps"] - PS[head][s]["NAT"][arm]["crps"] for s in ser])
    raw = np.array([np.mean([PS[head][s][r][RAW]["crps"] for r in regimes]) for s in ser])
    rec = np.array([np.mean([PS[head][s][r][arm]["crps"] for r in regimes]) for s in ser])
    return ser, gap, raw, rec


def regret(cost, raw, rec):
    """Normalized CRPS regret against the per-series oracle min(raw, rec)."""
    return float(np.mean((cost - np.minimum(raw, rec)) / raw))


def per_series_regret(cost, raw, rec):
    return (cost - np.minimum(raw, rec)) / raw


def best_tau(gap, raw, rec, idx):
    """Threshold minimizing in-sample regret on idx. Candidates are -inf, the
    training gaps in ascending order, and +inf; the strict < keeps the first
    minimizer, so ties resolve to the smallest threshold."""
    orc = np.minimum(raw, rec)
    bt, br = -np.inf, np.inf
    for t in np.r_[-np.inf, np.sort(gap[idx]), np.inf]:
        r = np.mean((np.where(gap[idx] > t, rec[idx], raw[idx]) - orc[idx]) / raw[idx])
        if r < br:
            br, bt = r, t
    return bt


def apply_tau(tau, gap, raw, rec):
    return np.where(gap > tau, rec, raw)


def gate_zero(gap, raw, rec):
    """Supervision-free gate: recalibrate iff the pre-shift gap is positive."""
    return apply_tau(0.0, gap, raw, rec)


def gate_loso(gap, raw, rec):
    """Leave-one-series-out learned threshold."""
    n = len(raw)
    out = np.empty(n)
    taus = np.empty(n)
    for i in range(n):
        taus[i] = best_tau(gap, raw, rec, [j for j in range(n) if j != i])
        out[i] = rec[i] if gap[i] > taus[i] else raw[i]
    return out, taus


def gate_lodo(gap, raw, rec, ser, dataset):
    """Leave-one-dataset-out learned threshold."""
    out = np.empty(len(raw))
    for d in sorted({dataset[s] for s in ser}):
        te = [i for i, s in enumerate(ser) if dataset[s] == d]
        tr = [i for i, s in enumerate(ser) if dataset[s] != d]
        t = best_tau(gap, raw, rec, tr)
        for i in te:
            out[i] = rec[i] if gap[i] > t else raw[i]
    return out


def fixed_regrets(PS, series, head, raw, rec, regimes=SHIFT):
    ser = [s for s in series if s in PS[head]]
    pid = np.array([np.mean([PS[head][s][r][PID]["crps"] for r in regimes]) for s in ser])
    return {"raw": regret(raw, raw, rec), "ACI": regret(rec, raw, rec),
            "PID": regret(pid, raw, rec)}, pid


def cut_pct(best_fixed, gate_regret):
    return (best_fixed - gate_regret) / max(best_fixed, 1e-12) * 100
