#!/usr/bin/env python3
"""Partial correlation between the pre-shift statistic and the shift-time outcome, controlling for series scale."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from scipy.stats import spearmanr, rankdata
from _gate import RAW, ACI, SHIFT

CONTEXT, N_CAL, N_EVAL = 384, 120, 240


def partial_spearman(x, y, Z):
    """Spearman of x and y after removing the linear effect of the columns of Z,
    all on ranks."""
    rx = rankdata(x); ry = rankdata(y)
    R = np.column_stack([rankdata(Z[:, j]) for j in range(Z.shape[1])])
    R = np.column_stack([np.ones(len(rx)), R])
    bx, *_ = np.linalg.lstsq(R, rx, rcond=None)
    by, *_ = np.linalg.lstsq(R, ry, rcond=None)
    ex = rx - R @ bx
    ey = ry - R @ by
    return float(np.corrcoef(ex, ey)[0, 1])


def perm_p(x, y, Z, obs, n=20000, seed=3):
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        r = partial_spearman(x, rng.permutation(y), Z)
        if abs(r) >= abs(obs):
            cnt += 1
    return (cnt + 1) / (n + 1)


import data as _data
_data.DATA = os.environ.get("DATA_DIR", _data.DATA)
import data_expanded as de
de.DATA = _data.DATA
series = de.load_all()

scales = {}
for name, (arr, tag) in series.items():
    y = np.asarray(arr, float)
    y = y[np.isfinite(y)]
    need = CONTEXT + N_CAL + N_EVAL
    if len(y) < need:
        continue
    y = y[-need:]
    cal = y[CONTEXT:CONTEXT + N_CAL]
    scales[name] = (float(np.std(np.diff(cal))), float(np.std(cal)))

st = json.load(open(os.path.join(HERE, "expanded_results.json")))
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "gbm_quantile"]

print(f"{'head':20s}{'n':>5s}{'rho':>8s}{'partial rho':>13s}{'perm p':>9s}"
      f"{'rho(gap,sigma_e)':>18s}{'rho(a,sigma_e)':>16s}")
for h in HEADS:
    d = st.get(h, {}).get("0.03", {}).get("0", {})
    nm = [n for n in sorted(d) if n in scales and "NAT" in d[n]
          and all(r in d[n] for r in SHIFT)]
    gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in nm])
    raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in nm])
    rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in nm])
    natraw = np.array([d[n]["NAT"][RAW]["crps"] for n in nm])
    a = raw - rec
    se = np.array([scales[n][0] for n in nm])
    sy = np.array([scales[n][1] for n in nm])
    Z = np.column_stack([se, sy, natraw])
    r0 = spearmanr(gap, a).correlation
    rp = partial_spearman(gap, a, Z)
    print(f"{h:20s}{len(nm):5d}{r0:+8.2f}{rp:+13.2f}{perm_p(gap, a, Z, rp):9.4f}"
          f"{spearmanr(gap, se).correlation:+18.2f}{spearmanr(a, se).correlation:+16.2f}")

print("\nControls: innovation scale and level scale of the calibration window, and")
print("the raw head's stationary CRPS. A partial correlation close to the raw one")
print("means the association is not explained by series scale.")
