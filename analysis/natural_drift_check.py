"""Checks whether the natural evaluation window drifts at all, comparing its early and late halves."""

import os as _os, sys as _sys
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, ROOT)
"""Two-sample tests comparing the early and late halves of each series' un-injected
evaluation window.

Reports, over the series, how many differ in level and in first differences
(Kolmogorov-Smirnov with Benjamini-Hochberg correction), the level shift in
calibration standard deviations, and the ratio of late to early standard
deviation. Writes a per-series drift flag to natural_drift_flags.json.

Set DATA_DIR to the dataset directory.
"""
import numpy as np
from scipy.stats import ks_2samp, false_discovery_control

import data as _data
_data.DATA = _os.environ.get("DATA_DIR", _data.DATA)

CONTEXT, N_CAL, N_EVAL = 384, 120, 240

series = _data.load_all()
rows = []
for name, (arr, tag) in series.items():
    y = np.asarray(arr, float)
    y = y[np.isfinite(y)]
    need = CONTEXT + N_CAL + N_EVAL
    if len(y) < need:
        continue
    y = y[-need:]
    es = CONTEXT + N_CAL
    cal = y[CONTEXT:es]
    ev = y[es:es + N_EVAL]
    h = N_EVAL // 2
    early, late = ev[:h], ev[h:]
    sd = np.std(cal) or 1e-12
    rows.append(dict(
        name=name, tag=tag,
        p_level=ks_2samp(early, late).pvalue,
        p_diff=ks_2samp(np.diff(early), np.diff(late)).pvalue,
        shift=(late.mean() - early.mean()) / sd,
        vratio=(np.std(late) + 1e-12) / (np.std(early) + 1e-12),
    ))

n = len(rows)
q_level = false_discovery_control([r["p_level"] for r in rows])
q_diff = false_discovery_control([r["p_diff"] for r in rows])
shift = np.abs([r["shift"] for r in rows])
vr = np.array([r["vratio"] for r in rows])

import json
flags = {r["name"]: dict(drift=bool(q < 0.05), shift=float(r["shift"]), dataset=r["tag"])
         for r, q in zip(rows, q_level)}
json.dump(flags, open(_os.path.join(ROOT, "analysis", "natural_drift_flags.json"), "w"), indent=0)

print(f"Natural evaluation window, early half vs late half, {n} series")
print(f"  levels differ (KS, BH q<0.05):          {int(np.sum(q_level < 0.05)):2d} / {n}")
print(f"  first differences differ (BH q<0.05):   {int(np.sum(q_diff < 0.05)):2d} / {n}")
print(f"  |mean shift| in calibration SDs:        median {np.median(shift):.2f}, "
      f"IQR {np.percentile(shift,25):.2f}-{np.percentile(shift,75):.2f}, max {shift.max():.2f}")
print(f"  late/early SD ratio:                    median {np.median(vr):.2f}, "
      f"IQR {np.percentile(vr,25):.2f}-{np.percentile(vr,75):.2f}")
print(f"  series with |mean shift| > 0.5 SD:      {int(np.sum(shift > 0.5)):2d} / {n}")
print("\nPer-dataset share of series whose levels differ (BH q<0.05):")
tags = sorted({r["tag"] for r in rows})
for t in tags:
    idx = [i for i, r in enumerate(rows) if r["tag"] == t]
    print(f"  {t:18s} {int(np.sum(q_level[idx] < 0.05)):2d} / {len(idx)}")
