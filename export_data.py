#!/usr/bin/env python3
"""Write the analysis-ready series archive that the evaluation consumes."""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import data as _d

DATA_DIR = os.environ.get("DATA_DIR")
if DATA_DIR:
    _d.DATA = DATA_DIR

import data_expanded                                    # noqa: E402
data_expanded.DATA = DATA_DIR or data_expanded.DATA

CONTEXT, N_CAL, N_EVAL = 384, 120, 240
NEED = CONTEXT + N_CAL + N_EVAL
CS, ES = CONTEXT, CONTEXT + N_CAL


def scales(y):
    """The pipeline's two per-series scales, both on the calibration window."""
    innov = float(np.std(np.diff(y[CS:ES]))) or 1e-6
    level = float(np.std(y[CS:ES])) or 1e-6
    return innov, level


def main(outdir):
    expanded = data_expanded.load_all()
    matched = set(_d.load_all())
    os.makedirs(os.path.join(outdir, "series"), exist_ok=True)

    rows, dropped = [], []
    for name in sorted(expanded):
        arr, collection = expanded[name]
        y = np.asarray(arr, float)
        y = y[np.isfinite(y)] if name.startswith("mweather") else y
        if len(y) < NEED:
            dropped.append((name, len(y)))
            continue
        w = y[-NEED:]
        with open(os.path.join(outdir, "series", f"{name}.csv"), "w", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["t", "y", "window"])
            for i, v in enumerate(w):
                seg = "context" if i < CS else ("calibration" if i < ES else "evaluation")
                wr.writerow([i, repr(float(v)), seg])
        se, sy = scales(w)
        rows.append({"series": name, "collection": collection, "n_points": len(w),
                     "in_matched_47": int(name in matched),
                     "sigma_epsilon": repr(se), "sigma_y": repr(sy)})

    with open(os.path.join(outdir, "manifest.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)

    cols = {}
    for r in rows:
        cols[r["collection"]] = cols.get(r["collection"], 0) + 1
    print(f"wrote {len(rows)} series to {outdir}/series/ across {len(cols)} collections")
    for k, v in sorted(cols.items()):
        print(f"   {k:18s} {v:3d}")
    print(f"   matched-47 present: {sum(r['in_matched_47'] for r in rows)}")
    if dropped:
        print(f"   dropped (shorter than {NEED} points): {dropped}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data_release")
