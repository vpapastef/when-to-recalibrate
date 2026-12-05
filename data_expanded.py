#!/usr/bin/env python3
"""Expanded series registry, a strict superset of the registry in data.py."""
import os
import numpy as np
import pandas as pd

from data import _parse_tsf, _top_std_cols, load_all as load_original

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR", os.path.join(HERE, "data"))


def load_all():
    import release
    if not os.path.isdir(DATA) and release.available(HERE):
        return release.load(HERE)

    series = {}

    for f in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
        df = pd.read_csv(os.path.join(DATA, f"{f}.csv"))
        for ch in [c for c in df.columns if c != "date"]:
            series[f"{f}.{ch}"] = (df[ch].to_numpy(float), f)

    el = pd.read_csv(os.path.join(DATA, "electricity.txt.gz"), header=None)
    for c in range(10, 321, 10):
        series[f"elec.c{c}"] = (el[c].to_numpy(float), "electricity")

    tr = pd.read_csv(os.path.join(DATA, "traffic.txt.gz"), header=None)
    for c in _top_std_cols(tr, 30, hi=4000):
        series[f"traffic.c{c}"] = (tr[c].to_numpy(float), "traffic")

    ex = pd.read_csv(os.path.join(DATA, "exchange_rate.txt.gz"), header=None)
    for c in range(8):
        series[f"exch.c{c}"] = (ex[c].to_numpy(float), "exchange_rate")

    so = pd.read_csv(os.path.join(DATA, "solar.txt.gz"), header=None)
    for c in _top_std_cols(so, 20, hi=8000):
        series[f"solar.c{c}"] = (so[c].to_numpy(float), "solar")

    nn5_idx = sorted(set(range(20)) | {20})
    nn5 = _parse_tsf(os.path.join(DATA, "nn5_daily_dataset_without_missing_values.tsf"), nn5_idx)
    for k, arr in zip(nn5_idx, nn5):
        series[f"nn5.s{k}"] = (arr, "nn5_daily")

    wx_idx = sorted({0, 3, 10, 20} | set(range(0, 40, 2)))[:20]
    wx = _parse_tsf(os.path.join(DATA, "weather_dataset.tsf"), wx_idx)
    for k, arr in zip(wx_idx, wx):
        a = arr[np.isfinite(arr)]
        series[f"mweather.s{k}"] = (a, "monash_weather")

    return series


if __name__ == "__main__":
    import data as _d
    _d.DATA = DATA
    orig = set(load_original())
    exp = load_all()
    missing = sorted(orig - set(exp))
    counts = {}
    for name, (arr, tag) in exp.items():
        counts[tag] = counts.get(tag, 0) + 1
    print(f"expanded: {len(exp)} series across {len(counts)} collections")
    for k, v in sorted(counts.items()):
        print(f"  {k:18s} {v:3d}")
    print(f"original 47 contained: {len(orig) - len(missing)}/{len(orig)}")
    if missing:
        print("  MISSING from the expanded set:", missing)
    short = [n for n, (a, t) in exp.items() if len(a[np.isfinite(a)]) < 384 + 120 + 240]
    print(f"too short to score (dropped by the pipeline): {len(short)}")
