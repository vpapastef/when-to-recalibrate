#!/usr/bin/env python3
"""Dataset registry for the evaluation pipeline."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def _parse_tsf(path, want_idx):
    """Parse a Monash .tsf file, returning only the series at indices in want_idx."""
    want = set(want_idx)
    out = {}
    data = False
    i = 0
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\n")
            if not data:
                if line.strip().lower() == "@data":
                    data = True
                continue
            if not line or line.startswith("#"):
                continue
            if i in want:
                vals = line.split(":")[-1].split(",")
                arr = np.array([float(v) if v not in ("", "?") else np.nan for v in vals],
                               dtype=float)
                out[i] = arr
            i += 1
            if len(out) == len(want):
                break
    return [out[k] for k in want_idx]


def _top_std_cols(df, k, lo=0, hi=None):
    """Pick k column indices with the largest std (over a slice), deterministic."""
    sub = df.iloc[lo:hi] if hi else df.iloc[lo:]
    stds = sub.std().to_numpy()
    order = np.argsort(-stds)
    return [int(c) for c in order[:k]]


def load_all():
    import release
    if not os.path.isdir(DATA) and release.available(HERE):
        return release.load(HERE, matched_only=True)

    series = {}

    for f in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
        df = pd.read_csv(os.path.join(DATA, f"{f}.csv"))
        chans = ["OT", "HUFL", "MUFL", "LUFL"] if f in ("ETTh1", "ETTh2") else ["OT", "HUFL", "MUFL"]
        for ch in chans:
            series[f"{f}.{ch}"] = (df[ch].to_numpy(float), f)

    el = pd.read_csv(os.path.join(DATA, "electricity.txt.gz"), header=None)
    for c in [10, 60, 110, 160, 210, 260, 310]:
        series[f"elec.c{c}"] = (el[c].to_numpy(float), "electricity")

    tr = pd.read_csv(os.path.join(DATA, "traffic.txt.gz"), header=None)
    for c in _top_std_cols(tr, 6, hi=4000):
        series[f"traffic.c{c}"] = (tr[c].to_numpy(float), "traffic")

    ex = pd.read_csv(os.path.join(DATA, "exchange_rate.txt.gz"), header=None)
    for c in [0, 1, 2, 3, 4, 5, 6, 7]:
        series[f"exch.c{c}"] = (ex[c].to_numpy(float), "exchange_rate")

    so = pd.read_csv(os.path.join(DATA, "solar.txt.gz"), header=None)
    for c in _top_std_cols(so, 4, hi=8000):
        series[f"solar.c{c}"] = (so[c].to_numpy(float), "solar")

    nn5_idx = [0, 5, 10, 20]
    nn5 = _parse_tsf(os.path.join(DATA, "nn5_daily_dataset_without_missing_values.tsf"),
                     nn5_idx)
    for k, arr in zip(nn5_idx, nn5):
        series[f"nn5.s{k}"] = (arr, "nn5_daily")

    wx_idx = [0, 3, 10, 20]
    wx = _parse_tsf(os.path.join(DATA, "weather_dataset.tsf"), wx_idx)
    for k, arr in zip(wx_idx, wx):
        a = arr[np.isfinite(arr)]
        series[f"mweather.s{k}"] = (a, "monash_weather")

    return series


NATURAL_NONSTATIONARY = {"exchange_rate"}


def nonstationarity_score(y, win=None):
    """Rolling-mean drift relative to global std: std(rolling_mean)/std(y).
    Higher = more non-stationary level. Cheap, model-free."""
    y = np.asarray(y, float)
    n = len(y)
    w = win or max(20, n // 12)
    if n < 2 * w:
        return float("nan")
    rm = pd.Series(y).rolling(w).mean().to_numpy()
    rm = rm[np.isfinite(rm)]
    s = np.std(y)
    return float(np.std(rm) / s) if s > 0 else float("nan")


if __name__ == "__main__":
    s = load_all()
    print(f"{len(s)} series:")
    for name, (arr, tag) in s.items():
        print(f"  {name:16s} tag={tag:16s} len={len(arr):6d} "
              f"std={np.nanstd(arr):.3g} nonstat={nonstationarity_score(arr):.3f}")
