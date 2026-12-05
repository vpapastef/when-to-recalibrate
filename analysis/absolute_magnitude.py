#!/usr/bin/env python3
"""Absolute shift-time CRPS behind the normalized regret figures."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _gate import RAW, ACI, SHIFT, gate_zero          # noqa: E402

HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small",
         "chronos-bolt-base", "gbm_quantile"]


def arrays(store, head, gamma=0.03, seed=0):
    d = store.get(head, {}).get(str(gamma), {}).get(str(seed), {})
    keep = [n for n in sorted(d) if "NAT" in d[n] and all(r in d[n] for r in SHIFT)]
    gap = np.array([d[n]["NAT"][RAW]["crps"] - d[n]["NAT"][ACI]["crps"] for n in keep])
    raw = np.array([np.mean([d[n][r][RAW]["crps"] for r in SHIFT]) for n in keep])
    rec = np.array([np.mean([d[n][r][ACI]["crps"] for r in SHIFT]) for n in keep])
    return keep, gap, raw, rec


def main():
    store = json.load(open(os.path.join(HERE, "expanded_results.json")))
    print(f"{'head':22s}{'n':>5s}{'raw':>10s}{'ACI':>10s}{'gate':>10s}"
          f"{'oracle':>10s}{'gate-oracle':>13s}{'% of raw':>10s}")
    bolt = []
    for h in HEADS:
        keep, gap, raw, rec = arrays(store, h)
        g = gate_zero(gap, raw, rec)
        orc = np.minimum(raw, rec)
        dist = float(np.mean(g) - np.mean(orc))
        pct = dist / float(np.mean(raw)) * 100
        print(f"{h:22s}{len(keep):5d}{np.mean(raw):10.4f}{np.mean(rec):10.4f}"
              f"{np.mean(g):10.4f}{np.mean(orc):10.4f}{dist:13.4f}{pct:10.3f}")
        if h.startswith("chronos-bolt"):
            bolt.append((dist, pct))
    print()
    print("Across the Chronos-Bolt sizes, the gate sits "
          f"{min(d for d, _ in bolt):.3f}--{max(d for d, _ in bolt):.3f} CRPS from the "
          f"per-series oracle,")
    print(f"that is {min(p for _, p in bolt):.2f}--{max(p for _, p in bolt):.2f}% "
          "of the raw head's error.")
    keep, gap, raw, rec = arrays(store, "gbm_quantile")
    print(f"On the LightGBM reference recalibration moves mean CRPS from "
          f"{np.mean(raw):.1f} to {np.mean(rec):.1f}, "
          f"about {(1 - np.mean(rec) / np.mean(raw)) * 100:.0f}%.")


if __name__ == "__main__":
    main()
