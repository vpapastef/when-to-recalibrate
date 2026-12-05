"""Screens each head for whether a per-series gate is feasible at all."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Feasibility of the pre-shift gate.

Tests whether a pre-shift statistic alone predicts, per series, that online
recalibration will beat the raw native head under later shift, and measures the
regret of gating on it against a per-series oracle.
"""
import json
import numpy as np
from scipy.stats import spearmanr

R = json.load(open(f"{ROOT}/full_results.json"))
PS = R["per_series"]; MODELS = R["config"]["models"]; SERIES = list(R["series_meta"].keys())
RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"


def series_vals(m, s):
    nat, vis, hid = PS[m][s]["NAT"], PS[m][s]["VIS"], PS[m][s]["HID"]
    pre_calerr = nat[RAW]["cal_err"]
    pre_gap = nat[RAW]["crps"] - nat[ACI]["crps"]
    raw_shift = 0.5 * (vis[RAW]["crps"] + hid[RAW]["crps"])
    aci_shift = 0.5 * (vis[ACI]["crps"] + hid[ACI]["crps"])
    return pre_calerr, pre_gap, raw_shift, aci_shift


print(f"{'model':20s} {'n':>3s} {'rho(calErr)':>11s} {'rho(NATgap)':>11s} "
      f"{'%ACI-wins':>9s} {'reg_raw':>8s} {'reg_aci':>8s} {'reg_gate':>8s} {'gate<both?':>10s}")
overall = {}
for m in MODELS:
    pc, pg, rs, as_ = np.array([[*series_vals(m, s)] for s in SERIES]).T
    shift_gap = rs - as_
    aci_wins = shift_gap > 0
    r_ce = spearmanr(pc, shift_gap).correlation
    r_ng = spearmanr(pg, shift_gap).correlation
    oracle = np.minimum(rs, as_)
    def reg(policy_crps): return float(np.mean((policy_crps - oracle) / rs))
    gate = np.where(pg > 0, as_, rs)
    reg_raw, reg_aci, reg_gate = reg(rs), reg(as_), reg(gate)
    gate_best = reg_gate < reg_raw - 1e-4 and reg_gate < reg_aci - 1e-4
    overall[m] = dict(r_ce=r_ce, r_ng=r_ng, aci_win=float(aci_wins.mean()),
                      reg_raw=reg_raw, reg_aci=reg_aci, reg_gate=reg_gate, gate_best=gate_best)
    print(f"{m:20s} {len(SERIES):3d} {r_ce:11.3f} {r_ng:11.3f} {aci_wins.mean():9.2f} "
          f"{reg_raw:8.4f} {reg_aci:8.4f} {reg_gate:8.4f} {str(gate_best):>10s}")

print("\n" + "=" * 70)
within_signal = [m for m in MODELS if abs(overall[m]["r_ng"]) >= 0.30 or abs(overall[m]["r_ce"]) >= 0.30]
gate_wins = [m for m in MODELS if overall[m]["gate_best"]]
go = len(within_signal) >= 2 and len(gate_wins) >= 2
print(f"  within-model per-series signal (|rho|>=0.30): {within_signal}")
print(f"  gate beats BOTH always-raw AND always-ACI:    {gate_wins}")
print(f"\n  >>> VERDICT: {'GO' if go else 'NO-GO'} <<<")
if not go:
    print("  Honest fallback if NO-GO: the online-layer decision is PER-HEAD (a one-time pre-shift")
    print("  calibration check per model), NOT per-series — still an actionable rule, weaker claim.")
