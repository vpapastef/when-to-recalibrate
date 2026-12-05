"""Compares the gate against online two-expert aggregation, Hedge and follow-the-leader."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Online two-expert aggregation baseline over {raw, ACI}.

Online methods need per-step losses, so raw, ACI, the gate, Hedge, follow-the-
leader and the oracle are all scored on per-step pinball loss for comparability.
"""
import json, math
import numpy as np

ROOT = ROOT
PS = json.load(open(f"{ROOT}/perstep_results.json".replace("/perstep", "/analysis/perstep")))
RAW, ACI = "0_NATIVE", "2_ONLINE_ACI"
LADDER = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base",
          "gbm_quantile", "timesfm"]
HEADS = [h for h in LADDER if h in PS]

def hedge(losses):
    L = np.array(losses)
    T = L.shape[1]; eta = math.sqrt(8 * math.log(2) / max(T, 1))
    w = np.array([0.5, 0.5]); tot = 0.0
    for t in range(T):
        lt = L[:, t]
        tot += float(w @ lt)
        w = w * np.exp(-eta * lt); w /= w.sum()
    return tot / T

def ftl(losses):
    L = np.array(losses); T = L.shape[1]; cum = np.zeros(2); tot = 0.0
    for t in range(T):
        i = int(np.argmin(cum)); tot += float(L[i, t]); cum += L[:, t]
    return tot / T

def mean_pb(head, s, reg, arm):
    a = PS[head][s][reg].get(arm)
    if a is None or a.get("_pb_steps") is None: return None
    return float(np.mean(a["_pb_steps"])), a["_pb_steps"]

print(f"{'head':20s}{'reg_raw':>9s}{'reg_aci':>9s}{'reg_t0':>9s}{'reg_LOSO':>9s}{'reg_hedge':>10s}{'reg_ftl':>9s}"
      f"{'gate<hedge?':>12s}")
rows = []
for h in HEADS:
    S = [s for s in PS[h] if "VIS" in PS[h][s] and "HID" in PS[h][s] and "NAT" in PS[h][s]]
    raw, aci, gate_gap, hed, flr = [], [], [], [], []
    natgap = []
    for s in S:
        nr, _ = mean_pb(h, s, "NAT", RAW); na, _ = mean_pb(h, s, "NAT", ACI)
        natgap.append(nr - na)
        rr = ra = hh = ff = 0.0
        for reg in ("VIS", "HID"):
            mr, pr = mean_pb(h, s, reg, RAW); ma, pa = mean_pb(h, s, reg, ACI)
            rr += 0.5*mr; ra += 0.5*ma
            hh += 0.5*hedge([pr, pa]); ff += 0.5*ftl([pr, pa])
        raw.append(rr); aci.append(ra); hed.append(hh); flr.append(ff)
    raw, aci, hed, flr, natgap = map(np.array, (raw, aci, hed, flr, natgap))
    oracle = np.minimum(raw, aci)
    gate = np.empty(len(raw))
    for i in range(len(raw)):
        tr = [j for j in range(len(raw)) if j != i]; bt, br = 0.0, np.inf
        for tau in np.r_[-np.inf, np.sort(natgap[tr]), np.inf]:
            r = np.mean((np.where(natgap[tr] > tau, aci[tr], raw[tr]) - oracle[tr]) / raw[tr])
            if r < br: br, bt = r, tau
        gate[i] = aci[i] if natgap[i] > bt else raw[i]
    gate0 = np.where(natgap > 0, aci, raw)
    reg = lambda c: float(np.mean((c - oracle) / raw))
    rr, ra, rg, rg0, rh, rf = reg(raw), reg(aci), reg(gate), reg(gate0), reg(hed), reg(flr)
    rows.append((h, rr, ra, rg0, rg, rh, rf))
    print(f"{h:20s}{rr:9.4f}{ra:9.4f}{rg0:9.4f}{rg:9.4f}{rh:10.4f}{rf:9.4f}"
          f"{str(rg0 <= min(rh, rf) + 1e-9):>12s}")

print("\nInterpretation: reg_* = mean normalized pinball regret vs per-series oracle min(raw,aci).")
print("Hedge/FTL are ONLINE (adapt within series, no pre-shift info); the gate commits per series")
print("from a PRE-SHIFT statistic. 'gate<=hedge' => pre-shift commitment matches/beats online adaptation.")
