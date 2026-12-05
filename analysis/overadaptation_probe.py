#!/usr/bin/env python3
"""Summaries of the adapted quantile level's trajectory on the stationary window."""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("SUITE_DIR", ROOT))
sys.path.insert(0, ROOT)

import numpy as np
import suite
from suite import qf, pit, ChronosModel


def theta_path(cal_qn, cal_y, ev_qn, ev_y, gamma, want_star=False):
    """ACI on the stationary window, returning the theta trajectory (T x |TAU|)."""
    TAU = suite.TAU
    cal_pit = np.array([pit(cal_qn[i], cal_y[i]) for i in range(len(cal_y))])
    theta = np.clip(np.quantile(cal_pit, TAU), suite.THETA_LO, suite.THETA_HI)
    T = len(ev_y)
    path = np.zeros((T, len(TAU)))
    for t in range(T):
        q = qf(ev_qn[t], theta)
        path[t] = theta
        below = (ev_y[t] <= q).astype(float)
        theta = np.clip(theta + gamma * (TAU - below), suite.THETA_LO, suite.THETA_HI)
    if want_star:
        return path, np.clip(np.quantile(cal_pit, TAU), suite.THETA_LO, suite.THETA_HI)
    return path


def churn_stats(path, star=None):
    d = np.diff(path, axis=0)
    out = {}
    ac = []
    for j in range(d.shape[1]):
        x = d[:, j]
        if x.std() < 1e-12:
            continue
        ac.append(np.corrcoef(x[:-1], x[1:])[0, 1])
    out["ac1"] = float(np.mean(ac)) if ac else float("nan")
    out["abs_step"] = float(np.mean(np.abs(d)))
    out["sd"] = float(np.mean(path.std(axis=0)))
    sign = np.sign(d)
    out["reversal"] = float(np.mean(sign[:-1] * sign[1:] < 0))
    at_bound = (path <= suite.THETA_LO + 1e-9) | (path >= suite.THETA_HI - 1e-9)
    out["clip_frac"] = float(np.mean(at_bound))
    if star is not None:
        out["excursion"] = float(np.mean(np.abs(path - star[None, :])))
        out["max_excursion"] = float(np.mean(np.max(np.abs(path - star[None, :]), axis=0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="chronos-bolt-tiny,chronos-bolt-mini")
    ap.add_argument("--gammas", default="0.01,0.03,0.1")
    ap.add_argument("--series", default="expanded")
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis", "overadaptation_probe.json"))
    a = ap.parse_args()

    import data as _data
    _data.DATA = os.environ.get("DATA_DIR", _data.DATA)
    if a.series == "expanded":
        import data_expanded as reg
    else:
        reg = _data
    series = reg.load_all()
    names = list(series)
    gammas = [float(g) for g in a.gammas.split(",")]

    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    CONTEXT, N_CAL, N_EVAL = suite.CONTEXT, suite.N_CAL, suite.N_EVAL
    t0 = time.time()

    for head in a.heads.split(","):
        model = None
        todo = [n for n in names if n not in out.get(head, {}).get(str(gammas[0]), {})]
        if not todo:
            print(f"skip {head}", flush=True); continue
        done = 0
        for n in todo:
            y_full = series[n][0]
            need = CONTEXT + N_CAL + N_EVAL
            if len(y_full) < need:
                continue
            if model is None:
                model = ChronosModel(head)
                print(f"loaded {head}", flush=True)
            y = y_full[-need:].astype(float)
            cs, es = CONTEXT, CONTEXT + N_CAL
            cal_o = np.arange(cs, cs + N_CAL)
            ev_o = np.arange(es, es + N_EVAL)
            cal_qn = model.predict([y[t - CONTEXT:t] for t in cal_o])
            ev_qn = model.predict([y[t - CONTEXT:t] for t in ev_o])
            for g in gammas:
                pth, star = theta_path(cal_qn, y[cal_o], ev_qn, y[ev_o], g, want_star=True)
                st = churn_stats(pth, star)
                out.setdefault(head, {}).setdefault(str(g), {})[n] = st
            done += 1
            if done % 20 == 0:
                json.dump(out, open(a.out, "w"))
                print(f"  {head} {done}/{len(todo)} ({(time.time()-t0)/60:.1f}min)", flush=True)
        json.dump(out, open(a.out, "w"))
        print(f"== {head}: {done} series ({(time.time()-t0)/60:.1f}min) ==", flush=True)
        model = None

    json.dump(out, open(a.out, "w"))
    print(f"DONE in {(time.time()-t0)/60:.1f} min -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
