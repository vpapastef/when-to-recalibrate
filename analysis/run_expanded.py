#!/usr/bin/env python3
"""Runs the forecasters over a series registry, for several shift realizations and several ACI learning rates."""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.environ.get("SUITE_DIR", ROOT)
sys.path.insert(0, SUITE)
sys.path.insert(0, ROOT)

import numpy as np
import suite
from suite import run_series, build_arms, eval_arm, make_regimes, ChronosModel, REGIMES


def py(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (list, tuple)):
        return [py(x) for x in o]
    if isinstance(o, dict):
        return {k: py(v) for k, v in o.items()}
    return o


def set_gamma(g):
    """build_arms reads these at call time."""
    suite.GAMMA = g
    suite.PID_KP, suite.PID_KI, suite.PID_KD = 0.5 * g, g, 0.15 * g


def predictions(model_kind, model, name, y_full, offset):
    """The expensive half of run_series: quantile predictions for every regime."""
    need = suite.CONTEXT + suite.N_CAL + suite.N_EVAL
    if len(y_full) < need:
        return None
    y = y_full[-need:].astype(float)
    cs, es = suite.CONTEXT, suite.CONTEXT + suite.N_CAL
    innov = float(np.std(np.diff(y[cs:es]))) or 1e-6
    scale = float(np.std(y[cs:es])) or 1e-6
    reg = make_regimes(name, y, cs, es, innov, scale, offset=offset)
    cal_origins = np.arange(cs, cs + suite.N_CAL)
    ev_origins = np.arange(es, es + suite.N_EVAL)
    cal_y = y[cal_origins]
    if model_kind == "chronos":
        cal_qn = model.predict([y[t - suite.CONTEXT:t] for t in cal_origins])
        ev_qn = {rg: model.predict([reg[rg][t - suite.CONTEXT:t] for t in ev_origins])
                 for rg in REGIMES}
    else:
        model.fit(y[:es])
        cal_qn = model.predict_at(y, cal_origins)
        ev_qn = {rg: model.predict_at(reg[rg], ev_origins) for rg in REGIMES}
    return cal_qn, cal_y, ev_qn, {rg: reg[rg][ev_origins] for rg in REGIMES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="expanded", choices=["expanded", "original"])
    ap.add_argument("--heads", default="chronos-bolt-tiny,chronos-bolt-mini,"
                                       "chronos-bolt-small,chronos-bolt-base,gbm_quantile")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--gammas", default="0.03")
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis", "expanded_results.json"))
    a = ap.parse_args()

    heads = a.heads.split(",")
    seeds = [int(x) for x in a.seeds.split(",")]
    gammas = [float(x) for x in a.gammas.split(",")]

    import data as _data
    _data.DATA = os.environ.get("DATA_DIR", _data.DATA)
    if a.series == "expanded":
        import data_expanded as reg_mod
    else:
        reg_mod = _data
    series = reg_mod.load_all()
    names = list(series)

    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    print(f"{len(names)} series | heads {heads} | seeds {seeds} | gammas {gammas}", flush=True)
    t_all = time.time()

    for head in heads:
        kind = "gbm" if head.startswith("gbm") else "chronos"
        model = None
        for seed in seeds:
            todo = [n for n in names
                    if n not in out.get(head, {}).get(str(gammas[0]), {}).get(str(seed), {})]
            if not todo:
                print(f"skip {head} seed {seed} (complete)", flush=True)
                continue
            if model is None:
                t = time.time()
                model = ChronosModel(head) if kind == "chronos" else suite.GBMQuantile()
                print(f"loaded {head} in {time.time()-t:.1f}s", flush=True)
            done = 0
            for n in todo:
                t = time.time()
                got = predictions(kind, model, n, series[n][0], seed)
                if got is None:
                    continue
                cal_qn, cal_y, ev_qn, ev_ys = got
                for g in gammas:
                    set_gamma(g)
                    for rg in REGIMES:
                        arms = build_arms(cal_qn, cal_y, ev_qn[rg], ev_ys[rg])
                        res = {arm: eval_arm(Q, ev_ys[rg]) for arm, Q in arms.items()}
                        for arm in res:
                            res[arm].pop("_pb_steps", None)
                        (out.setdefault(head, {}).setdefault(str(g), {})
                            .setdefault(str(seed), {}).setdefault(n, {}))[rg] = py(res)
                done += 1
                if done % 10 == 0:
                    json.dump(out, open(a.out, "w"))
                    el = time.time() - t_all
                    print(f"  {head} seed{seed} {done}/{len(todo)} "
                          f"({time.time()-t:.1f}s last, {el/60:.1f}min elapsed)", flush=True)
            json.dump(out, open(a.out, "w"))
            print(f"== {head} seed {seed}: {done} series ({(time.time()-t_all)/60:.1f}min) ==",
                  flush=True)
        model = None

    json.dump(out, open(a.out, "w"))
    print(f"DONE in {(time.time()-t_all)/60:.1f} min -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
