"""Caches the per-step losses needed by the online-aggregation baseline."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Re-runs the matched-protocol heads retaining per-step pinball losses for the raw
and ACI arms, which the online aggregation baseline requires. Only those two arms
are kept, to bound the output file size.
"""
import sys, os, time, json, traceback
ROOT = ROOT
sys.path.insert(0, ROOT)
import suite
from suite import load_all, run_series, ChronosModel, GBMQuantile
try:
    from suite import _py
except Exception:
    def _py(o):
        if hasattr(o, "item"): return o.item()
        if isinstance(o, (list, tuple)): return list(o)
        try: return float(o)
        except Exception: return str(o)

KEEP = ["0_NATIVE", "2_ONLINE_ACI"]
HEADS = ["chronos-bolt-tiny", "chronos-bolt-mini", "chronos-bolt-small", "chronos-bolt-base",
         "gbm_quantile", "timesfm"]
OUT = f"{ROOT}/analysis/perstep_results.json"
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
series = load_all(); names = list(json.load(open(f"{ROOT}/full_results.json"))["series_meta"])
print(f"{len(names)} series; heads {HEADS}", flush=True)

def make_model(head):
    if head == "gbm_quantile": return ("gbm", None)
    if head == "timesfm":
        from suite import TimesFMModel
        return ("chronos", TimesFMModel())
    return ("chronos", ChronosModel(head))

for head in HEADS:
    if out.get(head) and len(out[head]) >= len(names):
        print(f"skip {head} (done)", flush=True); continue
    t0 = time.time()
    try:
        kind, model = make_model(head)
    except Exception:
        print(f"SKIP {head} (load failed):\n{traceback.format_exc()[:400]}", flush=True); continue
    out[head] = {}
    for n in names:
        if n not in series: continue
        m = GBMQuantile() if kind == "gbm" else model
        try:
            r = run_series(kind, m, n, series[n][0])
        except Exception:
            print(f"  ERR {head}/{n}", flush=True); continue
        if r is None: continue
        slim = {}
        for reg in r:
            slim[reg] = {}
            for arm in KEEP:
                a = r[reg].get(arm)
                if a is None: continue
                slim[reg][arm] = {"crps": a["crps"], "pinball": a["pinball"],
                                  "_pb_steps": a.get("_pb_steps")}
        out[head][n] = slim
    json.dump(out, open(OUT, "w"), default=_py)
    print(f"== {head} done: {len(out[head])} series in {time.time()-t0:.1f}s ==", flush=True)
print(f"PERSTEP DONE -> {OUT}", flush=True)
