"""Runs the Chronos-T5 head at a 128-step context and caches its per-series results."""

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Runs the Chronos-T5 (t5-tiny) head, a sequence-to-sequence architecture distinct
from the Bolt ladder.

Context is reduced from 384 to 128 for tractability on CPU, so this head follows
a separate protocol and is written to its own file, t5_ctx128_results.json.
"""
import sys, os, time, json, traceback
ROOT = ROOT
sys.path.insert(0, ROOT)
import suite
suite.CONTEXT = 128
from suite import load_all, run_series, ChronosModel
try:
    from suite import _py
except Exception:
    def _py(o):
        if hasattr(o, "item"): return o.item()
        if isinstance(o, (list, tuple)): return list(o)
        try: return float(o)
        except Exception: return str(o)

R = json.load(open(f"{ROOT}/full_results.json"))
SERIES = list(R["series_meta"])
allseries = load_all()
OUT = f"{ROOT}/analysis/t5_ctx128_results.json"
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
HEAD = "chronos-t5-tiny"
out.setdefault(HEAD, {})
print(f"CONTEXT={suite.CONTEXT}  head={HEAD}  n_series={len(SERIES)}  already={len(out[HEAD])}", flush=True)
t0 = time.time()
tl = time.time(); model = ChronosModel(HEAD); print(f"loaded {HEAD} {time.time()-tl:.1f}s", flush=True)
done = 0
for i, n in enumerate(SERIES):
    if n in out[HEAD]:
        done += 1; continue
    if n not in allseries:
        print(f"  MISS {n} (not in load_all)", flush=True); continue
    ts = time.time()
    try:
        r = run_series("chronos", model, n, allseries[n][0])
    except Exception:
        print(f"  ERR {n}:\n{traceback.format_exc()}", flush=True); continue
    if r is not None:
        for reg in r:
            for arm in r[reg]:
                r[reg][arm].pop("_pb_steps", None)
        out[HEAD][n] = r
    done += 1
    dt = time.time() - ts
    eta = dt * (len(SERIES) - done) / 60.0
    print(f"  [{done}/{len(SERIES)}] {n:16s} {dt:.1f}s  ETA~{eta:.0f}min", flush=True)
    if done % 5 == 0:
        json.dump(out, open(OUT, "w"), default=_py)
json.dump(out, open(OUT, "w"), default=_py)
print(f"T5-CTX128 DONE: {len(out[HEAD])} series in {(time.time()-t0)/60:.1f}min -> {OUT}", flush=True)
