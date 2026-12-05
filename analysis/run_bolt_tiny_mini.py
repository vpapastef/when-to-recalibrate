"""Runs the Chronos-Bolt tiny and mini heads through the evaluation pipeline and appends their per-series results to extra_heads_results.json."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json, os, time, sys
sys.path.insert(0, ROOT)
from suite import load_all, run_series, ChronosModel
try:
    from suite import _py
except Exception:
    def _py(o):
        if hasattr(o, "item"): return o.item()
        if isinstance(o, (list, tuple)): return list(o)
        try: return float(o)
        except Exception: return str(o)

NEW = ["chronos-bolt-tiny", "chronos-bolt-mini"]
OUT = f"{ROOT}/analysis/extra_heads_results.json"
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
series = load_all(); names = list(series)
print(f"{len(names)} series; new heads: {NEW}", flush=True)
t0 = time.time()
for name in NEW:
    if out.get(name) and len(out[name]) >= len(names):
        print(f"skip {name} (already complete)", flush=True); continue
    tl = time.time(); model = ChronosModel(name); print(f"loaded {name} {time.time()-tl:.1f}s", flush=True)
    out[name] = {}
    for n in names:
        ts = time.time(); r = run_series("chronos", model, n, series[n][0])
        if r is not None:
            for reg in r:
                for arm in r[reg]:
                    r[reg][arm].pop("_pb_steps", None)
            out[name][n] = r
        print(f"  {name} {n:16s} {time.time()-ts:.1f}s", flush=True)
    json.dump(out, open(OUT, "w"), default=_py)
    print(f"== {name} done ({len(out[name])} series) ==", flush=True)
print(f"ALL EXTRA HEADS DONE in {time.time()-t0:.1f}s -> {OUT}", flush=True)
