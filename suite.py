#!/usr/bin/env python3
"""Evaluation pipeline for the recalibration experiments."""
import os, json, time, warnings, hashlib
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pandas as pd
import torch
from scipy import stats

from data import load_all, nonstationarity_score, NATURAL_NONSTATIONARY

torch.set_num_threads(max(1, os.cpu_count() or 1))
np.random.seed(0); torch.manual_seed(0)

HERE = os.path.dirname(os.path.abspath(__file__))

CONTEXT = 384
N_CAL   = 120
N_EVAL  = 240
CP_FRAC = 0.5
GAMMA   = 0.03
PID_KP, PID_KI, PID_KD = 0.5*GAMMA, GAMMA, 0.15*GAMMA
TAU      = np.array([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9])
NATIVE_L = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
CENTRAL  = [0.80, 0.60, 0.40]
THETA_LO, THETA_HI = 0.02, 0.98
MEAN_SHIFT_K = 2.0
NOISE_K      = 1.5
TREND_K      = 2.5
SHOCK_K      = 2.0
GBM_LAGS     = 32
CHUNK = 64
NL = np.array(NATIVE_L)

MODELS = ["chronos-bolt-small", "chronos-bolt-base", "gbm_quantile"]
ARMS = ["0_NATIVE","1_ISOTONIC","2_ONLINE_ACI","3_PID","4_INCUMBENT","5_ONLINE_SYM"]
REGIMES = ["NAT","VIS","HID"]

def qf(qn, theta):
    theta = np.atleast_1d(theta).astype(float)
    v = np.interp(theta, NL, qn)
    lo = (qn[1]-qn[0])/(NL[1]-NL[0]); hi = (qn[-1]-qn[-2])/(NL[-1]-NL[-2])
    b = theta < NL[0]; a = theta > NL[-1]
    v[b] = qn[0]  + lo*(theta[b]-NL[0])
    v[a] = qn[-1] + hi*(theta[a]-NL[-1])
    return v

def pit(qn, y):
    p = np.interp(y, qn, NL)
    if y <= qn[0]:
        lo = (qn[1]-qn[0])/(NL[1]-NL[0]); p = NL[0] + (y-qn[0])/lo if lo>0 else NL[0]
    elif y >= qn[-1]:
        hi = (qn[-1]-qn[-2])/(NL[-1]-NL[-2]); p = NL[-1] + (y-qn[-1])/hi if hi>0 else NL[-1]
    return float(np.clip(p, 1e-3, 1-1e-3))

FINE = np.linspace(0.02, 0.98, 49)
def _build_W():
    """(9,49) linear map from 9 native/arm quantiles to the fine tau grid
    (interp within [0.1,0.9], end-slope extrapolation outside)."""
    W = np.zeros((len(NL), len(FINE)))
    for k, t in enumerate(FINE):
        if t <= NL[0]:
            s = 1.0/(NL[1]-NL[0]); W[0,k] += 1 - s*(NL[0]-t)*0
            W[:,k] = 0.0
            m = (t-NL[0])/(NL[1]-NL[0])
            W[0,k] = 1 - m; W[1,k] = m
        elif t >= NL[-1]:
            m = (t-NL[-2])/(NL[-1]-NL[-2])
            W[-2,k] = 1 - m; W[-1,k] = m
        else:
            j = int(np.searchsorted(NL, t) - 1)
            m = (t-NL[j])/(NL[j+1]-NL[j])
            W[j,k] = 1 - m; W[j+1,k] = m
    return W
W_FINE = _build_W()

def crps_per_step(Q9, y):
    """Q9:(T,9) arm quantiles at TAU. Returns per-step CRPS (T,)."""
    Qf = Q9 @ W_FINE
    d = y[:,None] - Qf
    pb = np.where(d >= 0, FINE[None,:]*d, (FINE[None,:]-1)*d)
    return 2.0 * pb.mean(axis=1)

def pinball(y, q, tau):
    d = y - q
    return np.where(d >= 0, tau*d, (tau-1)*d)

def winkler(y, lo, hi, cov):
    a = 1.0 - cov; w = hi - lo
    w = w + np.where(y < lo, (2.0/a)*(lo-y), 0.0)
    w = w + np.where(y > hi, (2.0/a)*(y-hi), 0.0)
    return w

def conformal_q(absres, cov):
    n = len(absres)
    k = min(1.0, np.ceil((n+1)*cov)/n)
    return float(np.quantile(np.sort(absres), k, method="higher"))

def build_arms(cal_qn, cal_y, ev_qn, ev_y):
    T = len(ev_y); arms = {}
    cal_med = np.array([qf(cal_qn[i],0.5)[0] for i in range(len(cal_y))])
    cal_pit = np.array([pit(cal_qn[i],cal_y[i]) for i in range(len(cal_y))])
    cal_absres = np.abs(cal_y - cal_med)

    arms["0_NATIVE"] = np.sort(np.vstack([qf(ev_qn[t],TAU) for t in range(T)]), axis=1)

    theta_star = np.clip(np.quantile(cal_pit, TAU), THETA_LO, THETA_HI)
    arms["1_ISOTONIC"] = np.sort(np.vstack([qf(ev_qn[t],theta_star) for t in range(T)]),axis=1)

    theta = theta_star.copy(); Qa = np.zeros((T,len(TAU)))
    for t in range(T):
        q = qf(ev_qn[t], theta); Qa[t] = q
        below = (ev_y[t] <= q).astype(float)
        theta = np.clip(theta + GAMMA*(TAU - below), THETA_LO, THETA_HI)
    arms["2_ONLINE_ACI"] = np.sort(Qa, axis=1)

    integ = np.zeros(len(TAU)); prev = np.zeros(len(TAU)); Qp = np.zeros((T,len(TAU)))
    theta = theta_star.copy()
    for t in range(T):
        q = qf(ev_qn[t], theta); Qp[t] = q
        below = (ev_y[t] <= q).astype(float)
        err = TAU - below
        integ = integ + err
        theta = np.clip(theta_star + PID_KP*err + PID_KI*integ + PID_KD*(err-prev),
                        THETA_LO, THETA_HI)
        prev = err
    arms["3_PID"] = np.sort(Qp, axis=1)

    ev_med = np.array([qf(ev_qn[t],0.5)[0] for t in range(T)])
    covs = np.abs(2*TAU-1); signs = np.sign(TAU-0.5)
    radii = np.array([conformal_q(cal_absres,c) if c>0 else 0.0 for c in covs])
    arms["4_INCUMBENT"] = np.sort(ev_med[:,None] + signs[None,:]*radii[None,:], axis=1)

    def base_radius(c): return conformal_q(cal_absres, float(np.clip(c,0.01,0.995)))
    eff = covs.copy(); Qs = np.zeros((T,len(TAU)))
    for t in range(T):
        r = np.array([base_radius(c) for c in eff]); q = ev_med[t] + signs*r; Qs[t] = q
        outside = ((ev_y[t] < ev_med[t]-r) | (ev_y[t] > ev_med[t]+r)).astype(float)
        eff = np.clip(eff + GAMMA*(outside - (1-covs)), 0.02, 0.995)
    arms["5_ONLINE_SYM"] = np.sort(Qs, axis=1)
    return arms

def eval_arm(Q, y):
    T = len(y); res = {}
    cov_lvl = (y[:,None] <= Q).mean(0)
    res["cal_err"] = float(np.mean(np.abs(cov_lvl - TAU)))
    pb_steps = np.mean([pinball(y, Q[:,j], TAU[j]) for j in range(len(TAU))], axis=0)
    res["pinball"] = float(pb_steps.mean())
    res["crps"] = float(crps_per_step(Q, y).mean())
    ci = {}
    for c in CENTRAL:
        lj = int(np.argmin(np.abs(TAU-(1-c)/2))); uj = int(np.argmin(np.abs(TAU-(1+c)/2)))
        lo, hi = Q[:,lj], Q[:,uj]
        ci[c] = dict(cov=float(((y>=lo)&(y<=hi)).mean()), msiw=float((hi-lo).mean()),
                     wink=float(winkler(y,lo,hi,c).mean()))
    res["cov80"]=ci[0.80]["cov"]; res["msiw80"]=ci[0.80]["msiw"]; res["wink80"]=ci[0.80]["wink"]
    res["wink_avg"]=float(np.mean([ci[c]["wink"] for c in CENTRAL]))
    res["msiw_avg"]=float(np.mean([ci[c]["msiw"] for c in CENTRAL]))
    res["cov_avg"] =float(np.mean([ci[c]["cov"]  for c in CENTRAL]))
    res["_pb_steps"] = pb_steps.tolist()
    return res

class ChronosModel:
    def __init__(self, name):
        from chronos import BaseChronosPipeline
        self.pipe = BaseChronosPipeline.from_pretrained(
            f"amazon/{name}", device_map="cpu", torch_dtype=torch.float32)
    def predict(self, contexts):
        out = []
        for i in range(0, len(contexts), CHUNK):
            batch = [torch.tensor(c, dtype=torch.float32) for c in contexts[i:i+CHUNK]]
            ql,_ = self.pipe.predict_quantiles(context=batch, prediction_length=1,
                                               quantile_levels=NATIVE_L)
            out.append(ql[:,0,:].numpy())
        q = np.concatenate(out,0)
        return np.sort(q, axis=1)

class GBMQuantile:
    """LightGBM multi-quantile head trained per series on pre-eval natural history."""
    def __init__(self): self.models = None
    @staticmethod
    def _feat(src, origins):
        return np.vstack([src[t-GBM_LAGS:t] for t in origins])
    def fit(self, y_hist):
        import lightgbm as lgb
        origins = np.arange(GBM_LAGS, len(y_hist))
        X = self._feat(y_hist, origins); ytar = y_hist[origins]
        self.models = []
        for a in NATIVE_L:
            m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=200,
                                  num_leaves=31, learning_rate=0.05, min_child_samples=20,
                                  subsample=0.9, colsample_bytree=0.9, verbosity=-1, n_jobs=1)
            m.fit(X, ytar); self.models.append(m)
    def predict_at(self, src, origins):
        X = self._feat(src, origins)
        q = np.column_stack([m.predict(X) for m in self.models])
        return np.sort(q, axis=1)

class TimesFMModel:
    """TimesFM-2.5-200M native decile head, one-step-ahead. Matches ChronosModel.predict
    (returns an [n, len(NATIVE_L)] sorted quantile array). Requires the isolated env with
    `timesfm` + numpy<2 (see RUN_ON_POWER.md); the import is lazy so suite.py stays importable
    without timesfm and the default run is unchanged."""
    def __init__(self):
        import timesfm
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            timesfm.TimesFM_2p5_200M_torch.DEFAULT_REPO_ID)
        self.model.compile(timesfm.ForecastConfig(
            max_context=CONTEXT, max_horizon=1, normalize_inputs=True,
            use_continuous_quantile_head=True, fix_quantile_crossing=True,
            infer_is_positive=False))
    def predict(self, contexts):
        out = []
        for i in range(0, len(contexts), CHUNK):
            batch = [np.asarray(c, dtype=np.float32) for c in contexts[i:i+CHUNK]]
            _, q = self.model.forecast(horizon=1, inputs=batch)
            qh = np.asarray(q)[:, 0, :]
            L = len(NATIVE_L)
            if qh.shape[1] == L:        dec = qh
            elif qh.shape[1] == L + 1:  dec = qh[:, 1:]
            else:                       dec = qh[:, -L:]
            out.append(dec.astype(float))
        return np.sort(np.concatenate(out, 0), axis=1)

def make_regimes(name, y, cs, es, innov, scale, offset=0):
    key = name if offset == 0 else f"{name}|seed{offset}"
    seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    reg = {"NAT": y.copy()}
    cp = es + int(N_EVAL*CP_FRAC)
    yv = y.copy(); idx = np.arange(cp, len(yv))
    yv[idx] = yv[idx] + MEAN_SHIFT_K*innov + rng.normal(0, NOISE_K*innov, len(idx))
    reg["VIS"] = yv
    yh = y.copy(); ev_idx = np.arange(es, es+N_EVAL)
    frac = np.arange(N_EVAL)/N_EVAL
    ramp = TREND_K*scale*frac
    shock = np.abs(rng.normal(0, 1, N_EVAL)) * (SHOCK_K*innov) * frac
    yh[ev_idx] = yh[ev_idx] + ramp + shock
    reg["HID"] = yh
    return reg

def run_series(model_kind, model, name, y_full, offset=0):
    need = CONTEXT + N_CAL + N_EVAL
    if len(y_full) < need:
        return None
    y = y_full[-need:].astype(float)
    cs, es = CONTEXT, CONTEXT+N_CAL
    innov = float(np.std(np.diff(y[cs:es]))) or 1e-6
    scale = float(np.std(y[cs:es])) or 1e-6
    reg = make_regimes(name, y, cs, es, innov, scale, offset=offset)

    cal_origins = np.arange(cs, cs+N_CAL)
    ev_origins  = np.arange(es, es+N_EVAL)
    cal_y = y[cal_origins]

    if model_kind == "chronos":
        cal_ctx = [y[t-CONTEXT:t] for t in cal_origins]
        cal_qn = model.predict(cal_ctx)
        ev_qn = {}
        for rg in REGIMES:
            ys = reg[rg]
            ev_qn[rg] = model.predict([ys[t-CONTEXT:t] for t in ev_origins])
    else:
        model.fit(y[:es])
        cal_qn = model.predict_at(y, cal_origins)
        ev_qn = {rg: model.predict_at(reg[rg], ev_origins) for rg in REGIMES}

    out = {}
    for rg in REGIMES:
        ev_y = reg[rg][ev_origins]
        arms = build_arms(cal_qn, cal_y, ev_qn[rg], ev_y)
        out[rg] = {a: eval_arm(Q, ev_y) for a, Q in arms.items()}
    return out

def dm_test(loss_a, loss_b):
    d = np.asarray(loss_a) - np.asarray(loss_b)
    T = len(d); dbar = d.mean()
    v = np.var(d, ddof=1)
    if v <= 0 or T < 8: return 0.0, 1.0
    stat = dbar / np.sqrt(v/T)
    p = 2*(1 - stats.t.cdf(abs(stat), df=T-1))
    return float(stat), float(p)

def main():
    t0 = time.time()
    series = load_all()
    names = list(series.keys())
    meta = {n: dict(dataset=series[n][1], length=int(len(series[n][0])),
                    nonstat=nonstationarity_score(series[n][0]),
                    natural_nonstat=series[n][1] in NATURAL_NONSTATIONARY)
            for n in names}

    results = {}
    for mk_name in MODELS:
        kind = "gbm" if mk_name == "gbm_quantile" else "chronos"
        print(f"\n### MODEL {mk_name} ({kind}) ###", flush=True)
        tload = time.time()
        model = GBMQuantile() if kind == "gbm" else ChronosModel(mk_name)
        if kind == "chronos":
            print(f"  loaded in {time.time()-tload:.1f}s", flush=True)
        results[mk_name] = {}
        for n in names:
            ts = time.time()
            if kind == "gbm":
                model = GBMQuantile()
            r = run_series(kind, model, n, series[n][0])
            if r is None:
                print(f"  SKIP {n} (too short)"); continue
            results[mk_name][n] = r
            print(f"  {n:16s} done ({time.time()-ts:.1f}s)", flush=True)
    print(f"\nALL MODELS done in {time.time()-t0:.1f}s", flush=True)

    good = {m: [n for n in results[m]] for m in MODELS}

    def gmean_ratio(model, regime, arm, base, key):
        """geometric-mean ratio arm/base over series (scale-free)."""
        rs = []
        for n in good[model]:
            b = results[model][n][regime][base][key]; a = results[model][n][regime][arm][key]
            if b > 0: rs.append(a/b)
        return float(np.exp(np.mean(np.log(rs)))) if rs else float("nan")

    def mean_key(model, regime, arm, key):
        return float(np.mean([results[model][n][regime][arm][key] for n in good[model]]))

    def winrate(model, regime, arm, base, key, lower_better=True):
        w = []
        for n in good[model]:
            a = results[model][n][regime][arm][key]; b = results[model][n][regime][base][key]
            w.append(a < b if lower_better else a > b)
        return float(np.mean(w))

    def wilcoxon_logratio(model, regime, arm, base, key):
        """Wilcoxon signed-rank across series on log(arm/base). p<.05 & median<0 => arm better."""
        lr = []
        for n in good[model]:
            a = results[model][n][regime][arm][key]; b = results[model][n][regime][base][key]
            if a > 0 and b > 0: lr.append(np.log(a/b))
        lr = np.array(lr)
        if len(lr) < 6 or np.allclose(lr, 0): return dict(p=1.0, median=float(np.median(lr)) if len(lr) else 0.0, n=len(lr))
        try: stat, p = stats.wilcoxon(lr)
        except Exception: p = 1.0
        return dict(p=float(p), median=float(np.median(lr)), n=len(lr))

    def dm_summary(model, regime, arm, base):
        """per-series DM on per-step pinball loss; count sig better/worse."""
        nb = nw = 0
        for n in good[model]:
            la = results[model][n][regime][arm]["_pb_steps"]
            lb = results[model][n][regime][base]["_pb_steps"]
            stat, p = dm_test(la, lb)
            if p < 0.05 and stat < 0: nb += 1
            elif p < 0.05 and stat > 0: nw += 1
        return dict(sig_better=nb, sig_worse=nw, n=len(good[model]))

    agg = {}
    for m in MODELS:
        agg[m] = {}
        for rg in REGIMES:
            rows = {}
            for a in ARMS:
                rows[a] = dict(
                    cov80=mean_key(m,rg,a,"cov80"),
                    cov_avg=mean_key(m,rg,a,"cov_avg"),
                    cal_err=mean_key(m,rg,a,"cal_err"),
                    wink_rel_inc=gmean_ratio(m,rg,a,"4_INCUMBENT","wink_avg"),
                    pin_rel_inc=gmean_ratio(m,rg,a,"4_INCUMBENT","pinball"),
                    crps_rel_inc=gmean_ratio(m,rg,a,"4_INCUMBENT","crps"),
                    msiw_rel_inc=gmean_ratio(m,rg,a,"4_INCUMBENT","msiw_avg"),
                    wink_rel_nat=gmean_ratio(m,rg,a,"0_NATIVE","wink_avg"),
                    pin_rel_nat=gmean_ratio(m,rg,a,"0_NATIVE","pinball"),
                    crps_rel_nat=gmean_ratio(m,rg,a,"0_NATIVE","crps"),
                )
            agg[m][rg] = rows

    comp = {}
    for m in MODELS:
        comp[m] = {}
        for rg in REGIMES:
            c = {}
            for key in ["wink_avg","pinball","crps"]:
                c[f"NATIVE_vs_INCUMBENT.{key}"] = dict(
                    winrate=winrate(m,rg,"0_NATIVE","4_INCUMBENT",key),
                    wilcoxon=wilcoxon_logratio(m,rg,"0_NATIVE","4_INCUMBENT",key))
            for key in ["wink_avg","pinball","crps"]:
                c[f"ACI_vs_INCUMBENT.{key}"] = dict(
                    winrate=winrate(m,rg,"2_ONLINE_ACI","4_INCUMBENT",key),
                    wilcoxon=wilcoxon_logratio(m,rg,"2_ONLINE_ACI","4_INCUMBENT",key))
            for key in ["wink_avg","pinball","crps"]:
                c[f"ACI_vs_NATIVE.{key}"] = dict(
                    winrate=winrate(m,rg,"2_ONLINE_ACI","0_NATIVE",key),
                    wilcoxon=wilcoxon_logratio(m,rg,"2_ONLINE_ACI","0_NATIVE",key),
                    dm=dm_summary(m,rg,"2_ONLINE_ACI","0_NATIVE"))
            for key in ["wink_avg","pinball","crps"]:
                c[f"PID_vs_NATIVE.{key}"] = dict(
                    winrate=winrate(m,rg,"3_PID","0_NATIVE",key),
                    wilcoxon=wilcoxon_logratio(m,rg,"3_PID","0_NATIVE",key))
            for key in ["wink_avg","pinball"]:
                c[f"PID_vs_ACI.{key}"] = dict(
                    winrate=winrate(m,rg,"3_PID","2_ONLINE_ACI",key),
                    wilcoxon=wilcoxon_logratio(m,rg,"3_PID","2_ONLINE_ACI",key))
            c["ISO_vs_NATIVE.crps"] = dict(
                winrate=winrate(m,rg,"1_ISOTONIC","0_NATIVE","crps"),
                wilcoxon=wilcoxon_logratio(m,rg,"1_ISOTONIC","0_NATIVE","crps"))
            comp[m][rg] = c

    def ptable(m, rg):
        A = agg[m][rg]
        print(f"\n  [{m} | {rg}]  ratios are geo-mean vs INCUMBENT ( <1 beats incumbent )")
        print(f"  {'arm':<13}{'cov80':>7}{'covavg':>7}{'calErr':>7}"
              f"{'Wnk/inc':>8}{'Pin/inc':>8}{'CRP/inc':>8}{'MSIW/inc':>9}"
              f"{'Wnk/nat':>8}{'Pin/nat':>8}{'CRP/nat':>8}")
        for a in ARMS:
            r = A[a]
            print(f"  {a:<13}{r['cov80']:>7.3f}{r['cov_avg']:>7.3f}{r['cal_err']:>7.3f}"
                  f"{r['wink_rel_inc']:>8.3f}{r['pin_rel_inc']:>8.3f}{r['crps_rel_inc']:>8.3f}"
                  f"{r['msiw_rel_inc']:>9.3f}{r['wink_rel_nat']:>8.3f}{r['pin_rel_nat']:>8.3f}"
                  f"{r['crps_rel_nat']:>8.3f}")

    print("\n" + "="*100)
    print("FULL SUITE RESULTS")
    print("="*100)
    for m in MODELS:
        print(f"\n{'#'*90}\n# {m}   (series: {len(good[m])})\n{'#'*90}")
        for rg in REGIMES:
            ptable(m, rg)

    def pcomp(m, rg, tag):
        c = comp[m][rg][tag]
        w = c["wilcoxon"]
        s = f"    {tag:28s} win={c['winrate']:.0%} wilcoxon p={w['p']:.3g} medlogr={w['median']:+.3f}"
        if "dm" in c: s += f"  DM(better/worse/n)={c['dm']['sig_better']}/{c['dm']['sig_worse']}/{c['dm']['n']}"
        print(s)

    print("\n" + "="*100)
    print("PAIRED SIGNIFICANCE (across series)  -- medlogr<0 => first arm better; win=% series first<second")
    print("="*100)
    for m in MODELS:
        for rg in REGIMES:
            print(f"\n  [{m} | {rg}]")
            for tag in ["NATIVE_vs_INCUMBENT.crps","ACI_vs_INCUMBENT.crps",
                        "ACI_vs_NATIVE.wink_avg","ACI_vs_NATIVE.pinball","ACI_vs_NATIVE.crps",
                        "PID_vs_NATIVE.pinball","PID_vs_ACI.pinball","ISO_vs_NATIVE.crps"]:
                pcomp(m, rg, tag)

    i_flags = {}
    for m in MODELS:
        ok = True
        for rg in ["VIS","HID"]:
            for key in ["crps","wink_avg"]:
                cc = comp[m][rg][f"NATIVE_vs_INCUMBENT.{key}"]
                ok = ok and (cc["winrate"] >= 0.66 and cc["wilcoxon"]["p"] < 0.05
                             and cc["wilcoxon"]["median"] < 0)
        i_flags[m] = ok
    Q1_ROBUST = all(i_flags.values())

    def online_beats_native(m, rg):
        res = {}
        for ctrl in ["ACI","PID"]:
            good_all = True
            for key in ["pinball","crps"]:
                cc = comp[m][rg][f"{ctrl}_vs_NATIVE.{key}"]
                good_all = good_all and (cc["winrate"] >= 0.66 and cc["wilcoxon"]["p"] < 0.05
                                         and cc["wilcoxon"]["median"] < 0)
            res[ctrl] = good_all
        return res
    ii_hid = {m: online_beats_native(m, "HID") for m in MODELS}
    ii_vis = {m: online_beats_native(m, "VIS") for m in MODELS}
    FMs = ["chronos-bolt-small","chronos-bolt-base"]
    Q2_HID = all(ii_hid[m]["ACI"] or ii_hid[m]["PID"] for m in FMs)
    Q2_VIS = all(ii_vis[m]["ACI"] or ii_vis[m]["PID"] for m in FMs)

    verdict = dict(
        Q1_keep_shape_robust=bool(Q1_ROBUST),
        Q1_per_model=i_flags,
        Q2_online_beats_native_HID=bool(Q2_HID),
        Q2_online_beats_native_VIS=bool(Q2_VIS),
        Q2_hid_detail=ii_hid, Q2_vis_detail=ii_vis,
    )

    print("\n" + "="*100)
    print("VERDICT")
    print("="*100)
    print(f"  (i)  keep-shape > discard-shape ROBUST across models/datasets/shift : {Q1_ROBUST}")
    for m in MODELS: print(f"         {m:20s}: {i_flags[m]}")
    print(f"  (ii) ONLINE recalibration beats NATIVE-RAW on proper scores under HID (FMs): {Q2_HID}")
    print(f"         HID detail: " + "; ".join(f"{m.split('-')[-1]}:ACI={ii_hid[m]['ACI']},PID={ii_hid[m]['PID']}" for m in MODELS))
    print(f"  (ii) ONLINE beats NATIVE-RAW under VIS (FMs): {Q2_VIS}")
    print(f"         VIS detail: " + "; ".join(f"{m.split('-')[-1]}:ACI={ii_vis[m]['ACI']},PID={ii_vis[m]['PID']}" for m in MODELS))

    def _py(o):
        if isinstance(o,(np.bool_,)): return bool(o)
        if isinstance(o,(np.floating,)): return float(o)
        if isinstance(o,(np.integer,)): return int(o)
        if isinstance(o,np.ndarray): return o.tolist()
        return str(o)
    slim = {}
    for m in results:
        slim[m] = {}
        for n in results[m]:
            slim[m][n] = {rg: {a: {k:v for k,v in results[m][n][rg][a].items() if k!="_pb_steps"}
                               for a in results[m][n][rg]} for rg in results[m][n]}
    payload = dict(
        config=dict(models=MODELS, arms=ARMS, regimes=REGIMES, context=CONTEXT,
                    n_cal=N_CAL, n_eval=N_EVAL, gamma=GAMMA, tau=TAU.tolist(),
                    central=CENTRAL, mean_shift_k=MEAN_SHIFT_K, noise_k=NOISE_K,
                    trend_k=TREND_K, shock_k=SHOCK_K, pid=dict(kp=PID_KP,ki=PID_KI,kd=PID_KD),
                    gbm_lags=GBM_LAGS),
        series_meta=meta,
        aggregate=agg,
        comparisons=comp,
        per_series=slim,
        verdict=verdict,
        runtime_s=round(time.time()-t0,1),
    )
    with open(os.path.join(HERE,"full_results.json"),"w") as f:
        json.dump(payload, f, indent=2, default=_py)
    print(f"\nsaved -> {os.path.join(HERE,'full_results.json')}  ({time.time()-t0:.1f}s)")

if __name__ == "__main__":
    main()
