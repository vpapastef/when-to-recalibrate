# When to Recalibrate — code and per-series results

Code and per-series results accompanying the paper *When to Recalibrate: A
Pre-Shift Diagnostic for Online Conformal Recalibration of Foundation-Model
Forecast Intervals*.

The rule decides, **per time series and before the shift**, whether to apply
online conformal recalibration (ACI / Conformal-PID) to a forecaster's native
quantile intervals, using a pre-shift statistic (the *online-gap*). This
repository contains the evaluation pipeline, the reanalysis scripts, and the
cached per-series results that reproduce every table in the paper.

## Layout

```
suite.py, data.py            # evaluation pipeline (forecasters, regimes, arms, metrics)
data_expanded.py             # loader for the 159-series expanded sample
full_results.json            # per-series results for the base heads (Chronos-Bolt small/base, TimesFM, GBM)
data_release/                # every evaluated series as the pipeline consumes it (see its README)
export_data.py, release.py   # rebuild data_release/ from the originals; read it back
analysis/
  *.py                       # analysis + reanalysis scripts (see "Reproducing the tables")
  extra_heads_results.json   # Chronos-Bolt tiny/mini
  t5_ctx128_results.json     # cross-family Chronos-T5-tiny (context 128)
  perstep_results.json       # per-step pinball losses (for the online-aggregation baseline)
```

Paths are resolved relative to the repository root, so the scripts run from a
fresh checkout with no configuration.

## Requirements

- Reanalysis (reproduces the tables from the cached `*.json` and
  `data_release/`): `pip install -r requirements.txt`.
- Re-running the forecasters from scratch additionally needs `torch`,
  `chronos-forecasting`, `timesfm` and `lightgbm`.

## Reproducing the tables (no re-run needed)

Run from the repository root. Scripts read the cached `*.json` and print the
numbers used in the paper.

| Script | Produces |
|---|---|
| `python3 analysis/make_tables.py` | Predictability and payoff tables, as LaTeX |
| `python3 analysis/clustered_inference.py` | Within-collection correlation, cluster bootstrap, within-collection permutation test |
| `python3 analysis/confound_check.py` | Partial correlation controlling for series scale (needs `DATA_DIR`) |
| `python3 analysis/gate_uncertainty.py` | Per-head regret with bootstrap intervals and paired tests |
| `python3 analysis/absolute_magnitude.py` | Absolute shift-time CRPS behind the normalized regret |
| `python3 analysis/supervision_ablation.py` | Fixed, leave-one-series-out and leave-one-dataset-out thresholds |
| `python3 analysis/recalibrator_transfer.py` | The same rule under ACI, Conformal-PID and isotonic |
| `python3 analysis/expanded_analysis.py` | Expanded-run results, learning-rate and shift-realization sensitivity |
| `python3 analysis/coverage_and_width.py` | Interval coverage and width under shift |
| `python3 analysis/regime_split.py` | The two injected regimes separately |
| `python3 analysis/natural_drift.py` | Un-injected early-to-late window analysis |
| `python3 analysis/natural_drift_check.py` | Whether the un-injected window drifts (needs `DATA_DIR`) |
| `python3 analysis/overadaptation_probe.py` | Trajectory summaries of the adapted quantile level (needs `DATA_DIR`) |
| `python3 analysis/overadaptation_separation.py` | Whether those summaries separate the cells where gating pays |
| `python3 analysis/online_aggregation_baseline.py` | Gate against online two-expert aggregation |
| `python3 analysis/signal_robustness.py` | Alternative pre-shift signals |
| `python3 analysis/coverage_and_significance.py` | Pooled within-head significance |
| `python3 analysis/mechanism.py` | Across-head association between benefit and predictability |
| `python3 analysis/cross_family_t5.py` | Chronos-T5 at context 128 |
| `python3 analysis/main_results.py` | Per-head results under the matched protocol |

`gate_feasibility.py`, `robustness_single_head.py` and `robustness_across_heads.py`
are the earlier single-head and across-head passes.

`analysis/_gate.py` holds the loader and the gate primitives the others import.

Cached results: `full_results.json` and `analysis/extra_heads_results.json`
(matched protocol, 47 series), `analysis/t5_ctx128_results.json` (Chronos-T5 at
context 128), `analysis/expanded_results.json` (159 series, three ACI learning
rates), `analysis/multiseed_results.json` (two further shift realizations),
`analysis/perstep_results.json` (per-step pinball losses),
`analysis/overadaptation_probe.json` and `analysis/natural_drift_flags.json`.

## Regenerating the per-series results (re-run the forecasters)

These re-run the native-quantile forecasters and rewrite the `*.json` (each keeps
per-series CRPS; `run_perstep_losses.py` additionally keeps per-step pinball):

- `run_expanded.py` — any registry, several shift realizations and ACI learning
  rates → `expanded_results.json`, `multiseed_results.json`
- `run_bolt_tiny_mini.py` — Chronos-Bolt tiny/mini → `extra_heads_results.json`
- `run_chronos_t5.py`   — Chronos-T5-tiny at context 128 → `t5_ctx128_results.json`
- `run_perstep_losses.py`     — all heads, keeping per-step pinball → `perstep_results.json`

## Method summary

- **Signal:** the *online-gap*, the CRPS improvement recalibration yields on a
  stationary window, computed entirely before the shift.
- **Rule:** recalibrate a series iff its online-gap is positive. No threshold is
  fitted and no shift-time outcomes are needed for the per-series decision.
  Learned leave-one-series-out and leave-one-dataset-out thresholds are reported
  as ablations.
- **Scoring:** normalized CRPS regret against the per-series oracle
  `min(raw, recalibrated)`, with bootstrap intervals and paired tests.
- **Inference:** series are grouped into ten collections, and the association is
  reported within collections as well as over series, because series drawn from
  the same multivariate source are not independent.
