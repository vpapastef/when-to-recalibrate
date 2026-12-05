# When to Recalibrate — analysis-ready series

Every series this paper evaluates, in the exact form the evaluation consumes.
Nothing here needs to be fetched or reconstructed from an upstream archive: the
tables in the paper are reproducible from these files plus the code.

## Layout

```
series/<name>.csv    159 files, one per series
manifest.csv         series, collection, n_points, in_matched_47, sigma_epsilon, sigma_y
```

Each `series/<name>.csv` has 744 rows and three columns:

| column | meaning |
|---|---|
| `t` | position in the window, 0 to 743 |
| `y` | the observed value, full double precision |
| `window` | `context` (t 0–383), `calibration` (384–503), `evaluation` (504–743) |

The three windows are the pipeline's own split: the context conditions the
forecaster, the calibration window supplies the pre-shift statistic, and the
evaluation window is scored. `CONTEXT + N_CAL + N_EVAL = 384 + 120 + 240 = 744`.

## Samples

`in_matched_47 = 1` marks the 47-series matched-protocol sample, on which every
forecaster including TimesFM-2.5 and Chronos-T5 is run. All 159 rows form the
expanded sample, used for the four Chronos-Bolt heads and the LightGBM
reference. The matched sample is a strict subset, so the matched results are a
sub-analysis of the expanded ones rather than a separate experiment.

## Per-series scales

`sigma_epsilon` and `sigma_y` are the two scales that define the injected
regimes. Both are measured on the calibration window only, never on the
evaluation window:

- `sigma_epsilon = std(diff(y[384:504]))` — the innovation scale
- `sigma_y = std(y[384:504])` — the level scale

They are reproduced in the manifest so the regimes can be rebuilt without
rerunning the loader.

## Selection rule

Series are selected by a fixed deterministic rule, not sampled.

| collection | expanded (159) | matched (47) |
|---|---|---|
| ETTh1, ETTh2, ETTm1, ETTm2 | all 7 channels of each file | `OT, HUFL, MUFL, LUFL` (h1, h2); `OT, HUFL, MUFL` (m1, m2) |
| electricity | every tenth column, 10 to 320 | columns 10, 60, 110, 160, 210, 260, 310 |
| traffic | the 30 columns of largest standard deviation | the 6 of largest standard deviation |
| solar | the 20 columns of largest standard deviation | the 4 of largest standard deviation |
| exchange_rate | all 8 | all 8 |
| nn5_daily | series 0 to 20 | series 0, 5, 10, 20 |
| monash_weather | 20 series at fixed indices | series 0, 3, 10, 20 |

Standard deviation for `traffic` is computed over the first 4000 rows and for
`solar` over the first 8000, so the choice does not depend on the evaluation
window. This criterion biases those two collections toward high-variance
series; it is the only non-arbitrary criterion in the set, and the paper says so.

## Preprocessing

All of it, in order:

1. Read the series from the original archive (see Sources).
2. For `monash_weather` only, drop non-finite entries. No other collection
   contains them; `nn5_daily` is taken from the without-missing-values release.
3. Keep the last 744 points. Series shorter than 744 are not evaluated; none of
   the 159 is.

No scaling, no differencing, no detrending, no imputation beyond step 2, and no
outlier removal. Values are written at full double precision, so the files round-trip
exactly.

## Sources

The originals, for provenance rather than for use:

- ETTh1, ETTh2, ETTm1, ETTm2 — the ETT collection
- electricity, traffic, exchange_rate, solar — the UCI / LSTNet multivariate sets
- nn5_daily, monash_weather — the Monash Time Series Forecasting Archive
  (Godahewa et al., 2021)

## Regenerating

```
DATA_DIR=/path/to/original/archives python3 export_data.py data_release
```

reproduces this directory exactly from the originals.
