# Cashflow Forecast — Summary Report

## Problem
Help budget owners and finance leads forecast monthly category spend to set liquidity buffers, discretionary caps, and bill reserves.

## Assumptions
- Synthetic, fixed-seed monthly spend with regular category patterns.
- No PII, account numbers, or raw merchant text in inputs or logs.
- Time-ordered holdout (last 6 months) prevents future leakage.

## Results
- Evaluated 3-month rolling-mean baseline vs. lagged `HistGradientBoostingRegressor` on strictly prior lags (`lag_1..lag_3`, `rolling_mean_3`, `month_num`).
- Added symmetric `±MAE` and empirical `P10–P90` residual uncertainty bounds and ranked worst category-month misses.

## Controls
- `pytest` checks in `tests/test_forecast.py` verify split boundaries and invariance to future test-spend mutations.
- Outputs remain a planning aid requiring human review for large commitments or shocks.

## Limitations
- Synthetic stationary series lacks real inflation regimes, holiday spikes, and multi-currency FX.
- Small sample sizes widen empirical residual bands.
