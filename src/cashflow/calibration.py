from __future__ import annotations

import numpy as np
import pandas as pd

from src.cashflow.forecast import FEATURE_COLS, fit_lag_regressor


def rolling_origin_residuals(
    train_df: pd.DataFrame,
    min_train_months: int = 6,
    step_months: int = 1,
) -> np.ndarray:
    """Collect strictly out-of-fold validation residuals inside train_df."""
    ordered = train_df.sort_values(["month_dt", "category"]).reset_index(drop=True)
    months = sorted(ordered["month_dt"].unique())
    residuals: list[np.ndarray] = []

    for idx in range(min_train_months, len(months), step_months):
        val_month = months[idx]
        fold_train = ordered[ordered["month_dt"] < val_month]
        fold_val = ordered[ordered["month_dt"] == val_month]
        if fold_train.empty or fold_val.empty:
            continue

        model = fit_lag_regressor(fold_train)
        preds = model.predict(fold_val[FEATURE_COLS])
        actuals = fold_val["spend"].to_numpy(dtype=float)
        residuals.append(actuals - preds)

    if not residuals:
        return np.array([], dtype=float)
    return np.concatenate(residuals)


def attach_calibrated_bounds(
    scored_test: pd.DataFrame,
    train_df: pd.DataFrame,
    fallback_mae: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Attach leak-free MAE and P10/P90 bounds derived from inner CV residuals."""
    oof_res = rolling_origin_residuals(train_df)
    out = scored_test.copy()

    if oof_res.size >= 4:
        cal_mae = float(np.mean(np.abs(oof_res)))
        q10, q90 = [float(v) for v in np.quantile(oof_res, [0.10, 0.90])]
        source = "rolling_oof"
    else:
        cal_mae = float(fallback_mae)
        q10, q90 = -cal_mae, cal_mae
        source = "fallback_mae"

    out["cal_lower_mae"] = out["model_pred"] - cal_mae
    out["cal_upper_mae"] = out["model_pred"] + cal_mae
    out["cal_lower_q10"] = out["model_pred"] + q10
    out["cal_upper_q90"] = out["model_pred"] + q90

    meta = {
        "source": source,
        "oof_count": int(oof_res.size),
        "cal_mae": round(cal_mae, 2),
        "q10": round(q10, 2),
        "q90": round(q90, 2),
    }
    return out, meta
