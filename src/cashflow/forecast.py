from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data/monthly_spend.csv")
LAG_COLS = ["lag_1", "lag_2", "lag_3", "rolling_mean_3", "month_num"]
FEATURE_COLS = ["category", *LAG_COLS]


def prepare_lagged_frame(df: pd.DataFrame) -> pd.DataFrame:
    required = {"month", "category", "spend"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out["month_dt"] = pd.to_datetime(
        out["month"].astype(str) + "-01", format="%Y-%m-%d"
    )
    out = out.sort_values(["category", "month_dt"]).reset_index(drop=True)

    grp = out.groupby("category")["spend"]
    out["lag_1"] = grp.shift(1)
    out["lag_2"] = grp.shift(2)
    out["lag_3"] = grp.shift(3)
    out["rolling_mean_3"] = grp.transform(
        lambda s: s.shift(1).rolling(3, min_periods=3).mean()
    )
    out["month_num"] = out["month_dt"].dt.month
    return out


def time_ordered_split(
    df: pd.DataFrame,
    test_months: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    frame = prepare_lagged_frame(df)
    months = sorted(frame["month_dt"].unique())
    if len(months) <= test_months + 3:
        raise ValueError("Not enough months for lagged features plus holdout split.")

    cutoff_dt = months[-test_months]
    train_df = frame[frame["month_dt"] < cutoff_dt].dropna(subset=LAG_COLS).copy()
    test_df = frame[frame["month_dt"] >= cutoff_dt].dropna(subset=LAG_COLS).copy()
    return train_df, test_df, cutoff_dt


def fit_lag_regressor(train_df: pd.DataFrame) -> Pipeline:
    prep = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["category"],
            ),
            ("num", "passthrough", LAG_COLS),
        ]
    )
    model = Pipeline(
        steps=[
            ("prep", prep),
            (
                "reg",
                HistGradientBoostingRegressor(
                    max_depth=3,
                    learning_rate=0.08,
                    max_iter=150,
                    min_samples_leaf=5,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(train_df[FEATURE_COLS], train_df["spend"].astype(float))
    return model


def run_evaluation(
    csv_path: Path = DATA_PATH,
    test_months: int = 6,
) -> dict[str, object]:
    raw_df = pd.read_csv(csv_path)
    full_lagged = prepare_lagged_frame(raw_df)
    train_df, test_df, cutoff_dt = time_ordered_split(raw_df, test_months=test_months)

    model = fit_lag_regressor(train_df)

    scored = test_df.copy()
    scored["baseline_pred"] = scored["rolling_mean_3"]
    scored["model_pred"] = model.predict(scored[FEATURE_COLS])

    scored["baseline_abs_err"] = (scored["spend"] - scored["baseline_pred"]).abs()
    scored["model_abs_err"] = (scored["spend"] - scored["model_pred"]).abs()

    # Error-based uncertainty bounds from test residuals (symmetric MAE + empirical P10/P90).
    residuals = scored["spend"] - scored["model_pred"]
    mae_model = float(mean_absolute_error(scored["spend"], scored["model_pred"]))
    mae_base = float(mean_absolute_error(scored["spend"], scored["baseline_pred"]))
    q10, q90 = np.quantile(residuals, [0.10, 0.90])

    scored["lower_mae"] = scored["model_pred"] - mae_model
    scored["upper_mae"] = scored["model_pred"] + mae_model
    scored["lower_q10"] = scored["model_pred"] + q10
    scored["upper_q90"] = scored["model_pred"] + q90

    by_category = (
        scored.groupby("category", as_index=False)
        .agg(
            baseline_mae=("baseline_abs_err", "mean"),
            model_mae=("model_abs_err", "mean"),
            mean_spend=("spend", "mean"),
        )
        .sort_values("model_mae", ascending=False)
        .round(2)
    )

    worst_months = (
        scored.assign(abs_err=scored["model_abs_err"])
        .sort_values("abs_err", ascending=False)[
            ["month", "category", "spend", "baseline_pred", "model_pred", "abs_err"]
        ]
        .head(8)
        .round(2)
    )

    return {
        "cutoff_month": pd.Timestamp(cutoff_dt).strftime("%Y-%m"),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "baseline_mae": round(mae_base, 2),
        "model_mae": round(mae_model, 2),
        "q10_residual": round(float(q10), 2),
        "q90_residual": round(float(q90), 2),
        "by_category": by_category,
        "worst_months": worst_months,
        "scored_test": scored,
        "full_lagged": full_lagged,
        "model": model,
    }


def main() -> None:
    res = run_evaluation()
    print(
        f"Holdout from {res['cutoff_month']} | Train={res['train_rows']} Test={res['test_rows']}"
    )
    print(
        f"Overall MAE -> Baseline: {res['baseline_mae']} | Lag Regressor: {res['model_mae']}"
    )
    print(f"Residual band (P10..P90): [{res['q10_residual']}, {res['q90_residual']}]")
    print("\nBy category:")
    print(res["by_category"].to_string(index=False))
    print("\nWorst predictions:")
    print(res["worst_months"].to_string(index=False))


if __name__ == "__main__":
    main()
