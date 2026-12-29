from __future__ import annotations

from pathlib import Path

import pandas as pd


def compute_three_month_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a strictly past 3-month trailing-average forecast per category."""
    required = {"month", "category", "spend"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out["month_dt"] = pd.to_datetime(
        out["month"].astype(str) + "-01", format="%Y-%m-%d"
    )
    out = out.sort_values(["category", "month_dt"]).reset_index(drop=True)

    # shift(1) guarantees month t never uses its own spend or any future month.
    out["forecast_3m"] = out.groupby("category")["spend"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=3).mean()
    )
    out["abs_error"] = (out["spend"] - out["forecast_3m"]).abs()
    return out


def mae_by_category(scored_df: pd.DataFrame) -> pd.Series:
    """Return Mean Absolute Error per category over rows with a valid 3-month forecast."""
    valid = scored_df.dropna(subset=["forecast_3m"])
    return valid.groupby("category")["abs_error"].mean().sort_values(ascending=False)


def main() -> None:
    csv_path = Path("data/monthly_spend.csv")
    df = pd.read_csv(csv_path)

    scored = compute_three_month_baseline(df)
    per_cat_mae = mae_by_category(scored)

    print("3-Month Average Baseline MAE by Category:")
    for category, mae in per_cat_mae.items():
        print(f"  {category}: {mae:.2f}")

    overall_mae = scored.dropna(subset=["forecast_3m"])["abs_error"].mean()
    print(f"Overall MAE: {overall_mae:.2f}")


if __name__ == "__main__":
    main()
