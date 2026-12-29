from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

CATEGORY_PARAMS: dict[str, tuple[float, float]] = {
    "groceries": (8000.0, 800.0),
    "bills": (6500.0, 500.0),
    "dining": (3500.0, 600.0),
    "transport": (2800.0, 400.0),
}


def generate_monthly_spend(
    output_path: Path = Path("data/monthly_spend.csv"),
    seed: int = 42,
    periods: int = 24,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2025-01-01", periods=periods, freq="MS")
    rows: list[dict[str, object]] = []

    for m in months:
        month_str = m.strftime("%Y-%m")
        for category, (mean_val, std_val) in CATEGORY_PARAMS.items():
            spend = max(0.0, float(rng.normal(mean_val, std_val)))
            rows.append(
                {
                    "month": month_str,
                    "category": category,
                    "spend": round(spend, 2),
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    out = generate_monthly_spend()
    print(f"Wrote {len(out)} rows to data/monthly_spend.csv")
