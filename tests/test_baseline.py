import pandas as pd

from src.cashflow.baseline import compute_rolling_baseline


def test_rolling_baseline_no_leakage_and_metrics():
    rows = []
    for i in range(12):
        m = f"2025-{i + 1:02d}"
        rows.append({"month": m, "category": "groceries", "spend": 8000.0 + i * 100})
        rows.append({"month": m, "category": "bills", "spend": 6000.0})
    df = pd.DataFrame(rows)

    res = compute_rolling_baseline(df, window=3, horizon_months=4)
    assert res["cutoff_month"] == "2025-09"
    assert res["mae"] >= 0.0
    assert len(res["predictions"]) == 8
