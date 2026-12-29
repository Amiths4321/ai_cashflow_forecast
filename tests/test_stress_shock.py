import pandas as pd

from src.cashflow.forecast import run_evaluation


def test_shock_surfaces_in_worst_predictions(tmp_path):
    dates = pd.date_range("2025-01-01", periods=18, freq="MS")
    rows = []
    for i, d in enumerate(dates):
        month = d.strftime("%Y-%m")
        groc = 8000.0 + (i % 2) * 150.0
        bills = 6000.0
        dining = 3200.0
        # Inject an abrupt inflation / holiday shock in the final holdout month.
        if i == len(dates) - 1:
            groc *= 2.5
            bills *= 1.8
        rows.append({"month": month, "category": "groceries", "spend": groc})
        rows.append({"month": month, "category": "bills", "spend": bills})
        rows.append({"month": month, "category": "dining", "spend": dining})

    csv_path = tmp_path / "monthly_spend.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = run_evaluation(csv_path=csv_path, test_months=6)
    worst = res["worst_months"]

    assert not worst.empty
    top_row = worst.iloc[0]
    assert top_row["month"] == dates[-1].strftime("%Y-%m")
    assert top_row["category"] == "groceries"
