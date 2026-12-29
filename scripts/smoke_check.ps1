$ErrorActionPreference = "Stop"

if (Test-Path ".venv\Scripts\Activate.ps1") {
    . ".venv\Scripts\Activate.ps1"
}

if (-not (Test-Path "data\monthly_spend.csv")) {
    python -m src.cashflow.make_data
}

python -m pytest -v
python -m src.cashflow.forecast
python -c "import streamlit, src.cashflow.forecast as f; r = f.run_evaluation(); assert r['test_rows'] > 0; print('Smoke check OK:', r['baseline_mae'], r['model_mae'])"
