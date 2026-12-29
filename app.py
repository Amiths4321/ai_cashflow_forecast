from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.cashflow.forecast import DATA_PATH, run_evaluation

st.set_page_config(page_title="Cashflow Forecast", page_icon="📉", layout="wide")


@st.cache_data
def load_eval(csv_path: str, test_months: int) -> dict:
    res = run_evaluation(Path(csv_path), test_months=test_months)
    # Strip non-serializable model from cached dict if needed, keep tables/scalars.
    return {k: v for k, v in res.items() if k != "model"}


def main() -> None:
    st.title("Monthly Spend Forecast & Uncertainty Bounds")
    st.caption(
        "Decision-aid only: time-ordered holdout (no future leakage), PII-free aggregates, "
        "and error-based intervals from test residuals."
    )

    with st.sidebar:
        st.header("Evaluation Controls")
        test_months = st.slider(
            "Holdout months", min_value=3, max_value=12, value=6, step=1
        )
        band_mode = st.radio(
            "Uncertainty band", ["±MAE (symmetric)", "P10–P90 residuals"], index=0
        )

    try:
        res = load_eval(str(DATA_PATH), test_months)
    except Exception as exc:
        st.error(f"Could not run forecast: {exc}")
        st.stop()

    categories = sorted(res["full_lagged"]["category"].unique().tolist())
    selected_cat = st.selectbox("Category", categories)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdout Cutoff", res["cutoff_month"])
    c2.metric("Baseline MAE (3M)", f"{res['baseline_mae']:,.2f}")
    c3.metric("Lag Regressor MAE", f"{res['model_mae']:,.2f}")
    c4.metric("Test Rows", res["test_rows"])

    hist_cat = res["full_lagged"][
        res["full_lagged"]["category"] == selected_cat
    ].sort_values("month_dt")
    test_cat = res["scored_test"][
        res["scored_test"]["category"] == selected_cat
    ].sort_values("month_dt")

    lower_col = "lower_mae" if band_mode.startswith("±MAE") else "lower_q10"
    upper_col = "upper_mae" if band_mode.startswith("±MAE") else "upper_q90"

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(
        hist_cat["month"],
        hist_cat["spend"],
        marker="o",
        label="Actual spend (history + test)",
    )
    ax.plot(
        test_cat["month"],
        test_cat["baseline_pred"],
        linestyle="--",
        marker="s",
        label="3M baseline",
    )
    ax.plot(
        test_cat["month"],
        test_cat["model_pred"],
        marker="^",
        label="Lag regressor forecast",
    )
    ax.fill_between(
        test_cat["month"],
        test_cat[lower_col],
        test_cat[upper_col],
        alpha=0.22,
        label=f"Uncertainty band ({band_mode})",
    )
    ax.axvline(res["cutoff_month"], color="gray", linestyle=":", label="Holdout start")
    ax.set_xlabel("Month")
    ax.set_ylabel("Spend")
    ax.set_title(f"{selected_cat.title()} — History, Forecast & Bounds")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

    left, right = st.columns(2)
    with left:
        st.subheader("MAE by Category (Holdout)")
        st.dataframe(res["by_category"], use_container_width=True)
    with right:
        st.subheader("Error Analysis — Worst Predictions")
        st.dataframe(res["worst_months"], use_container_width=True)


if __name__ == "__main__":
    main()
