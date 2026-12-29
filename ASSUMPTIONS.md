# Assumptions

1. **Synthetic data:** All generated monthly spend rows are synthetic and used solely for modeling, testing, and prototyping.
2. **Regular spending patterns:** Category outlays follow repeatable monthly baselines and mild seasonal/noise fluctuations rather than abrupt structural shocks.
3. **Privacy control:** No account numbers, customer IDs, names, or raw merchant narratives are stored or fed into the forecaster; aggregates use only `month`, `category`, and `spend`.
4. **Fixed taxonomy:** Categories (`groceries`, `bills`, `dining`, `transport`) remain consistent across history and forecast horizons.
5. **Calendar completeness:** Each month start (`YYYY-MM`) has a single recorded observation per category with no missing gaps or currency mismatches.
6. **Decision-aid role:** Forecasts inform budgeting and reserve planning, with human review required for large commitments or anomalies.
