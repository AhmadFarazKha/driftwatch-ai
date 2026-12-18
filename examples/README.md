# Bundled example data (synthetic)

`reference.csv` and `current.csv` are **synthetic, seeded data generated
for this project** by `driftwatch/sample.py` — no real users, customers or
production records. Regenerate byte-identical copies any time with:

```bash
python3 -m driftwatch sample --out-dir examples
```

Design: 2,000 rows per side, 8 columns. `age_years`, `session_minutes` and
`device_type` are stable; `plan_tier` shifts moderately; `region`,
`income_usd` (plus a missing-rate jump), `credit_score` and
`model_prediction_prob` drift strongly — so STABLE / WATCH / DRIFT verdicts
are all exercised.
