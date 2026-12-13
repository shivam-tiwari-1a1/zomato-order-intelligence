# Model Card — Delivery-Time (ETA) Regression Model

- **Model artefact:** `models/eta_pipeline.joblib` (scikit-learn `Pipeline` with `FunctionTransformer(build_features)` + `ColumnTransformer` + tuned `XGBRegressor`).
- **Intended use:** Predict continuous order delivery time (`delivery_time_min`) at checkout so customers see a reliable delivery estimate.
- **Training & evaluation data:** Stratified 80/20 split of cleaned synthetic order records (`data/train.csv`, `n=9,568`; `data/test.csv`, `n=2,392`).
- **Key features:** Trip distance (`distance_km`), kitchen preparation time (`prep_time_min`), active rider load (`rider_load`), weather condition, peak-hour indicator, cyclical hour (`sin`/`cos`), restaurant frequency encoding, and restaurant metadata (`rating`, `avg_prep_min`, `price_tier`, `cuisine`).
- **Limitations & ethical considerations:** Trained on synthetic data covering five Indian metro cities; error dispersion increases on long-distance (>7 km) and missing-distance orders. Never load `.joblib` artefacts from untrusted sources.