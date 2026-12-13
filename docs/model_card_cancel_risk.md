# Model Card — Cancellation-Risk Classifier

- **Model artefacts:** `models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.
- **Intended use:** Score incoming orders for cancellation probability (`cancelled == 1`) and trigger low-cost proactive confirmation calls (`INR 15` FP vs. `INR 120` FN).
- **Training & evaluation data:** Stratified 80/20 split of cleaned synthetic orders (`~6.5%` positive cancellation rate). Post-outcome columns (`refund_issued`, `delivery_time_min`) are strictly excluded to prevent target leakage.
- **Threshold policy:** Selected via out-of-fold cost minimization over `0.05..0.95` on training data only; never tuned on test data.
- **Limitations & fairness notes:** Higher flag rates occur on `cod` and heavy-rain orders due to higher underlying cancellation propensity; flags trigger confirmation outreach rather than automated order cancellation.