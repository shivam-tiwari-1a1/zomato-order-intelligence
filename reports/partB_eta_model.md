# Part B — Stage 1: Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Success Criterion

To give customers a delivery-time estimate they can trust, we frame ETA prediction as a supervised regression task predicting continuous `delivery_time_min` at order placement, evaluated by Root Mean Squared Error (RMSE, in minutes) so larger late-delivery errors are penalised quadratically.
- Mean baseline test RMSE: **14.7496 minutes**

- 30% reduction target threshold: **<= 10.3247 minutes**

- Chosen final model (`FINAL` in `experiments/experiment_log.csv`) test RMSE: **4.9673 minutes** (**66.32%** reduction vs. baseline; meets >=30% target: **True**)

## 2. Leakage Register and Feature Design

| Column / Feature | Status | Decision & Reason |
|---|---|---|
| `delivery_time_min` | Excluded | Target variable; unavailable at prediction time. |
| `cancelled` | Excluded | Post-order / outcome label; not known when showing initial ETA. |
| `refund_issued` | Excluded | Post-outcome financial action; leaks order completion/cancellation status. |
| `order_id` | Excluded | Row identifier with no generalisable predictive signal. |
| `prep_time_min` | Included (kept) | Included as an operational kitchen prep signal in this offline/batch pipeline; if live prep time is unconfirmed at checkout, serving can fall back to restaurant historical prep statistics. |
| `rider_load` | Included (kept) | Included as a dispatch congestion indicator in this pipeline; if live rider queue load is unavailable before assignment, serving can substitute city/hour congestion estimates. |

- `build_features(df, freq_counts)` runs as the first step (`FunctionTransformer`) of every saved pipeline using training-only `freq_counts` (no target information used).
- Linear design matrix rank check (with intercept): **33 / 33** (full column rank confirmed).

## 3. Linear Model, KNN (`k = 3..31`), and Regularisation

### Top 3 Linear Regression Coefficients (by Absolute Value, `drop='first'`)

| Feature | Coefficient (minutes vs. reference) |
|---|---:|
| `weather_heavy_rain` | 14.0805 |
| `distance_km` | 10.9921 |
| `weather_rain` | 6.0124 |

### KNN 5-Fold Cross-Validation RMSE by Odd `k`

|   k |   cv_rmse_mean |   cv_rmse_std |
|----:|---------------:|--------------:|
|   3 |        7.70761 |      0.160613 |
|   5 |        7.26047 |      0.222329 |
|   7 |        7.08637 |      0.248251 |
|   9 |        6.98646 |      0.228822 |
|  11 |        6.96583 |      0.254647 |
|  13 |        6.95054 |      0.235537 |
|  15 |        6.9381  |      0.237331 |
|  17 |        6.95005 |      0.238433 |
|  19 |        6.96047 |      0.24251  |
|  21 |        6.96997 |      0.254058 |
|  23 |        6.97975 |      0.250698 |
|  25 |        6.99805 |      0.255184 |
|  27 |        7.02028 |      0.251565 |
|  29 |        7.03365 |      0.242228 |
|  31 |        7.05581 |      0.242444 |

### Ridge, Lasso, and ElasticNet (8-Point Log Grid)

| model      |   best_alpha |   cv_rmse |   val_rmse |   zeroed_coefs | zeroed_features                                                            |
|:-----------|-------------:|----------:|-----------:|---------------:|:---------------------------------------------------------------------------|
| Ridge      |     1.38949  |    4.7936 |     4.7865 |              0 | none                                                                       |
| Lasso      |     0.006105 |    4.7919 |     4.7815 |              6 | items, hour_sin, hour_cos, city_Mumbai, payment_mode_wallet, cuisine_Pizza |
| ElasticNet |     0.001    |    4.7934 |     4.7852 |              0 | none                                                                       |

Lasso uses an L1 penalty whose subgradient has a constant magnitude at zero, pulling weak or redundant coefficients all the way to exact zero (meaning a zeroed dummy has no extra effect beyond its baseline category), whereas Ridge's smooth L2 penalty shrinks coefficients proportionally toward zero without setting them to exact zero.

## 4. Tree Ensembles, Tuning, and Experiment Log

- Random Forest (`n_estimators=150`, `min_samples_leaf=10` on 80% train split): OOB $R^2$ = **0.8656**, Validation $R^2$ = **0.8620**, Test $R^2$ (reporting only) = **0.8611**.
- XGBoost with early stopping on validation split: best iteration = **143**, validation RMSE = **4.9751**.
- Total logged runs in `experiments/experiment_log.csv`: **9** (test metrics populated only on `FINAL`).

### Random Forest Top 5 Features: Impurity vs. Permutation Importance

| Rank | Impurity Feature | Impurity Score | Permutation Feature | Permutation Importance |
|---:|---|---:|---|---:|
| 1 | `distance_km` | 0.6800 | `distance_km` | 1.0362 |
| 2 | `prep_time_min` | 0.1503 | `prep_time_min` | 0.2295 |
| 3 | `distance_x_rain` | 0.0597 | `distance_x_rain` | 0.0942 |
| 4 | `rider_load` | 0.0246 | `is_peak_hour` | 0.0395 |
| 5 | `is_peak_hour` | 0.0234 | `rider_load` | 0.0371 |

Impurity and permutation importance can disagree because impurity measures split gain on training data (favouring high-cardinality or correlated features), whereas permutation importance measures validation error increase when a feature is shuffled.

## 5. Test-Set Residual and Segment Analysis

- Overall test set (`n=2392`): MAE = **3.5840 min**, RMSE = **4.9673 min**, $R^2$ = **0.8866**, residual mean = **0.0084 min**, residual SD = **4.9683 min**.

### Test RMSE by City

| city      |   n_orders |   test_rmse |   residual_sd |
|:----------|-----------:|------------:|--------------:|
| Bengaluru |        518 |      4.8286 |        4.8331 |
| Delhi     |        450 |      4.6503 |        4.6509 |
| Hyderabad |        426 |      5.0411 |        5.047  |
| Mumbai    |        525 |      4.7548 |        4.7568 |
| Pune      |        473 |      5.5397 |        5.5384 |

### Test RMSE by Distance Band (and Missing Distance)

| segment          |   n_orders |   test_rmse |   residual_sd |
|:-----------------|-----------:|------------:|--------------:|
| short (0-3 km]   |        950 |      3.6205 |        3.6224 |
| medium (3-7 km]  |       1021 |      4.2395 |        4.2411 |
| long (>7 km]     |        330 |      5.752  |        5.754  |
| distance missing |         91 |     13.7871 |       13.8611 |

- Spread across distance bands: residual SDs are short=3.6224, medium=4.2411, long=5.7540. Error spread widens on longer trips, so displaying a distance-aware ETA range/buffer rather than a single rigid point estimate helps set realistic expectations.

- Business translation: a typical ETA prediction is off by about **3.6 minutes** on average (RMSE **5.0 minutes**). The model is least reliable on segments with higher residual dispersion/RMSE (such as long-distance or missing-distance orders) and assumes offline feature availability matching training definitions.

## 6. Saved Artefact and Security Note

- Saved pipeline path: `models\eta_pipeline.joblib` (**0.09 MB**, < 25 MB limit)

- Artefact SHA-256: `9b2e50e125f9a76f30a4b617eff9bbec87ef3666ac205a3196c39444bf71d170`

- **Security warning:** Never load a `.joblib` or pickle-based model file from an untrusted or unverified source, as deserialisation can execute arbitrary code.