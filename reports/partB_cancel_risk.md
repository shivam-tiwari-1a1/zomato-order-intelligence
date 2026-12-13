# Part B — Stage 2: Cancellation-Risk Classifier

## 1. Framing and Imbalance Diagnostics

- Positive class: `cancelled == 1`. Train counts: **626** positive / **8942** negative; Test counts: **157** positive / **2235** negative.

- 'Never cancelled' dummy classifier test accuracy: **0.9344**; no-skill baseline precision-recall AUC: **0.0656**.

Accuracy is misleading on rare cancellations because predicting 'not cancelled' on every order scores around 93.5% while catching zero cancellations, and ROC-AUC can look optimistic when true negatives dominate; precision-recall AUC focuses directly on positive-class precision and recall across thresholds.

## 2. Leakage Audit

- Logistic regression trained with leaky post-outcome columns (`refund_issued`, `delivery_time_min`) achieved a test ROC-AUC of **0.9980**.

- `refund_issued` and `delivery_time_min` are only known after/during fulfillment outcome, not at initial order placement, so they are excluded from all modelling below. Consistent with Stage 1, `prep_time_min` and `rider_load` are kept in the offline feature set (with serving fallbacks if live values are unavailable at checkout).

## 3. Logistic Regression (Default vs. Class-Weighted)

- Default LR at threshold 0.50 (test): TN=2228, FP=7, FN=144, TP=13 | Precision=0.6500 (hand=0.6500), Recall=0.0828 (hand=0.0828), F1=0.1469 (hand=0.1469).

- Class-weighted LR at threshold 0.50 (test): TN=1656, FP=579, FN=41, TP=116 | Precision=0.1669, Recall=0.7389, F1=0.2723.

### Five Sample Test Orders: Predicted Probability vs. Class (0.50)

|   order_id |   actual_cancelled |   pred_prob |   pred_class_0_5 |
|-----------:|-------------------:|------------:|-----------------:|
|     100376 |                  0 |      0.0192 |                0 |
|     105045 |                  0 |      0.2018 |                0 |
|     105272 |                  0 |      0.0114 |                0 |
|     104708 |                  0 |      0.0073 |                0 |
|     101619 |                  1 |      0.5289 |                1 |

## 4. Stratified 5-Fold Cross-Validation Comparison

| approach             |   cv_precision |   cv_recall |   cv_f1 |   cv_pr_auc_mean |   cv_pr_auc_std |   cv_roc_auc |
|:---------------------|---------------:|------------:|--------:|-----------------:|----------------:|-------------:|
| lr_default           |         0.4962 |      0.0495 |  0.0895 |           0.2613 |          0.0399 |       0.7779 |
| rf_class_weight      |         0.1978 |      0.5128 |  0.2851 |           0.2516 |          0.0359 |       0.7734 |
| lr_smote             |         0.1554 |      0.6886 |  0.2536 |           0.2491 |          0.0341 |       0.7746 |
| lr_class_weight      |         0.152  |      0.679  |  0.2482 |           0.2487 |          0.0349 |       0.7765 |
| xgb_scale_pos_weight |         0.1757 |      0.5432 |  0.2653 |           0.2401 |          0.0262 |       0.7639 |

- Selected model by highest mean CV PR-AUC: **lr_default** (mean CV PR-AUC = **0.2613**, fold SD = **0.0399**). Gap vs. second-best (`rf_class_weight`) is **0.0097** (smaller than 1 fold SD — near-tie noted). SMOTE is applied strictly inside each training fold via `imblearn.pipeline.Pipeline`.

## 5. Decision Tree and Pruning

- Root node Gini impurity (hand formula vs. library): **0.122292** vs. **0.122292**.

- Unpruned tree PR-AUC: train = **1.0000**, test = **0.0775**; Pruned tree (`max_depth=4`, `min_samples_leaf=25`) PR-AUC: train = **0.2136**, test = **0.2102**.

### Pruned Tree Rules (Depth <= 4)

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Cost-Optimal Threshold Selection (INR 120 FN vs. INR 15 FP)

- Chosen threshold from training out-of-fold sweep (0.05 to 0.95): **0.13** (training OOF cost = **INR 5661.06** per 1,000 orders).

- Test set at threshold **0.13**: cost = **INR 5261.29** / 1,000 orders, recall = **0.5159**, precision = **0.2596**, CM = `[[2004, 231], [76, 81]]`.

- Test set at threshold **0.50**: cost = **INR 7267.98** / 1,000 orders, recall = **0.0828**, precision = **0.6500**, CM = `[[2228, 7], [144, 13]]`.

## 7. SHAP Explanation (XGBoost TreeExplainer)

| Rank | Feature | Mean |SHAP| |
|---:|---|---:|
| 1 | `rider_load` | 0.4958 |
| 2 | `order_value_inr` | 0.4656 |
| 3 | `distance_km` | 0.4542 |
| 4 | `payment_mode_cod` | 0.4114 |
| 5 | `promo_used` | 0.2317 |

### Local Explanations (Additivity Verified Within 1e-4 on Raw Margin)

- **highest_risk** (order `101619`, prob=0.9380, base=0.1352, raw_margin=2.7166): top 3 = `rider_load` (+1.9006); `payment_mode_cod` (+1.0385); `distance_km` (-0.3260). Order 101619 has a 93.8% estimated cancellation risk, primarily driven by rider_load (+1.901), payment_mode_cod (+1.038), distance_km (-0.326) relative to baseline log-odds.
- **median_risk** (order `101161`, prob=0.2462, base=0.1352, raw_margin=-1.1191): top 3 = `distance_km` (-0.5861); `rider_load` (+0.4039); `order_value_inr` (-0.3661). Order 101161 has a 24.6% estimated cancellation risk, primarily driven by distance_km (-0.586), rider_load (+0.404), order_value_inr (-0.366) relative to baseline log-odds.
- **lowest_risk** (order `100533`, prob=0.0095, base=0.1352, raw_margin=-4.6488): top 3 = `order_value_inr` (-1.6551); `distance_km` (-0.8519); `rider_load` (-0.8492). Order 100533 has a 0.9% estimated cancellation risk, primarily driven by order_value_inr (-1.655), distance_km (-0.852), rider_load (-0.849) relative to baseline log-odds.

## 8. Saved Artefacts

- Pipeline: `models\cancel_pipeline.joblib` (**0.00 MB**); Threshold config: `models\cancel_threshold.json`.