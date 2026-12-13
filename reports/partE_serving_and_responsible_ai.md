# Part E — Serving, MLOps, and Responsible AI

## 1. Automated Release Gates

| gate                         | passed   |
|:-----------------------------|:---------|
| eta_file_exists              | True     |
| eta_file_under_25mb          | True     |
| cancel_file_exists           | True     |
| cancel_file_under_25mb       | True     |
| thresh_file_exists           | True     |
| eta_beats_30pct_target       | True     |
| cancel_probs_valid           | True     |
| cancel_beats_no_skill        | True     |
| cancel_reduces_business_cost | True     |

- Gate metrics: `{"eta_file_mb": 0.0947, "cancel_file_mb": 0.0037, "eta_test_rmse": 4.9673, "eta_gain_vs_baseline_pct": 66.32, "cancel_test_pr_auc": 0.3362, "cancel_no_skill_pr_auc": 0.0656, "cancel_opt_cost_per_1000": 5261.29, "cancel_zero_flag_cost_per_1000": 7876.25}`

## 2. Data Drift Monitoring (PSI & Two-Sample KS)

### Reference (`train.csv`) vs. Held-Out (`test.csv`)

| feature         |    psi |   ks_stat |   ks_pvalue | status   |
|:----------------|-------:|----------:|------------:|:---------|
| distance_km     | 0.0031 |    0.0142 |      0.8471 | stable   |
| order_value_inr | 0.0017 |    0.0133 |      0.8861 | stable   |
| prep_time_min   | 0.003  |    0.0144 |      0.8324 | stable   |
| rider_load      | 0.0009 |    0.0048 |      1      | stable   |

### Reference (`train.csv`) vs. Simulated Monsoon Surge Traffic

| feature         |    psi |   ks_stat |   ks_pvalue | status      |
|:----------------|-------:|----------:|------------:|:------------|
| distance_km     | 2.8087 |    0.3749 |      0      | drift_alert |
| order_value_inr | 0.0017 |    0.0133 |      0.8861 | stable      |
| prep_time_min   | 0.003  |    0.0144 |      0.8324 | stable      |
| rider_load      | 5.8238 |    0.5341 |      0      | drift_alert |

## 3. Fairness and Slice Parity Audit (Test Set)

### Performance by City

| city      |   n_orders |   eta_rmse |   cancel_flag_rate |   cancel_recall |
|:----------|-----------:|-----------:|-------------------:|----------------:|
| Bengaluru |        518 |     4.8286 |             0.1274 |          0.4242 |
| Delhi     |        450 |     4.6503 |             0.1111 |          0.44   |
| Hyderabad |        426 |     5.0411 |             0.1244 |          0.6207 |
| Mumbai    |        525 |     4.7548 |             0.1676 |          0.6207 |
| Pune      |        473 |     5.5397 |             0.1163 |          0.4878 |

### Performance by Payment Mode

| payment_mode   |   n_orders |   eta_rmse |   cancel_flag_rate |   cancel_recall |
|:---------------|-----------:|-----------:|-------------------:|----------------:|
| card           |        466 |     4.7684 |             0.088  |          0.3913 |
| cod            |        482 |     5.2371 |             0.3382 |          0.7302 |
| upi            |       1227 |     4.9474 |             0.0815 |          0.3871 |
| wallet         |        217 |     4.8811 |             0.0369 |          0.2222 |

- **Responsible AI note:** Cash-on-delivery (`cod`) orders carry higher baseline cancellation risk in the generating process, resulting in a higher proactive confirmation flag rate. Because the intervention is a supportive confirmation call rather than order rejection, false positives remain low-harm (INR 15 call cost) while preventing wasted rider dispatches (INR 120).

## 4. API Serving & Online Monitoring Summary

- Logged requests in `logs/predictions.jsonl`: `{"total_requests": 8, "by_endpoint": {"/predict/order": 3, "/support/assist": 5}, "p50_latency_ms": 112.488, "p95_latency_ms": 9663.035}`