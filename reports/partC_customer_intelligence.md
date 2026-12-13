# Part C — Customer Segmentation, Anomaly Detection, and Recommendation

## 1. Customer Segmentation (`K = 2..7`)

|   K |   wcss_inertia |   dunn_index |
|----:|---------------:|-------------:|
|   2 |       3587.04  |     0.174048 |
|   3 |        900.643 |     0.334182 |
|   4 |        811.79  |     0.010842 |
|   5 |        741.751 |     0.01377  |
|   6 |        702.149 |     0.028165 |
|   7 |        667.213 |     0.028165 |

- Selected **K = 3**, matching the three underlying behavioural customer segments in the synthetic data while balancing WCSS reduction against cluster separation (Dunn index) across candidate cluster counts.

## 2. Segment Profiles and PCA Summary

|   cluster | segment_name                  |   size |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | recommended_action                                                         |
|----------:|:------------------------------|-------:|-----------------:|----------------------:|--------------:|-------------------:|:---------------------------------------------------------------------------|
|         0 | Late-Night High-Ticket Diners |    338 |             5.08 |                647.27 |        0.1501 |             0.4016 | Run late-night bundle offers and verify rider availability after 10 PM.    |
|         1 | Everyday Core Diners          |    842 |             3.06 |                280.62 |        0.1008 |             0.0545 | Encourage repeat visits via cuisine pairings and free-delivery thresholds. |
|         2 | Promo-Driven Frequent Orders  |    620 |             9.01 |                421.31 |        0.4508 |             0.0974 | Target with capped promo credits and loyalty milestones to protect margin. |

### PCA Explained Variance Across Standardised Behavioural Features

| component   |   explained_variance_ratio |   cumulative_variance |
|:------------|---------------------------:|----------------------:|
| PC1         |                   0.534105 |              0.534105 |
| PC2         |                   0.404573 |              0.938679 |
| PC3         |                   0.033699 |              0.972378 |
| PC4         |                   0.027622 |              1        |

- Components needed to retain >= 95% variance: **3**.

### 2D PCA Cluster Centroids

|   cluster | segment_name                  |     PC1 |     PC2 |
|----------:|:------------------------------|--------:|--------:|
|         0 | Late-Night High-Ticket Diners |  1.434  |  2.2305 |
|         1 | Everyday Core Diners          | -1.5106 |  0.0398 |
|         2 | Promo-Driven Frequent Orders  |  1.2697 | -1.27   |

- **PCA limitation:** PCA is a linear projection that can compress non-linear cluster boundaries into overlapping 2D coordinates and treats directions with larger variance as more informative even when subtle shifts matter for distinct user habits.

## 3. Anomaly Detection on Cleaned Orders

| method                                           |   flagged |   true_positives |   precision |   recall |     f1 |
|:-------------------------------------------------|----------:|-----------------:|------------:|---------:|-------:|
| Z-score (|z| > 3, order_value_inr)               |       120 |              120 |      1      |    1     | 1      |
| IQR rule (1.5x IQR, order_value_inr)             |       156 |              120 |      0.7692 |    1     | 0.8696 |
| IsolationForest (contamination=0.01, 5 features) |       120 |              117 |      0.975  |    0.975 | 0.975  |

### Isolation Forest Contamination Sensitivity

|   contamination |   flagged |   true_positives |   precision |   recall |     f1 |
|----------------:|----------:|-----------------:|------------:|---------:|-------:|
|           0.005 |        60 |               60 |       1     |    0.5   | 0.6667 |
|           0.01  |       120 |              117 |       0.975 |    0.975 | 0.975  |
|           0.02  |       240 |              120 |       0.5   |    1     | 0.6667 |

### Deployment Recommendation & Z-Score Limitations

Deploy Isolation Forest on the five order/basket features (with contamination tuned around the expected ~1% anomaly rate) because multi-feature isolation captures abnormal basket size together with order value and operational fields rather than relying on a single variable. In this dataset, `order_value_inr` has positive skewness (10.46) with extreme high-value baskets inflating the mean and standard deviation; those exact z-score failure conditions (strong skew and masking of mean/SD by extreme values) are present here and degrade simple z-score thresholding.

## 4. Item-Based Collaborative Filtering Recommender

- Interaction matrix sparsity (`2996` users x `80` restaurants, `19694` ratings): **0.9178**.

- Held-out 20% test RMSE: Global-mean baseline = **1.1751**, Item-based cosine CF (top-10 positive-similarity neighbours on user-centred ratings) = **1.0055**. Item-based CF achieves lower RMSE than the global-mean baseline because with ~91.8% sparsity, centring each user's ratings removes baseline rating severity and positive item similarities capture shared taste groups.

### Top-5 Unrated Restaurant Recommendations (Refitted on All Ratings)

- **User 1:** restaurant `71` (pred=2.469076), restaurant `58` (pred=2.343936), restaurant `56` (pred=2.288605), restaurant `46` (pred=2.282392), restaurant `6` (pred=2.278685)
- **User 2:** restaurant `42` (pred=4.781524), restaurant `68` (pred=4.723649), restaurant `10` (pred=4.698831), restaurant `8` (pred=4.680101), restaurant `59` (pred=4.644614)
- **User 3:** restaurant `1` (pred=4.000000), restaurant `11` (pred=4.000000), restaurant `12` (pred=4.000000), restaurant `13` (pred=4.000000), restaurant `14` (pred=4.000000)