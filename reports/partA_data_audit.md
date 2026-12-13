# Part A — Data Foundation and Statistical Audit

## 1. Cleaning Step Log

| Step | Row Count | Missing Cells (4 Audit Columns) |
|---|---:|---:|
| raw | 12400 | 1245 |
| step_1_deduplicate | 12000 | 1200 |
| step_2_standardise_strings | 12000 | 1440 |
| step_3_correct_types | 12000 | 1440 |
| step_4_remove_impossible | 11960 | 1437 |

## 2. Train / Test Split, Outliers, and Imputation

- Training set rows: **9568**; outliers flagged: **124**
- Test set rows: **2392**; outliers flagged: **30**
- Missing cells after imputation: train = **0**, test = **0**

## 3. Pandas vs. NumPy Verification (Imputed Training Set)

- Maximum absolute difference between pandas and NumPy outputs: **1.421e-14** (< 1e-6)

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather

| city      | weather    |   mean_delivery_time_min |   order_count |   cancellation_rate |
|:----------|:-----------|-------------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                  51.683  |          1332 |           0.0593093 |
| Bengaluru | heavy_rain |                  65.6164 |           140 |           0.164286  |
| Bengaluru | rain       |                  57.9879 |           420 |           0.052381  |
| Delhi     | clear      |                  51.3877 |          1304 |           0.0521472 |
| Delhi     | heavy_rain |                  64.7141 |           149 |           0.134228  |
| Delhi     | rain       |                  57.2132 |           409 |           0.0464548 |
| Hyderabad | clear      |                  51.418  |          1249 |           0.0568455 |
| Hyderabad | heavy_rain |                  65.8387 |           119 |           0.117647  |
| Hyderabad | rain       |                  56.6504 |           365 |           0.0630137 |
| Mumbai    | clear      |                  51.4955 |          1502 |           0.0732357 |
| Mumbai    | heavy_rain |                  64.6113 |           186 |           0.134409  |
| Mumbai    | rain       |                  58.1499 |           431 |           0.0742459 |
| Pune      | clear      |                  51.6214 |          1372 |           0.0510204 |
| Pune      | heavy_rain |                  67.6938 |           162 |           0.160494  |
| Pune      | rain       |                  57.2152 |           428 |           0.0560748 |

### Percentage of Orders with Delivery Time > 60 Minutes by City

| city      |   pct_over_60 |
|:----------|--------------:|
| Bengaluru |       30.2854 |
| Delhi     |       30.7197 |
| Hyderabad |       29.1979 |
| Mumbai    |       30.1085 |
| Pune      |       30.0204 |

## 4. Exploratory Analysis (Training Set Only)

### Skewness Before and After Log Transform (`log1p`)

| Metric | Raw Skewness | Log1p Skewness |
|---|---:|---:|
| `delivery_time_min` | 0.7173 | -0.0730 |
| `order_value_inr` | 10.5778 | 0.6741 |

### Top 3 Numeric Features Correlated with `delivery_time_min`

| Feature | Pearson Correlation |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data Quality Assessment Table

| Dimension | Concrete Defect in Raw `orders.csv` | Affected Rows | Cleaning Step Fixing It |
|---|---|---:|---|
| Accuracy | Impossible `items == 0` and negative `distance_km` values | 40 combined (25 zero items, 15 negative distance) | Step 4 (`clean_orders`) |
| Completeness | Missing numeric values and literal `'NA'` string in `weather` | 1,245 initial missing cells + 240 `'NA'` strings = 1,440 after Step 2 | Step 2 converts `'NA'` to missing; imputation handled post-split |
| Consistency | Mixed date formats (`YYYY-MM-DD HH:MM` vs `DD/MM/YYYY HH:MM`), city casing/spacing/spelling (`Bangalore`), and `'INR ...'` text values | 2,400 date variants, 1,800 city variants, 1,200 formatted currency strings (plus 400 exact duplicate rows removed in Step 1) | Steps 1, 2, and 3 |
| Timeliness | Timestamps outside `2026-01-01 00:00` to `2026-04-30 23:59` or in the future | 0 rows outside window after parsing | Verified in Step 3 / assertion |

## 5. Hypothesis Tests (Imputed Training Set, alpha = 0.05)

- **Shapiro-Wilk Normality (n=500 each):** Clear weather W=0.9658 (p=2.1747e-09); Rain weather W=0.9823 (p=9.2317e-06). Choice justification: at least one sample departs significantly from normality (p <= 0.05), so non-parametric rank tests are used to avoid distributional assumptions.
- **Test 1 — Clear vs. Rain Delivery Time (Mann-Whitney U test):** H0: equal delivery-time distributions/means between clear and rain weather; H1: delivery times differ between clear and rain weather; statistic=89128.5000, p=3.9960e-15. Decision: Rainy weather significantly shifts delivery times, requiring weather-aware ETA buffers and rider dispatch planning.
- **Test 2 — Delivery Time Across Five Cities (Kruskal-Wallis H test):** H0: delivery time is identical across all five cities; H1: at least one city differs in delivery time; statistic=2.9936, p=5.5890e-01. Decision: No significant difference across cities was found at alpha=0.05, suggesting uniform baseline SLA pacing across cities.
- **Test 3 — Independence of `payment_mode` and `cancelled` (Chi-square):** H0: payment mode and cancellation are independent; H1: payment mode and cancellation are associated; chi2=182.2249, dof=3, p=2.9172e-39. Decision: Payment mode is statistically associated with order cancellation, helping flag higher-risk checkouts for confirmation. Observational contingency alone cannot prove causation because unmeasured confounders (such as order value, weather, or customer segment) may drive both payment choice and cancellation.

### Observed Frequencies (`payment_mode` vs `cancelled`)

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequencies (`payment_mode` vs `cancelled`)

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

- **Test 4 — 95% Confidence Interval for Mean `delivery_time_min`:** mean=53.9166, SD=14.5575, n=9568, 95% CI = [53.6249, 54.2083] minutes. In repeated sampling under the same data-generating process, 95% of intervals constructed this way would contain the true population mean delivery time. For Test 1, a Type I error means concluding rain changes delivery time when it actually does not (false positive), while a Type II error means missing a true rain effect on delivery time (false negative).