# Zomato Order Intelligence Platform

End-to-end, reproducible ML and LLM support system for delivery-time (ETA) prediction, cancellation-risk scoring, customer segmentation, anomaly detection, restaurant recommendation, policy-grounded support assistance, and FastAPI serving.

## Repository Layout

- `data/` — Synthetic data generator (`generate_data.py`), raw/cleaned splits (`train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`), and out-of-scope test questions (`oos_questions.json`).
- `src/` — Core data cleaning (`cleaning.py`) and feature engineering (`features.py`) modules.
- `scripts/` — Reproducible stage runners for Parts A, B, C, D, and E.
- `models/` — Saved model artefacts (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`), each under 25 MB.
- `prompts/` — Prompt templates for zero-shot/few-shot ticket triage, grounded RAG answering, and rubric judging.
- `app/` & `guardrails/` — FastAPI application (`app/main.py`), local RAG/triage assistant (`app/support_assistant.py`), and input/output guardrails.
- `mlops/` — Release gates (`pipeline_gates.py`), JSONL prediction monitoring (`monitoring.py`), and PSI/KS drift detection (`drift.py`).
- `tests/` — Plain Python assertion checks (`api_checks.py`).
- `reports/` & `docs/` — Stage reports, model cards, architectural decisions, and verification log.

## Data Dictionary (`data/orders.csv`)

| Column | Type | Description |
|---|---|---|
| `order_id` | int | Unique order identifier (`100001`–`112000`; 400 exact duplicate rows in raw file) |
| `customer_id` | int | Foreign key joining to `customers.csv` |
| `restaurant_id` | int | Foreign key joining to `restaurants.csv` |
| `order_ts` | datetime | Order timestamp (raw file mixes `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | string | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`) |
| `items` | int | Number of items in basket (raw file includes 25 rows with `0` items) |
| `order_value_inr` | float | Basket total in INR (raw file includes formatted strings like `INR 1,240`) |
| `distance_km` | float | Restaurant-to-customer distance in km (raw file includes missing values and `-1.0`) |
| `prep_time_min` | float | Kitchen preparation time in minutes |
| `rider_load` | float | Active orders assigned to the rider |
| `weather` | string | Weather condition (`clear`, `rain`, `heavy_rain`, or literal `NA` in raw file) |
| `payment_mode` | string | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | int | Binary promo indicator (`0` or `1`) |
| `delivery_time_min` | float | Actual delivery time in minutes (Stage 1 regression target) |
| `cancelled` | int | Binary cancellation indicator (`0` or `1`, Stage 2 classification target) |
| `refund_issued` | int | Post-outcome refund flag (`0` or `1`; excluded to prevent leakage) |

### Additional Datasets

- `data/restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier`.
- `data/customers.csv`: 1,800 customers with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`.
- `data/interactions.csv`: 19,694 user-restaurant ratings (`1`–`5`) across a separate panel of 3,000 users and 80 restaurants.
- `data/tickets.csv`: 600 labeled customer support tickets across 6 categories.
- `data/help_center.json` & `data/golden_set.json`: 18 policy documents (`ZPOL-*`) and 16 evaluation questions with expected policy IDs.
- `data/anomaly_truth.csv`: Ground-truth `order_id` list for the 120 injected abnormal high-item/high-value orders.

## Reproduction Commands (Run from Repository Root)

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python scripts/partE_mlops_and_fairness.py
## Live Deployment
- Vercel URL: https://zomato-order-intelligence-dusky.vercel.app
- Swagger Docs: https://zomato-order-intelligence-dusky.vercel.app/docs
