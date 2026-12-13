from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, recall_score

from mlops.drift import evaluate_feature_drift
from mlops.monitoring import summarize_prediction_logs
from mlops.pipeline_gates import run_release_gates

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
REPORT_PATH = REPORTS_DIR / "partE_serving_and_responsible_ai.md"


def main() -> None:
    np.random.seed(42)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    gate_res = run_release_gates()
    assert gate_res.passed, f"Release gate failed: {gate_res}"
    print(f"Release gates passed: {gate_res.details}")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # Drift check 1: Natural test split vs train split (should be stable)
    drift_cols = ["distance_km", "order_value_inr", "prep_time_min", "rider_load"]
    natural_drift_df = evaluate_feature_drift(train_df, test_df, drift_cols)

    # Drift check 2: Simulated monsoon / peak surge traffic (distance +40%, rider_load +2)
    surge_df = test_df.copy()
    surge_df["distance_km"] = surge_df["distance_km"] * 1.40 + 1.5
    surge_df["rider_load"] = surge_df["rider_load"] + 2.0
    surge_drift_df = evaluate_feature_drift(train_df, surge_df, drift_cols)

    # Fairness / slice parity audit across cities and payment modes on held-out test set
    eta_pipe = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")
    thresh_cfg = json.loads((MODELS_DIR / "cancel_threshold.json").read_text(encoding="utf-8"))
    threshold = float(thresh_cfg["threshold"])

    eval_df = test_df.copy()
    eval_df["eta_pred"] = eta_pipe.predict(eval_df)
    eval_df["cancel_prob"] = cancel_pipe.predict_proba(eval_df)[:, 1]
    eval_df["cancel_pred"] = (eval_df["cancel_prob"] >= threshold).astype(int)

    city_fair_rows: List[Dict[str, Any]] = []
    for city_name, grp in eval_df.groupby("city"):
        rmse_c = float(np.sqrt(mean_squared_error(grp["delivery_time_min"], grp["eta_pred"])))
        flag_rate_c = float(grp["cancel_pred"].mean())
        rec_c = float(recall_score(grp["cancelled"], grp["cancel_pred"], zero_division=0))
        city_fair_rows.append(
            {
                "city": city_name,
                "n_orders": len(grp),
                "eta_rmse": round(rmse_c, 4),
                "cancel_flag_rate": round(flag_rate_c, 4),
                "cancel_recall": round(rec_c, 4),
            }
        )
    city_fair_df = pd.DataFrame(city_fair_rows)

    pay_fair_rows: List[Dict[str, Any]] = []
    for pay_name, grp in eval_df.groupby("payment_mode"):
        rmse_p = float(np.sqrt(mean_squared_error(grp["delivery_time_min"], grp["eta_pred"])))
        flag_rate_p = float(grp["cancel_pred"].mean())
        rec_p = float(recall_score(grp["cancelled"], grp["cancel_pred"], zero_division=0))
        pay_fair_rows.append(
            {
                "payment_mode": pay_name,
                "n_orders": len(grp),
                "eta_rmse": round(rmse_p, 4),
                "cancel_flag_rate": round(flag_rate_p, 4),
                "cancel_recall": round(rec_p, 4),
            }
        )
    pay_fair_df = pd.DataFrame(pay_fair_rows)

    mon_summary = summarize_prediction_logs()

    md: List[str] = []
    md.append("# Part E — Serving, MLOps, and Responsible AI\n")
    md.append("## 1. Automated Release Gates\n")
    gate_table = pd.DataFrame(
        [{"gate": k, "passed": v} for k, v in gate_res.checks.items()]
    )
    md.append(gate_table.to_markdown(index=False))
    md.append(f"\n- Gate metrics: `{json.dumps(gate_res.details)}`\n")

    md.append("## 2. Data Drift Monitoring (PSI & Two-Sample KS)\n")
    md.append("### Reference (`train.csv`) vs. Held-Out (`test.csv`)\n")
    md.append(natural_drift_df.to_markdown(index=False))
    md.append("\n### Reference (`train.csv`) vs. Simulated Monsoon Surge Traffic\n")
    md.append(surge_drift_df.to_markdown(index=False))

    md.append("\n## 3. Fairness and Slice Parity Audit (Test Set)\n")
    md.append("### Performance by City\n")
    md.append(city_fair_df.to_markdown(index=False))
    md.append("\n### Performance by Payment Mode\n")
    md.append(pay_fair_df.to_markdown(index=False))
    md.append(
        "\n- **Responsible AI note:** Cash-on-delivery (`cod`) orders carry higher baseline cancellation risk in the generating process, "
        "resulting in a higher proactive confirmation flag rate. Because the intervention is a supportive confirmation call rather than order rejection, "
        "false positives remain low-harm (INR 15 call cost) while preventing wasted rider dispatches (INR 120).\n"
    )

    md.append("## 4. API Serving & Online Monitoring Summary\n")
    md.append(f"- Logged requests in `logs/predictions.jsonl`: `{json.dumps(mon_summary)}`")

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()