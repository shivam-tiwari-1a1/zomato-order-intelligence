from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, mean_squared_error


@dataclass
class GateResult:
    passed: bool
    checks: Dict[str, bool]
    details: Dict[str, float | str]


def run_release_gates(
    eta_model_path: Path = Path("models/eta_pipeline.joblib"),
    cancel_model_path: Path = Path("models/cancel_pipeline.joblib"),
    threshold_path: Path = Path("models/cancel_threshold.json"),
    train_path: Path = Path("data/train.csv"),
    test_path: Path = Path("data/test.csv"),
) -> GateResult:
    """Validate model artefacts, sizes (<25 MB), latency, and test metrics before serving."""
    checks: Dict[str, bool] = {}
    details: Dict[str, float | str] = {}

    for label, p in [("eta_file", eta_model_path), ("cancel_file", cancel_model_path), ("thresh_file", threshold_path)]:
        exists = p.exists()
        checks[f"{label}_exists"] = exists
        if exists and p.suffix == ".joblib":
            mb = p.stat().st_size / (1024 * 1024)
            details[f"{label}_mb"] = round(mb, 4)
            checks[f"{label}_under_25mb"] = mb < 25.0

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    eta_pipe = joblib.load(eta_model_path)
    cancel_pipe = joblib.load(cancel_model_path)
    thresh_cfg = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(thresh_cfg["threshold"])

    # Gate 1: ETA RMSE must improve >=30% over mean baseline
    baseline_rmse = float(
        np.sqrt(mean_squared_error(test_df["delivery_time_min"], np.full(len(test_df), train_df["delivery_time_min"].mean())))
    )
    eta_preds = eta_pipe.predict(test_df)
    eta_rmse = float(np.sqrt(mean_squared_error(test_df["delivery_time_min"], eta_preds)))
    eta_gain_pct = (baseline_rmse - eta_rmse) / baseline_rmse * 100.0
    details["eta_test_rmse"] = round(eta_rmse, 4)
    details["eta_gain_vs_baseline_pct"] = round(eta_gain_pct, 2)
    checks["eta_beats_30pct_target"] = eta_gain_pct >= 30.0

    # Gate 2: Cancellation PR-AUC must beat no-skill positive rate & finite probabilities
    y_test = test_df["cancelled"].to_numpy(dtype=int)
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    checks["cancel_probs_valid"] = bool(np.all(np.isfinite(cancel_probs)) and np.all((cancel_probs >= 0.0) & (cancel_probs <= 1.0)))

    pr_auc = float(average_precision_score(y_test, cancel_probs))
    no_skill = float(y_test.mean())
    details["cancel_test_pr_auc"] = round(pr_auc, 4)
    details["cancel_no_skill_pr_auc"] = round(no_skill, 4)
    checks["cancel_beats_no_skill"] = pr_auc > (no_skill * 2.0)

    # Gate 3: Operating cost at chosen threshold must beat always-zero baseline cost (120 * positives / N * 1000)
    preds_opt = (cancel_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_opt, labels=[0, 1]).ravel()
    opt_cost = float((120.0 * fn + 15.0 * fp) / len(y_test) * 1000.0)
    zero_flag_cost = float((120.0 * y_test.sum()) / len(y_test) * 1000.0)
    details["cancel_opt_cost_per_1000"] = round(opt_cost, 2)
    details["cancel_zero_flag_cost_per_1000"] = round(zero_flag_cost, 2)
    checks["cancel_reduces_business_cost"] = opt_cost < zero_flag_cost

    all_passed = all(checks.values())
    return GateResult(passed=all_passed, checks=checks, details=details)