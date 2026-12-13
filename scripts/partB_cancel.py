from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    ETA_CATEGORICAL_FEATURES,
    ETA_NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
)

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
REPORT_PATH = REPORTS_DIR / "partB_cancel_risk.md"

COST_FN = 120.0
COST_FP = 15.0


def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = COST_FN * float(fn) + COST_FP * float(fp)
    return float(total_cost / len(y_true) * 1000.0)


def make_preprocessor(drop_first_ohe: bool) -> ColumnTransformer:
    ohe_kwargs: Dict[str, Any] = {"handle_unknown": "ignore"}
    if drop_first_ohe:
        ohe_kwargs["drop"] = "first"

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(**ohe_kwargs)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, ETA_NUMERIC_FEATURES),
            ("cat", cat_pipe, ETA_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_sklearn_pipeline(
    estimator: Any, freq_counts: Dict[int, int], drop_first_ohe: bool = False
) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", make_preprocessor(drop_first_ohe=drop_first_ohe)),
            ("model", estimator),
        ]
    )


def main() -> None:
    np.random.seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y_train = train_df["cancelled"].to_numpy(dtype=int)
    y_test = test_df["cancelled"].to_numpy(dtype=int)
    freq_counts = compute_restaurant_freq(train_df)

    # Task 9: Framing and imbalance diagnostics
    tr_pos = int((y_train == 1).sum())
    tr_neg = int((y_train == 0).sum())
    te_pos = int((y_test == 1).sum())
    te_neg = int((y_test == 0).sum())

    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(train_df, y_train)
    dummy_test_acc = float(accuracy_score(y_test, dummy.predict(test_df)))
    noskill_pr_auc = float(y_test.mean())

    # Task 10: Leakage audit with evidence (refund_issued + delivery_time_min included)
    leaky_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "delivery_time_min", "refund_issued"]
    leaky_cat = ["city", "weather", "payment_mode"]
    leaky_prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leaky_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), leaky_cat),
        ]
    )
    leaky_clf = Pipeline([("prep", leaky_prep), ("lr", LogisticRegression(max_iter=1000, random_state=42))])
    leaky_clf.fit(train_df, y_train)
    leaky_test_probs = leaky_clf.predict_proba(test_df)[:, 1]
    leaky_test_roc_auc = float(roc_auc_score(y_test, leaky_test_probs))
    print(f"Leaky model test ROC-AUC: {leaky_test_roc_auc:.4f}")

    # Task 11: Logistic regression (default & class-weighted) + hand-verified metrics
    lr_default = make_sklearn_pipeline(
        LogisticRegression(max_iter=1000, random_state=42), freq_counts=freq_counts, drop_first_ohe=True
    )
    lr_default.fit(train_df, y_train)
    lr_probs = lr_default.predict_proba(test_df)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, lr_preds, labels=[0, 1]).ravel()
    hand_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    hand_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    hand_f1 = float(2 * hand_prec * hand_rec / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0

    lib_prec = float(precision_score(y_test, lr_preds, zero_division=0))
    lib_rec = float(recall_score(y_test, lr_preds, zero_division=0))
    lib_f1 = float(f1_score(y_test, lr_preds, zero_division=0))
    assert abs(hand_prec - lib_prec) < 1e-9
    assert abs(hand_rec - lib_rec) < 1e-9
    assert abs(hand_f1 - lib_f1) < 1e-9
    print(f"Hand vs lib metrics verified -> prec={hand_prec:.4f}, rec={hand_rec:.4f}, f1={hand_f1:.4f}")

    sample_5 = pd.DataFrame(
        {
            "order_id": test_df["order_id"].iloc[:5].values,
            "actual_cancelled": y_test[:5],
            "pred_prob": np.round(lr_probs[:5], 4),
            "pred_class_0_5": lr_preds[:5],
        }
    )

    lr_weighted = make_sklearn_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        freq_counts=freq_counts,
        drop_first_ohe=True,
    )
    lr_weighted.fit(train_df, y_train)
    lr_w_probs = lr_weighted.predict_proba(test_df)[:, 1]
    lr_w_preds = (lr_w_probs >= 0.5).astype(int)
    w_tn, w_fp, w_fn, w_tp = confusion_matrix(y_test, lr_w_preds, labels=[0, 1]).ravel()
    w_prec = float(precision_score(y_test, lr_w_preds, zero_division=0))
    w_rec = float(recall_score(y_test, lr_w_preds, zero_division=0))
    w_f1 = float(f1_score(y_test, lr_w_preds, zero_division=0))

    # Task 12: Stratified 5-fold CV comparison across 5 approaches (SMOTE inside imblearn fold)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    neg_pos_ratio = float(tr_neg / max(tr_pos, 1))

    feat_full_train = build_features(train_df, freq_counts=freq_counts)
    X_dense_base = make_preprocessor(drop_first_ohe=False).fit_transform(feat_full_train)
    if hasattr(X_dense_base, "toarray"):
        X_dense_base = X_dense_base.toarray()

    X_dense_lin = make_preprocessor(drop_first_ohe=True).fit_transform(feat_full_train)
    if hasattr(X_dense_lin, "toarray"):
        X_dense_lin = X_dense_lin.toarray()

    approaches: List[Tuple[str, Any, bool, bool]] = [
        ("lr_default", LogisticRegression(max_iter=1000, random_state=42), True, False),
        ("lr_class_weight", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), True, False),
        ("lr_smote", LogisticRegression(max_iter=1000, random_state=42), True, True),
        ("rf_class_weight", RandomForestClassifier(n_estimators=150, min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=-1), False, False),
        ("xgb_scale_pos_weight", XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg_pos_ratio, eval_metric="logloss", random_state=42, n_jobs=-1), False, False),
    ]

    cv_summary_rows: List[Dict[str, Any]] = []
    oof_probs_by_name: Dict[str, np.ndarray] = {}

    for name, est, use_lin_x, use_smote in approaches:
        X_mat = X_dense_lin if use_lin_x else X_dense_base
        fold_precs, fold_recs, fold_f1s, fold_pr_aucs, fold_roc_aucs = [], [], [], [], []
        oof_pred = np.zeros(len(y_train), dtype=float)

        for tr_idx, va_idx in skf.split(X_mat, y_train):
            X_tr_f, y_tr_f = X_mat[tr_idx], y_train[tr_idx]
            X_va_f, y_va_f = X_mat[va_idx], y_train[va_idx]

            if use_smote:
                fold_pipe = ImbPipeline(
                    steps=[
                        ("smote", SMOTE(random_state=42)),
                        ("clf", clone(est)),
                    ]
                )
                fold_pipe.fit(X_tr_f, y_tr_f)
                probs_va = fold_pipe.predict_proba(X_va_f)[:, 1]
            else:
                model_f = clone(est)
                model_f.fit(X_tr_f, y_tr_f)
                probs_va = model_f.predict_proba(X_va_f)[:, 1]

            oof_pred[va_idx] = probs_va
            preds_va = (probs_va >= 0.5).astype(int)
            fold_precs.append(float(precision_score(y_va_f, preds_va, zero_division=0)))
            fold_recs.append(float(recall_score(y_va_f, preds_va, zero_division=0)))
            fold_f1s.append(float(f1_score(y_va_f, preds_va, zero_division=0)))
            fold_pr_aucs.append(float(average_precision_score(y_va_f, probs_va)))
            fold_roc_aucs.append(float(roc_auc_score(y_va_f, probs_va)))

        oof_probs_by_name[name] = oof_pred
        cv_summary_rows.append(
            {
                "approach": name,
                "cv_precision": float(np.mean(fold_precs)),
                "cv_recall": float(np.mean(fold_recs)),
                "cv_f1": float(np.mean(fold_f1s)),
                "cv_pr_auc_mean": float(np.mean(fold_pr_aucs)),
                "cv_pr_auc_std": float(np.std(fold_pr_aucs, ddof=1)),
                "cv_roc_auc": float(np.mean(fold_roc_aucs)),
            }
        )

    cv_df = pd.DataFrame(cv_summary_rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    best_approach = str(cv_df.loc[0, "approach"])
    second_approach = str(cv_df.loc[1, "approach"])
    pr_gap = float(cv_df.loc[0, "cv_pr_auc_mean"] - cv_df.loc[1, "cv_pr_auc_mean"])
    top_sd = float(cv_df.loc[0, "cv_pr_auc_std"])
    near_tie = pr_gap < top_sd

    # Task 13: Interpretable decision tree (unpruned vs pruned + manual root Gini)
    p_pos_tr = float(np.mean(y_train == 1))
    p_neg_tr = float(np.mean(y_train == 0))
    manual_gini = 1.0 - (p_pos_tr ** 2 + p_neg_tr ** 2)

    dt_unpruned = DecisionTreeClassifier(criterion="gini", random_state=42)
    dt_unpruned.fit(X_dense_base, y_train)

    prep_tree_fitted = make_preprocessor(drop_first_ohe=False).fit(feat_full_train)
    X_test_dense = prep_tree_fitted.transform(build_features(test_df, freq_counts=freq_counts))
    if hasattr(X_test_dense, "toarray"):
        X_test_dense = X_test_dense.toarray()

    dt_unpr_tr_prauc = float(average_precision_score(y_train, dt_unpruned.predict_proba(X_dense_base)[:, 1]))
    dt_unpr_te_prauc = float(average_precision_score(y_test, dt_unpruned.predict_proba(X_test_dense)[:, 1]))

    dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=25, random_state=42)
    dt_pruned.fit(X_dense_base, y_train)
    lib_root_gini = float(dt_pruned.tree_.impurity[0])
    assert abs(manual_gini - lib_root_gini) < 1e-9, f"Gini mismatch: {manual_gini} != {lib_root_gini}"

    dt_pr_tr_prauc = float(average_precision_score(y_train, dt_pruned.predict_proba(X_dense_base)[:, 1]))
    dt_pr_te_prauc = float(average_precision_score(y_test, dt_pruned.predict_proba(X_test_dense)[:, 1]))

    ohe_names = list(prep_tree_fitted.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(ETA_CATEGORICAL_FEATURES))
    tree_feature_names = ETA_NUMERIC_FEATURES + ohe_names
    pruned_rules_text = export_text(dt_pruned, feature_names=tree_feature_names, max_depth=4)

    # Task 14: Threshold tuning by business cost on out-of-fold training probabilities
    oof_best_probs = oof_probs_by_name[best_approach]
    best_thresh = 0.50
    lowest_oof_cost = float("inf")
    for th in np.arange(0.05, 0.955, 0.01):
        c_val = cost_per_1000(y_train, (oof_best_probs >= th).astype(int))
        if c_val < lowest_oof_cost:
            lowest_oof_cost = c_val
            best_thresh = float(round(float(th), 2))

    # Fit selected approach on full training set and evaluate on test set
    approach_map = {name: (est, use_lin) for name, est, use_lin, _ in approaches}
    chosen_est, chosen_use_lin = approach_map[best_approach]
    final_cancel_pipe = make_sklearn_pipeline(
        clone(chosen_est), freq_counts=freq_counts, drop_first_ohe=chosen_use_lin
    )
    final_cancel_pipe.fit(train_df, y_train)
    test_probs_chosen = final_cancel_pipe.predict_proba(test_df)[:, 1]

    test_preds_opt = (test_probs_chosen >= best_thresh).astype(int)
    test_preds_05 = (test_probs_chosen >= 0.50).astype(int)

    opt_cost = cost_per_1000(y_test, test_preds_opt)
    opt_rec = float(recall_score(y_test, test_preds_opt, zero_division=0))
    opt_prec = float(precision_score(y_test, test_preds_opt, zero_division=0))
    opt_cm = confusion_matrix(y_test, test_preds_opt, labels=[0, 1])

    def_cost = cost_per_1000(y_test, test_preds_05)
    def_rec = float(recall_score(y_test, test_preds_05, zero_division=0))
    def_prec = float(precision_score(y_test, test_preds_05, zero_division=0))
    def_cm = confusion_matrix(y_test, test_preds_05, labels=[0, 1])

    THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "selected_model": best_approach,
                "threshold": best_thresh,
                "oof_cost_per_1000_inr": round(lowest_oof_cost, 2),
                "cost_fn_inr": COST_FN,
                "cost_fp_inr": COST_FP,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Task 15: SHAP TreeExplainer on XGBoost model
    xgb_shap_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg_pos_ratio,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_shap_model.fit(X_dense_base, y_train)
    explainer = shap.TreeExplainer(xgb_shap_model)
    shap_vals = explainer.shap_values(X_test_dense)
    base_val = float(np.ravel(explainer.expected_value)[0])
    raw_margins = xgb_shap_model.predict(X_test_dense, output_margin=True)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top5_shap_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top5_shap = [(tree_feature_names[i], float(mean_abs_shap[i])) for i in top5_shap_idx]

    test_probs_xgb = xgb_shap_model.predict_proba(X_test_dense)[:, 1]
    idx_high = int(np.argmax(test_probs_xgb))
    idx_low = int(np.argmin(test_probs_xgb))
    median_prob = float(np.median(test_probs_xgb))
    idx_med = int(np.argmin(np.abs(test_probs_xgb - median_prob)))

    order_explanations: List[Dict[str, Any]] = []
    for label, r_idx in [("highest_risk", idx_high), ("median_risk", idx_med), ("lowest_risk", idx_low)]:
        sv_row = shap_vals[r_idx]
        reconstructed_margin = base_val + float(np.sum(sv_row))
        actual_margin = float(raw_margins[r_idx])
        diff_margin = abs(reconstructed_margin - actual_margin)
        assert diff_margin < 1e-4, f"SHAP additivity failed for {label}: diff={diff_margin}"

        top3_idx = np.argsort(np.abs(sv_row))[::-1][:3]
        top3_contribs = [
            {
                "feature": tree_feature_names[j],
                "shap_value": float(sv_row[j]),
                "sign": "+" if sv_row[j] >= 0 else "-",
            }
            for j in top3_idx
        ]
        f_names_str = ", ".join(
            f"{c['feature']} ({c['sign']}{abs(c['shap_value']):.3f})" for c in top3_contribs
        )
        order_explanations.append(
            {
                "label": label,
                "order_id": int(test_df.iloc[r_idx]["order_id"]),
                "pred_prob": float(test_probs_xgb[r_idx]),
                "base_value": base_val,
                "raw_margin": actual_margin,
                "top3": top3_contribs,
                "summary": (
                    f"Order {int(test_df.iloc[r_idx]['order_id'])} has a {float(test_probs_xgb[r_idx]):.1%} estimated cancellation risk, "
                    f"primarily driven by {f_names_str} relative to baseline log-odds."
                ),
            }
        )

    # Task 16: Save final pipeline (< 25 MB)
    joblib.dump(final_cancel_pipe, PIPELINE_PATH, compress=3)
    pipe_mb = PIPELINE_PATH.stat().st_size / (1024 * 1024)
    assert pipe_mb < 25.0, f"Cancel pipeline exceeds 25 MB: {pipe_mb:.2f} MB"
    print(f"Saved {PIPELINE_PATH} ({pipe_mb:.2f} MB) and {THRESHOLD_PATH}")

    # Write reports/partB_cancel_risk.md
    md: List[str] = []
    md.append("# Part B — Stage 2: Cancellation-Risk Classifier\n")
    md.append("## 1. Framing and Imbalance Diagnostics\n")
    md.append(
        f"- Positive class: `cancelled == 1`. Train counts: **{tr_pos}** positive / **{tr_neg}** negative; "
        f"Test counts: **{te_pos}** positive / **{te_neg}** negative.\n"
    )
    md.append(
        f"- 'Never cancelled' dummy classifier test accuracy: **{dummy_test_acc:.4f}**; "
        f"no-skill baseline precision-recall AUC: **{noskill_pr_auc:.4f}**.\n"
    )
    md.append(
        "Accuracy is misleading on rare cancellations because predicting 'not cancelled' on every order scores around 93.5% while catching zero cancellations, "
        "and ROC-AUC can look optimistic when true negatives dominate; precision-recall AUC focuses directly on positive-class precision and recall across thresholds.\n"
    )

    md.append("## 2. Leakage Audit\n")
    md.append(
        f"- Logistic regression trained with leaky post-outcome columns (`refund_issued`, `delivery_time_min`) achieved a test ROC-AUC of **{leaky_test_roc_auc:.4f}**.\n"
    )
    md.append(
        "- `refund_issued` and `delivery_time_min` are only known after/during fulfillment outcome, not at initial order placement, so they are excluded from all modelling below. "
        "Consistent with Stage 1, `prep_time_min` and `rider_load` are kept in the offline feature set (with serving fallbacks if live values are unavailable at checkout).\n"
    )

    md.append("## 3. Logistic Regression (Default vs. Class-Weighted)\n")
    md.append(
        f"- Default LR at threshold 0.50 (test): TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
        f"Precision={lib_prec:.4f} (hand={hand_prec:.4f}), Recall={lib_rec:.4f} (hand={hand_rec:.4f}), F1={lib_f1:.4f} (hand={hand_f1:.4f}).\n"
    )
    md.append(
        f"- Class-weighted LR at threshold 0.50 (test): TN={w_tn}, FP={w_fp}, FN={w_fn}, TP={w_tp} | "
        f"Precision={w_prec:.4f}, Recall={w_rec:.4f}, F1={w_f1:.4f}.\n"
    )
    md.append("### Five Sample Test Orders: Predicted Probability vs. Class (0.50)\n")
    md.append(sample_5.to_markdown(index=False))

    md.append("\n## 4. Stratified 5-Fold Cross-Validation Comparison\n")
    md.append(cv_df.round(4).to_markdown(index=False))
    md.append(
        f"\n- Selected model by highest mean CV PR-AUC: **{best_approach}** (mean CV PR-AUC = **{cv_df.loc[0, 'cv_pr_auc_mean']:.4f}**, "
        f"fold SD = **{top_sd:.4f}**). Gap vs. second-best (`{second_approach}`) is **{pr_gap:.4f}** "
        f"({'smaller than 1 fold SD — near-tie noted' if near_tie else 'larger than 1 fold SD'}). SMOTE is applied strictly inside each training fold via `imblearn.pipeline.Pipeline`.\n"
    )

    md.append("## 5. Decision Tree and Pruning\n")
    md.append(f"- Root node Gini impurity (hand formula vs. library): **{manual_gini:.6f}** vs. **{lib_root_gini:.6f}**.\n")
    md.append(
        f"- Unpruned tree PR-AUC: train = **{dt_unpr_tr_prauc:.4f}**, test = **{dt_unpr_te_prauc:.4f}**; "
        f"Pruned tree (`max_depth=4`, `min_samples_leaf=25`) PR-AUC: train = **{dt_pr_tr_prauc:.4f}**, test = **{dt_pr_te_prauc:.4f}**.\n"
    )
    md.append("### Pruned Tree Rules (Depth <= 4)\n")
    md.append("```text\n" + pruned_rules_text.strip() + "\n```")

    md.append("\n## 6. Cost-Optimal Threshold Selection (INR 120 FN vs. INR 15 FP)\n")
    md.append(
        f"- Chosen threshold from training out-of-fold sweep (0.05 to 0.95): **{best_thresh:.2f}** "
        f"(training OOF cost = **INR {lowest_oof_cost:.2f}** per 1,000 orders).\n"
    )
    md.append(
        f"- Test set at threshold **{best_thresh:.2f}**: cost = **INR {opt_cost:.2f}** / 1,000 orders, "
        f"recall = **{opt_rec:.4f}**, precision = **{opt_prec:.4f}**, CM = `{opt_cm.tolist()}`.\n"
    )
    md.append(
        f"- Test set at threshold **0.50**: cost = **INR {def_cost:.2f}** / 1,000 orders, "
        f"recall = **{def_rec:.4f}**, precision = **{def_prec:.4f}**, CM = `{def_cm.tolist()}`.\n"
    )

    md.append("## 7. SHAP Explanation (XGBoost TreeExplainer)\n")
    md.append("| Rank | Feature | Mean |SHAP| |")
    md.append("|---:|---|---:|")
    for rank_i, (fname, sval) in enumerate(top5_shap, start=1):
        md.append(f"| {rank_i} | `{fname}` | {sval:.4f} |")

    md.append("\n### Local Explanations (Additivity Verified Within 1e-4 on Raw Margin)\n")
    for item in order_explanations:
        f_details = "; ".join(
            f"`{c['feature']}` ({c['sign']}{abs(c['shap_value']):.4f})" for c in item["top3"]
        )
        md.append(
            f"- **{item['label']}** (order `{item['order_id']}`, prob={item['pred_prob']:.4f}, "
            f"base={item['base_value']:.4f}, raw_margin={item['raw_margin']:.4f}): top 3 = {f_details}. "
            f"{item['summary']}"
        )

    md.append("\n## 8. Saved Artefacts\n")
    md.append(f"- Pipeline: `{PIPELINE_PATH}` (**{pipe_mb:.2f} MB**); Threshold config: `{THRESHOLD_PATH}`.")

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()