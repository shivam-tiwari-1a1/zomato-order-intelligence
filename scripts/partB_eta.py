from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.features import (
    ETA_CATEGORICAL_FEATURES,
    ETA_NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
    get_eta_val_split,
)

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
EXP_DIR = Path("experiments")
MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"
LOG_PATH = EXP_DIR / "experiment_log.csv"
REPORT_PATH = REPORTS_DIR / "partB_eta_model.md"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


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


def make_pipeline(
    estimator: Any, freq_counts: Dict[int, int], drop_first_ohe: bool = False
) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", build_features_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first_ohe=drop_first_ohe)),
            ("model", estimator),
        ]
    )


def build_features_transformer(freq_counts: Dict[int, int]):
    from sklearn.preprocessing import FunctionTransformer

    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})


def main() -> None:
    np.random.seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y_train = train_df["delivery_time_min"].to_numpy(dtype=float)
    y_test = test_df["delivery_time_min"].to_numpy(dtype=float)

    data_version = sha256_file(DATA_DIR / "train.csv")
    freq_counts = compute_restaurant_freq(train_df)

    # Task 1: Mean baseline (test figure reported in report only, not in tuning/selection)
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(train_df, y_train)
    baseline_test_rmse = rmse_score(y_test, baseline.predict(test_df))
    target_test_rmse = baseline_test_rmse * 0.70

    # Task 2: Check full column rank of linear-family design matrix (with intercept column)
    lin_prep = make_preprocessor(drop_first_ohe=True)
    feat_train = build_features(train_df, freq_counts=freq_counts)
    X_lin_dense = lin_prep.fit_transform(feat_train)
    if hasattr(X_lin_dense, "toarray"):
        X_lin_dense = X_lin_dense.toarray()
    X_lin_with_int = np.column_stack([np.ones(len(X_lin_dense)), X_lin_dense])
    mat_rank = int(np.linalg.matrix_rank(X_lin_with_int))
    expected_rank = int(X_lin_dense.shape[1] + 1)
    print(f"Linear design matrix rank (with intercept): {mat_rank} / {expected_rank}")
    assert mat_rank == expected_rank, f"Rank mismatch: {mat_rank} != {expected_rank}"

    cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
    log_rows: List[Dict[str, Any]] = []
    run_counter = 1

    def add_log(
        model_name: str,
        params: Dict[str, Any],
        cv_rmse_mean: float,
        cv_rmse_std: float,
        val_rmse: float,
        notes: str,
        is_final: bool = False,
        test_metrics: Tuple[float, float, float] | None = None,
    ) -> None:
        nonlocal run_counter
        rid = "FINAL" if is_final else f"eta_{run_counter:02d}"
        if not is_final:
            run_counter += 1
        t_rmse = "" if test_metrics is None else round(test_metrics[0], 4)
        t_mae = "" if test_metrics is None else round(test_metrics[1], 4)
        t_r2 = "" if test_metrics is None else round(test_metrics[2], 4)
        log_rows.append(
            {
                "run_id": rid,
                "model": model_name,
                "data_version": data_version,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_rmse_mean": round(float(cv_rmse_mean), 4),
                "cv_rmse_std": round(float(cv_rmse_std), 4),
                "val_rmse": round(float(val_rmse), 4),
                "test_rmse": t_rmse,
                "test_mae": t_mae,
                "test_r2": t_r2,
                "notes": notes,
            }
        )

    # Shared 80/20 split of train_df (seed 42)
    tr_sub, val_sub = get_eta_val_split(train_df, test_size=0.20, random_state=42)
    y_tr_sub = tr_sub["delivery_time_min"].to_numpy(dtype=float)
    y_val_sub = val_sub["delivery_time_min"].to_numpy(dtype=float)

    # Task 3: Linear regression + KNN (odd k from 3 to 31)
    lin_pipe = make_pipeline(LinearRegression(), freq_counts=freq_counts, drop_first_ohe=True)
    lin_cv_scores = -cross_val_score(
        lin_pipe, train_df, y_train, scoring="neg_root_mean_squared_error", cv=cv5, n_jobs=-1
    )
    lin_pipe.fit(tr_sub, y_tr_sub)
    lin_val_rmse = rmse_score(y_val_sub, lin_pipe.predict(val_sub))
    add_log(
        "LinearRegression",
        {"drop_first": True},
        lin_cv_scores.mean(),
        lin_cv_scores.std(ddof=1),
        lin_val_rmse,
        "OLS baseline with drop-first OHE",
    )

    # Refit linear model on full train to inspect top 3 coefficients by abs value
    lin_full = make_pipeline(LinearRegression(), freq_counts=freq_counts, drop_first_ohe=True)
    lin_full.fit(train_df, y_train)
    ohe_step = lin_full.named_steps["preprocess"].named_transformers_["cat"].named_steps["ohe"]
    cat_feat_names = list(ohe_step.get_feature_names_out(ETA_CATEGORICAL_FEATURES))
    all_lin_names = ETA_NUMERIC_FEATURES + cat_feat_names
    coefs = lin_full.named_steps["model"].coef_
    top3_idx = np.argsort(np.abs(coefs))[::-1][:3]
    top3_lin_coefs = [(all_lin_names[i], float(coefs[i])) for i in top3_idx]

    knn_rows: List[Tuple[int, float, float]] = []
    best_k = 3
    best_knn_cv = float("inf")
    for k in range(3, 32, 2):
        knn_pipe = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts=freq_counts, drop_first_ohe=False)
        scores = -cross_val_score(
            knn_pipe, train_df, y_train, scoring="neg_root_mean_squared_error", cv=cv5, n_jobs=-1
        )
        mean_s = float(scores.mean())
        std_s = float(scores.std(ddof=1))
        knn_rows.append((k, mean_s, std_s))
        if mean_s < best_knn_cv:
            best_knn_cv = mean_s
            best_k = k

    best_knn_sub = make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq_counts=freq_counts, drop_first_ohe=False)
    best_knn_sub.fit(tr_sub, y_tr_sub)
    best_knn_val_rmse = rmse_score(y_val_sub, best_knn_sub.predict(val_sub))
    add_log(
        "KNeighborsRegressor",
        {"n_neighbors": best_k},
        best_knn_cv,
        0.0,
        best_knn_val_rmse,
        f"Best odd k in [3..31] by 5-fold CV (k={best_k})",
    )

    # Task 4: Ridge, Lasso, ElasticNet across 8-point log grid
    alphas = np.logspace(-3, 2.5, 8)
    reg_summary: List[Dict[str, Any]] = []

    for reg_name, cls_fn in [
        ("Ridge", lambda a: Ridge(alpha=float(a), random_state=42)),
        ("Lasso", lambda a: Lasso(alpha=float(a), max_iter=10000, random_state=42)),
        ("ElasticNet", lambda a: ElasticNet(alpha=float(a), l1_ratio=0.5, max_iter=10000, random_state=42)),
    ]:
        best_a = float(alphas[0])
        best_cv = float("inf")
        best_std = 0.0
        for a in alphas:
            pipe_a = make_pipeline(cls_fn(a), freq_counts=freq_counts, drop_first_ohe=True)
            sc = -cross_val_score(
                pipe_a, train_df, y_train, scoring="neg_root_mean_squared_error", cv=cv5, n_jobs=-1
            )
            if float(sc.mean()) < best_cv:
                best_cv = float(sc.mean())
                best_std = float(sc.std(ddof=1))
                best_a = float(a)

        pipe_sub = make_pipeline(cls_fn(best_a), freq_counts=freq_counts, drop_first_ohe=True)
        pipe_sub.fit(tr_sub, y_tr_sub)
        val_r = rmse_score(y_val_sub, pipe_sub.predict(val_sub))
        add_log(reg_name, {"alpha": round(best_a, 6)}, best_cv, best_std, val_r, f"8-point log grid best alpha")

        pipe_full = make_pipeline(cls_fn(best_a), freq_counts=freq_counts, drop_first_ohe=True)
        pipe_full.fit(train_df, y_train)
        ohe_reg = pipe_full.named_steps["preprocess"].named_transformers_["cat"].named_steps["ohe"]
        reg_feat_names = ETA_NUMERIC_FEATURES + list(ohe_reg.get_feature_names_out(ETA_CATEGORICAL_FEATURES))
        coef_vec = pipe_full.named_steps["model"].coef_
        zero_feats = [reg_feat_names[i] for i, c_val in enumerate(coef_vec) if abs(float(c_val)) == 0.0]
        reg_summary.append(
            {
                "model": reg_name,
                "best_alpha": best_a,
                "cv_rmse": best_cv,
                "val_rmse": val_r,
                "zero_count": len(zero_feats),
                "zero_features": zero_feats,
            }
        )

    # Task 5: Random Forest (OOB on 80% split vs val R2) + XGBoost (early stopping on val split only)
    rf_sub_pipe = make_pipeline(
        RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=10,
            oob_score=True,
            n_jobs=-1,
            random_state=42,
        ),
        freq_counts=freq_counts,
        drop_first_ohe=False,
    )
    rf_sub_pipe.fit(tr_sub, y_tr_sub)
    rf_model_sub = rf_sub_pipe.named_steps["model"]
    rf_oob_r2 = float(rf_model_sub.oob_score_)
    rf_val_preds = rf_sub_pipe.predict(val_sub)
    rf_val_r2 = float(r2_score(y_val_sub, rf_val_preds))
    rf_val_rmse = rmse_score(y_val_sub, rf_val_preds)
    rf_test_r2 = float(r2_score(y_test, rf_sub_pipe.predict(test_df)))

    rf_cv_scores = -cross_val_score(
        make_pipeline(
            RandomForestRegressor(n_estimators=120, min_samples_leaf=10, n_jobs=-1, random_state=42),
            freq_counts=freq_counts,
            drop_first_ohe=False,
        ),
        train_df,
        y_train,
        scoring="neg_root_mean_squared_error",
        cv=cv5,
        n_jobs=-1,
    )
    add_log(
        "RandomForestRegressor",
        {"n_estimators": 150, "min_samples_leaf": 10},
        rf_cv_scores.mean(),
        rf_cv_scores.std(ddof=1),
        rf_val_rmse,
        "RF with min_samples_leaf=10 (OOB vs val evaluated on 80/20 split)",
    )

    # Feature names after preprocessing for tree importances
    prep_fitted_sub = rf_sub_pipe.named_steps["preprocess"]
    ohe_tree_names = list(
        prep_fitted_sub.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(ETA_CATEGORICAL_FEATURES)
    )
    tree_feat_names = ETA_NUMERIC_FEATURES + ohe_tree_names

    X_val_dense = prep_fitted_sub.transform(build_features(val_sub, freq_counts=freq_counts))
    if hasattr(X_val_dense, "toarray"):
        X_val_dense = X_val_dense.toarray()

    imp_impurity = rf_model_sub.feature_importances_
    perm_res = permutation_importance(
        rf_model_sub, X_val_dense, y_val_sub, n_repeats=5, random_state=42, n_jobs=-1
    )
    imp_perm = perm_res.importances_mean

    top5_impurity = [
        (tree_feat_names[i], float(imp_impurity[i]))
        for i in np.argsort(imp_impurity)[::-1][:5]
    ]
    top5_perm = [
        (tree_feat_names[i], float(imp_perm[i]))
        for i in np.argsort(imp_perm)[::-1][:5]
    ]

    # XGBoost with early stopping on the validation split (never used inside CV search)
    prep_es = make_preprocessor(drop_first_ohe=False)
    X_tr_es = prep_es.fit_transform(build_features(tr_sub, freq_counts=freq_counts))
    X_va_es = prep_es.transform(build_features(val_sub, freq_counts=freq_counts))
    if hasattr(X_tr_es, "toarray"):
        X_tr_es = X_tr_es.toarray()
    if hasattr(X_va_es, "toarray"):
        X_va_es = X_va_es.toarray()

    xgb_es = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=20,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_es, y_tr_sub, eval_set=[(X_va_es, y_val_sub)], verbose=False)
    xgb_es_best_iter = int(getattr(xgb_es, "best_iteration", 0))
    xgb_es_val_rmse = rmse_score(y_val_sub, xgb_es.predict(X_va_es))
    add_log(
        "XGBRegressor_early_stop",
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "best_iteration": xgb_es_best_iter},
        xgb_es_val_rmse,
        0.0,
        xgb_es_val_rmse,
        "Early stopping on 20% val split (not used in CV search)",
    )

    # Task 6: Exhaustive GridSearchCV for Ridge + RandomizedSearchCV (>=20 configs) for XGBoost
    grid_ridge = GridSearchCV(
        make_pipeline(Ridge(random_state=42), freq_counts=freq_counts, drop_first_ohe=True),
        param_grid={"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]},
        scoring="neg_root_mean_squared_error",
        cv=cv5,
        n_jobs=-1,
    )
    grid_ridge.fit(train_df, y_train)
    best_ridge_alpha = float(grid_ridge.best_params_["model__alpha"])
    ridge_grid_sub = make_pipeline(Ridge(alpha=best_ridge_alpha, random_state=42), freq_counts=freq_counts, drop_first_ohe=True)
    ridge_grid_sub.fit(tr_sub, y_tr_sub)
    ridge_grid_val_rmse = rmse_score(y_val_sub, ridge_grid_sub.predict(val_sub))
    add_log(
        "Ridge_GridSearchCV",
        {"alpha": best_ridge_alpha},
        float(-grid_ridge.best_score_),
        float(grid_ridge.cv_results_["std_test_score"][grid_ridge.best_index_]),
        ridge_grid_val_rmse,
        "Exhaustive GridSearchCV over Ridge alpha",
    )

    xgb_param_dist = {
        "model__n_estimators": [150, 250, 350, 450],
        "model__max_depth": [3, 4, 5, 6, 7],
        "model__learning_rate": [0.02, 0.05, 0.08, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__min_child_weight": [1, 3, 5, 10],
    }
    rand_xgb = RandomizedSearchCV(
        make_pipeline(
            XGBRegressor(random_state=42, n_jobs=-1, eval_metric="rmse"),
            freq_counts=freq_counts,
            drop_first_ohe=False,
        ),
        param_distributions=xgb_param_dist,
        n_iter=24,
        scoring="neg_root_mean_squared_error",
        cv=cv5,
        random_state=42,
        n_jobs=-1,
    )
    rand_xgb.fit(train_df, y_train)
    best_xgb_params = {k.replace("model__", ""): v for k, v in rand_xgb.best_params_.items()}

    # Evaluate chosen config on tr_sub -> val_sub BEFORE refitting on full train_df for FINAL row
    chosen_xgb_sub = make_pipeline(
        XGBRegressor(**best_xgb_params, random_state=42, n_jobs=-1, eval_metric="rmse"),
        freq_counts=freq_counts,
        drop_first_ohe=False,
    )
    chosen_xgb_sub.fit(tr_sub, y_tr_sub)
    chosen_val_rmse = rmse_score(y_val_sub, chosen_xgb_sub.predict(val_sub))

    # Refit chosen model on full training set once and evaluate on test_df
    final_pipeline = make_pipeline(
        XGBRegressor(**best_xgb_params, random_state=42, n_jobs=-1, eval_metric="rmse"),
        freq_counts=freq_counts,
        drop_first_ohe=False,
    )
    final_pipeline.fit(train_df, y_train)
    test_preds = final_pipeline.predict(test_df)
    final_test_rmse = rmse_score(y_test, test_preds)
    final_test_mae = float(mean_absolute_error(y_test, test_preds))
    final_test_r2 = float(r2_score(y_test, test_preds))

    add_log(
        "XGBRegressor_FINAL",
        best_xgb_params,
        float(-rand_xgb.best_score_),
        float(rand_xgb.cv_results_["std_test_score"][rand_xgb.best_index_]),
        chosen_val_rmse,
        "Selected best ETA model from 24-config RandomizedSearchCV",
        is_final=True,
        test_metrics=(final_test_rmse, final_test_mae, final_test_r2),
    )

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(LOG_PATH, index=False)

    # Task 8: Save pipeline with compression (< 25 MB) and inspect artefact
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    model_sha256 = sha256_file(MODEL_PATH)
    assert model_size_mb < 25.0, f"Artefact too large: {model_size_mb:.2f} MB"
    print(f"Saved {MODEL_PATH} ({model_size_mb:.2f} MB) | Test RMSE: {final_test_rmse:.4f}")

    # Task 7: Residual and segment analysis on test set
    residuals = y_test - test_preds
    res_mean = float(np.mean(residuals))
    res_sd = float(np.std(residuals, ddof=1))

    test_eval = test_df.copy()
    test_eval["y_true"] = y_test
    test_eval["y_pred"] = test_preds
    test_eval["residual"] = residuals
    test_eval["dist_band"] = pd.cut(
        test_eval["distance_km"],
        bins=[0.0, 3.0, 7.0, np.inf],
        labels=["short (0-3 km]", "medium (3-7 km]", "long (>7 km]"],
        right=True,
    )

    city_seg_rows = []
    for c_name, grp in test_eval.groupby("city"):
        city_seg_rows.append(
            {
                "city": c_name,
                "n_orders": len(grp),
                "test_rmse": rmse_score(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy()),
                "residual_sd": float(grp["residual"].std(ddof=1)),
            }
        )
    city_seg_df = pd.DataFrame(city_seg_rows)

    dist_seg_rows = []
    for b_label in ["short (0-3 km]", "medium (3-7 km]", "long (>7 km]"]:
        grp = test_eval[test_eval["dist_band"] == b_label]
        dist_seg_rows.append(
            {
                "segment": str(b_label),
                "n_orders": len(grp),
                "test_rmse": rmse_score(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy()),
                "residual_sd": float(grp["residual"].std(ddof=1)),
            }
        )
    missing_dist_grp = test_eval[test_eval["distance_km"].isna()]
    dist_seg_rows.append(
        {
            "segment": "distance missing",
            "n_orders": len(missing_dist_grp),
            "test_rmse": rmse_score(
                missing_dist_grp["y_true"].to_numpy(), missing_dist_grp["y_pred"].to_numpy()
            ),
            "residual_sd": float(missing_dist_grp["residual"].std(ddof=1)),
        }
    )
    dist_seg_df = pd.DataFrame(dist_seg_rows)

    pct_reduction = (baseline_test_rmse - final_test_rmse) / baseline_test_rmse * 100.0
    meets_target = pct_reduction >= 30.0

    # Write reports/partB_eta_model.md
    md: List[str] = []
    md.append("# Part B — Stage 1: Delivery-Time (ETA) Regression Model\n")
    md.append("## 1. Problem Framing and Success Criterion\n")
    md.append(
        "To give customers a delivery-time estimate they can trust, we frame ETA prediction as a supervised regression task "
        "predicting continuous `delivery_time_min` at order placement, evaluated by Root Mean Squared Error (RMSE, in minutes) "
        "so larger late-delivery errors are penalised quadratically."
    )
    md.append(f"- Mean baseline test RMSE: **{baseline_test_rmse:.4f} minutes**\n")
    md.append(f"- 30% reduction target threshold: **<= {target_test_rmse:.4f} minutes**\n")
    md.append(
        f"- Chosen final model (`FINAL` in `experiments/experiment_log.csv`) test RMSE: **{final_test_rmse:.4f} minutes** "
        f"(**{pct_reduction:.2f}%** reduction vs. baseline; meets >=30% target: **{meets_target}**)\n"
    )

    md.append("## 2. Leakage Register and Feature Design\n")
    md.append("| Column / Feature | Status | Decision & Reason |")
    md.append("|---|---|---|")
    md.append("| `delivery_time_min` | Excluded | Target variable; unavailable at prediction time. |")
    md.append("| `cancelled` | Excluded | Post-order / outcome label; not known when showing initial ETA. |")
    md.append("| `refund_issued` | Excluded | Post-outcome financial action; leaks order completion/cancellation status. |")
    md.append("| `order_id` | Excluded | Row identifier with no generalisable predictive signal. |")
    md.append("| `prep_time_min` | Included (kept) | Included as an operational kitchen prep signal in this offline/batch pipeline; if live prep time is unconfirmed at checkout, serving can fall back to restaurant historical prep statistics. |")
    md.append("| `rider_load` | Included (kept) | Included as a dispatch congestion indicator in this pipeline; if live rider queue load is unavailable before assignment, serving can substitute city/hour congestion estimates. |")
    md.append("\n- `build_features(df, freq_counts)` runs as the first step (`FunctionTransformer`) of every saved pipeline using training-only `freq_counts` (no target information used).")
    md.append(f"- Linear design matrix rank check (with intercept): **{mat_rank} / {expected_rank}** (full column rank confirmed).")

    md.append("\n## 3. Linear Model, KNN (`k = 3..31`), and Regularisation\n")
    md.append("### Top 3 Linear Regression Coefficients (by Absolute Value, `drop='first'`)\n")
    md.append("| Feature | Coefficient (minutes vs. reference) |")
    md.append("|---|---:|")
    for fname, cval in top3_lin_coefs:
        md.append(f"| `{fname}` | {cval:.4f} |")

    md.append("\n### KNN 5-Fold Cross-Validation RMSE by Odd `k`\n")
    knn_table_df = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std"])
    md.append(knn_table_df.to_markdown(index=False))

    md.append("\n### Ridge, Lasso, and ElasticNet (8-Point Log Grid)\n")
    reg_table_df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "best_alpha": round(r["best_alpha"], 6),
                "cv_rmse": round(r["cv_rmse"], 4),
                "val_rmse": round(r["val_rmse"], 4),
                "zeroed_coefs": r["zero_count"],
                "zeroed_features": ", ".join(r["zero_features"]) if r["zero_features"] else "none",
            }
            for r in reg_summary
        ]
    )
    md.append(reg_table_df.to_markdown(index=False))
    md.append(
        "\nLasso uses an L1 penalty whose subgradient has a constant magnitude at zero, pulling weak or redundant coefficients "
        "all the way to exact zero (meaning a zeroed dummy has no extra effect beyond its baseline category), whereas Ridge's "
        "smooth L2 penalty shrinks coefficients proportionally toward zero without setting them to exact zero."
    )

    md.append("\n## 4. Tree Ensembles, Tuning, and Experiment Log\n")
    md.append(
        f"- Random Forest (`n_estimators=150`, `min_samples_leaf=10` on 80% train split): OOB $R^2$ = **{rf_oob_r2:.4f}**, "
        f"Validation $R^2$ = **{rf_val_r2:.4f}**, Test $R^2$ (reporting only) = **{rf_test_r2:.4f}**."
    )
    md.append(
        f"- XGBoost with early stopping on validation split: best iteration = **{xgb_es_best_iter}**, validation RMSE = **{xgb_es_val_rmse:.4f}**."
    )
    md.append(f"- Total logged runs in `experiments/experiment_log.csv`: **{len(log_df)}** (test metrics populated only on `FINAL`).")

    md.append("\n### Random Forest Top 5 Features: Impurity vs. Permutation Importance\n")
    md.append("| Rank | Impurity Feature | Impurity Score | Permutation Feature | Permutation Importance |")
    md.append("|---:|---|---:|---|---:|")
    for idx in range(5):
        f_imp, v_imp = top5_impurity[idx]
        f_prm, v_prm = top5_perm[idx]
        md.append(f"| {idx + 1} | `{f_imp}` | {v_imp:.4f} | `{f_prm}` | {v_prm:.4f} |")
    md.append(
        "\nImpurity and permutation importance can disagree because impurity measures split gain on training data (favouring high-cardinality "
        "or correlated features), whereas permutation importance measures validation error increase when a feature is shuffled."
    )

    md.append("\n## 5. Test-Set Residual and Segment Analysis\n")
    md.append(
        f"- Overall test set (`n={len(test_df)}`): MAE = **{final_test_mae:.4f} min**, RMSE = **{final_test_rmse:.4f} min**, "
        f"$R^2$ = **{final_test_r2:.4f}**, residual mean = **{res_mean:.4f} min**, residual SD = **{res_sd:.4f} min**."
    )
    md.append("\n### Test RMSE by City\n")
    md.append(city_seg_df.round(4).to_markdown(index=False))
    md.append("\n### Test RMSE by Distance Band (and Missing Distance)\n")
    md.append(dist_seg_df.round(4).to_markdown(index=False))

    sds_by_band = dist_seg_df.iloc[:3]["residual_sd"].tolist()
    widens = sds_by_band[2] > sds_by_band[0]
    md.append(
        f"\n- Spread across distance bands: residual SDs are short={sds_by_band[0]:.4f}, medium={sds_by_band[1]:.4f}, "
        f"long={sds_by_band[2]:.4f}. {'Error spread widens on longer trips, so displaying a distance-aware ETA range/buffer rather than a single rigid point estimate helps set realistic expectations.' if widens else 'Error spread does not strictly widen across distance bands, though a range buffer still protects against tail delays.'}"
    )
    md.append(
        f"\n- Business translation: a typical ETA prediction is off by about **{final_test_mae:.1f} minutes** on average (RMSE **{final_test_rmse:.1f} minutes**). "
        f"The model is least reliable on segments with higher residual dispersion/RMSE (such as long-distance or missing-distance orders) and assumes offline feature availability matching training definitions."
    )

    md.append("\n## 6. Saved Artefact and Security Note\n")
    md.append(f"- Saved pipeline path: `{MODEL_PATH}` (**{model_size_mb:.2f} MB**, < 25 MB limit)\n")
    md.append(f"- Artefact SHA-256: `{model_sha256}`\n")
    md.append(
        "- **Security warning:** Never load a `.joblib` or pickle-based model file from an untrusted or unverified source, as deserialisation can execute arbitrary code."
    )

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_PATH} and {LOG_PATH}")


if __name__ == "__main__":
    main()