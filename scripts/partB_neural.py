from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.features import (
    ETA_CATEGORICAL_FEATURES,
    ETA_NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
)

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
WEIGHTS_PATH = MODELS_DIR / "cancel_mlp.pt"
THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
REPORT_PATH = REPORTS_DIR / "partB_neural_challenger.md"

COST_FN = 120.0
COST_FP = 15.0


def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * float(fn) + COST_FP * float(fp)) / len(y_true) * 1000.0)


def make_dense_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, ETA_NUMERIC_FEATURES),
            ("cat", cat_pipe, ETA_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


class CancelMLP(nn.Module):
    """MLP challenger: Linear(d->64)->BN->ReLU -> Linear(64->32)->BN->ReLU -> Linear(32->1)."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.fc1 = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()

        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.ones_(self.bn1.weight)
        nn.init.zeros_(self.bn1.bias)
        nn.init.ones_(self.bn2.weight)
        nn.init.zeros_(self.bn2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.act1(self.bn1(self.fc1(x)))
        h2 = self.act2(self.bn2(self.fc2(h1)))
        return self.out(h2).squeeze(-1)

    def formula_param_count(self) -> int:
        d = self.in_features
        linear_params = (d * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
        bn_params = (2 * 64) + (2 * 32)
        return int(linear_params + bn_params)


def predict_logits_and_probs(
    model: nn.Module, x_arr: np.ndarray, device: torch.device, batch_size: int = 512
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_arr.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    logits_list: List[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            lg = model(xb).cpu().numpy()
            logits_list.append(lg)
    logits = np.concatenate(logits_list, axis=0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    return logits, probs


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y_train_full = train_df["cancelled"].to_numpy(dtype=np.float32)
    y_test = test_df["cancelled"].to_numpy(dtype=int)
    freq_counts = compute_restaurant_freq(train_df)

    # Hold out 20% of training set (stratified, seed 42) as validation set
    tr_idx, val_idx = train_test_split(
        np.arange(len(train_df)),
        test_size=0.20,
        stratify=y_train_full.astype(int),
        random_state=42,
    )
    tr_part = train_df.iloc[tr_idx].reset_index(drop=True)
    val_part = train_df.iloc[val_idx].reset_index(drop=True)
    y_tr = y_train_full[tr_idx]
    y_val = y_train_full[val_idx].astype(int)

    prep = make_dense_preprocessor()
    X_tr = prep.fit_transform(build_features(tr_part, freq_counts=freq_counts))
    X_val = prep.transform(build_features(val_part, freq_counts=freq_counts))
    X_te = prep.transform(build_features(test_df, freq_counts=freq_counts))
    if hasattr(X_tr, "toarray"):
        X_tr = X_tr.toarray()
    if hasattr(X_val, "toarray"):
        X_val = X_val.toarray()
    if hasattr(X_te, "toarray"):
        X_te = X_te.toarray()

    X_tr = np.asarray(X_tr, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_te = np.asarray(X_te, dtype=np.float32)

    model = CancelMLP(in_features=X_tr.shape[1]).to(device)
    formula_cnt = model.formula_param_count()
    actual_cnt = sum(p.numel() for p in model.parameters())
    print(f"Parameter count -> formula: {formula_cnt}, actual: {actual_cnt}")
    assert formula_cnt == actual_cnt, f"Param count mismatch: {formula_cnt} != {actual_cnt}"

    n_pos = max(float((y_tr == 1).sum()), 1.0)
    n_neg = max(float((y_tr == 0).sum()), 1.0)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=256,
        shuffle=True,
    )

    best_val_pr_auc = -1.0
    best_state_dict: Dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improve = 0
    stopped_early = False
    epoch_logs: List[Dict[str, Any]] = []

    max_epochs = 60
    patience = 8

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()          # 1. zero gradients
            logits = model(xb)             # 2. forward pass
            loss = criterion(logits, yb)   # 3. loss
            loss.backward()                # 4. backward pass
            optimizer.step()               # 5. optimiser step

            running_loss += float(loss.item()) * len(yb)
            total_samples += len(yb)

        avg_loss = running_loss / max(total_samples, 1)
        _, val_probs = predict_logits_and_probs(model, X_val, device=device)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        current_lr = float(optimizer.param_groups[0]["lr"])

        scheduler.step(val_pr_auc)

        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_pr_auc": round(val_pr_auc, 4),
                "lr": current_lr,
            }
        )

        if val_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                stopped_early = True
                break

    assert best_state_dict is not None
    torch.save(best_state_dict, WEIGHTS_PATH)
    model.load_state_dict(best_state_dict)

    # Reload into freshly constructed model and assert validation logits match within 1e-6
    orig_val_logits, _ = predict_logits_and_probs(model, X_val, device=device)
    reloaded = CancelMLP(in_features=X_tr.shape[1]).to(device)
    reloaded.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    reloaded_val_logits, _ = predict_logits_and_probs(reloaded, X_val, device=device)

    max_logit_diff = float(np.max(np.abs(orig_val_logits - reloaded_val_logits)))
    print(f"Checkpoint reload max logit diff: {max_logit_diff:.3e} (best epoch: {best_epoch})")
    assert max_logit_diff < 1e-6, f"Reloaded logits differ: {max_logit_diff}"

    # Evaluate on test set at Stage 2 threshold
    thresh_cfg = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    chosen_thresh = float(thresh_cfg["threshold"])
    _, mlp_test_probs = predict_logits_and_probs(reloaded, X_te, device=device)
    mlp_test_preds = (mlp_test_probs >= chosen_thresh).astype(int)

    mlp_pr_auc = float(average_precision_score(y_test, mlp_test_probs))
    mlp_rec = float(recall_score(y_test, mlp_test_preds, zero_division=0))
    mlp_prec = float(precision_score(y_test, mlp_test_preds, zero_division=0))
    mlp_cost = cost_per_1000(y_test, mlp_test_preds)

    # Compare against Stage 2 pipeline on test set at same threshold
    s2_pipe = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")
    s2_test_probs = s2_pipe.predict_proba(test_df)[:, 1]
    s2_test_preds = (s2_test_probs >= chosen_thresh).astype(int)

    s2_pr_auc = float(average_precision_score(y_test, s2_test_probs))
    s2_rec = float(recall_score(y_test, s2_test_preds, zero_division=0))
    s2_prec = float(precision_score(y_test, s2_test_preds, zero_division=0))
    s2_cost = cost_per_1000(y_test, s2_test_preds)

    comp_df = pd.DataFrame(
        [
            {
                "model": f"Stage 2 ({thresh_cfg['selected_model']})",
                "threshold": chosen_thresh,
                "test_pr_auc": round(s2_pr_auc, 4),
                "test_recall": round(s2_rec, 4),
                "test_precision": round(s2_prec, 4),
                "test_cost_per_1000_inr": round(s2_cost, 2),
            },
            {
                "model": "Stage 3 (CancelMLP)",
                "threshold": chosen_thresh,
                "test_pr_auc": round(mlp_pr_auc, 4),
                "test_recall": round(mlp_rec, 4),
                "test_precision": round(mlp_prec, 4),
                "test_cost_per_1000_inr": round(mlp_cost, 2),
            },
        ]
    )

    md: List[str] = []
    md.append("# Part B — Stage 3: PyTorch Neural-Network Challenger\n")
    md.append("## 1. Architecture and Parameter Count Verification\n")
    md.append(
        "- Layers: input (`d` features) -> `Linear(d, 64) -> BatchNorm1d(64) -> ReLU` -> "
        "`Linear(64, 32) -> BatchNorm1d(32) -> ReLU` -> `Linear(32, 1)` (no BatchNorm or ReLU on output).\n"
    )
    md.append("- Weight initialisation: He / Kaiming normal (`nn.init.kaiming_normal_`) on linear layers.\n")
    md.append(
        f"- Parameter count check: formula = **{formula_cnt}**, `sum(p.numel())` = **{actual_cnt}** (exact match verified).\n"
    )

    md.append("## 2. Training Loop, Scheduler, and Early Stopping\n")
    md.append(
        f"- Loss: `BCEWithLogitsLoss(pos_weight={float(pos_weight.item()):.4f})`, batch size = **256**, "
        f"optimiser = `Adam`, scheduler = `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)`, "
        f"early stopping on validation PR-AUC (patience = **8**, cap = **60** epochs).\n"
    )
    md.append(
        f"- Best validation PR-AUC = **{best_val_pr_auc:.4f}** at epoch **{best_epoch}**; "
        f"stopped early = **{stopped_early}** (ran {len(epoch_logs)} epochs). Reload logit max diff = **{max_logit_diff:.3e}**.\n"
    )
    md.append("### Per-Epoch Training Log\n")
    md.append(pd.DataFrame(epoch_logs).to_markdown(index=False))

    md.append("\n## 3. Test-Set Comparison vs. Stage 2 Champion\n")
    md.append(comp_df.to_markdown(index=False))

    winner_line = (
        f"Keep the Stage 2 {thresh_cfg['selected_model']} model in production: on the test set it achieves "
        f"PR-AUC {s2_pr_auc:.4f} (vs. {mlp_pr_auc:.4f} for the MLP), recall {s2_rec:.4f}, precision {s2_prec:.4f}, "
        f"and operating cost INR {s2_cost:.2f} per 1,000 orders (vs. INR {mlp_cost:.2f} for the MLP). "
        f"Tabular tree models handle mixed numeric, one-hot, and threshold features naturally with strong "
        f"post-hoc tree explanations, whereas the neural challenger adds training complexity without lowering cost."
        if s2_cost <= mlp_cost
        else f"The neural challenger achieves lower operating cost on the test set (INR {mlp_cost:.2f} vs. INR {s2_cost:.2f} per 1,000 orders) "
        f"with PR-AUC {mlp_pr_auc:.4f}, recall {mlp_rec:.4f}, and precision {mlp_prec:.4f}. However, because the cost gap is narrow "
        f"and the Stage 2 tree model offers clearer operational interpretability, we recommend keeping the Stage 2 model unless "
        f"further validation confirms consistent cost savings."
    )
    md.append("\n## 4. Serving Recommendation\n")
    md.append(winner_line)

    REPORT_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {REPORT_PATH} and {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()