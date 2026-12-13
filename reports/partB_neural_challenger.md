# Part B — Stage 3: PyTorch Neural-Network Challenger

## 1. Architecture and Parameter Count Verification

- Layers: input (`d` features) -> `Linear(d, 64) -> BatchNorm1d(64) -> ReLU` -> `Linear(64, 32) -> BatchNorm1d(32) -> ReLU` -> `Linear(32, 1)` (no BatchNorm or ReLU on output).

- Weight initialisation: He / Kaiming normal (`nn.init.kaiming_normal_`) on linear layers.

- Parameter count check: formula = **4737**, `sum(p.numel())` = **4737** (exact match verified).

## 2. Training Loop, Scheduler, and Early Stopping

- Loss: `BCEWithLogitsLoss(pos_weight=14.2774)`, batch size = **256**, optimiser = `Adam`, scheduler = `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)`, early stopping on validation PR-AUC (patience = **8**, cap = **60** epochs).

- Best validation PR-AUC = **0.2260** at epoch **10**; stopped early = **True** (ran 18 epochs). Reload logit max diff = **0.000e+00**.

### Per-Epoch Training Log

|   epoch |   train_loss |   val_pr_auc |     lr |
|--------:|-------------:|-------------:|-------:|
|       1 |       1.3404 |       0.1297 | 0.001  |
|       2 |       1.1597 |       0.1557 | 0.001  |
|       3 |       1.104  |       0.1779 | 0.001  |
|       4 |       1.0622 |       0.1908 | 0.001  |
|       5 |       1.0371 |       0.2108 | 0.001  |
|       6 |       1.018  |       0.2208 | 0.001  |
|       7 |       0.9922 |       0.2189 | 0.001  |
|       8 |       0.9788 |       0.209  | 0.001  |
|       9 |       0.9547 |       0.2128 | 0.001  |
|      10 |       0.9505 |       0.226  | 0.001  |
|      11 |       0.9348 |       0.2187 | 0.001  |
|      12 |       0.9119 |       0.2165 | 0.001  |
|      13 |       0.8976 |       0.2145 | 0.001  |
|      14 |       0.8894 |       0.208  | 0.001  |
|      15 |       0.8713 |       0.2098 | 0.0005 |
|      16 |       0.8603 |       0.2093 | 0.0005 |
|      17 |       0.8539 |       0.209  | 0.0005 |
|      18 |       0.8458 |       0.2068 | 0.0005 |

## 3. Test-Set Comparison vs. Stage 2 Champion

| model                |   threshold |   test_pr_auc |   test_recall |   test_precision |   test_cost_per_1000_inr |
|:---------------------|------------:|--------------:|--------------:|-----------------:|-------------------------:|
| Stage 2 (lr_default) |        0.13 |        0.3362 |        0.5159 |           0.2596 |                  5261.29 |
| Stage 3 (CancelMLP)  |        0.13 |        0.3004 |        0.9745 |           0.0761 |                 11845.7  |

## 4. Serving Recommendation

Keep the Stage 2 lr_default model in production: on the test set it achieves PR-AUC 0.3362 (vs. 0.3004 for the MLP), recall 0.5159, precision 0.2596, and operating cost INR 5261.29 per 1,000 orders (vs. INR 11845.74 for the MLP). Tabular tree models handle mixed numeric, one-hot, and threshold features naturally with strong post-hoc tree explanations, whereas the neural challenger adds training complexity without lowering cost.