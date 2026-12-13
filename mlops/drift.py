from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) between reference and current numeric distributions."""
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(exp_clean), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(act_clean), 1), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: List[str],
) -> pd.DataFrame:
    """Compute PSI and two-sample KS p-value for each numeric feature."""
    rows: List[Dict[str, float | str]] = []
    for col in numeric_cols:
        ref_arr = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        cur_arr = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        psi_val = compute_psi(ref_arr, cur_arr, bins=10)
        ks_stat, ks_p = stats.ks_2samp(ref_arr, cur_arr)
        status = "stable" if psi_val < 0.10 else ("moderate_shift" if psi_val < 0.25 else "drift_alert")
        rows.append(
            {
                "feature": col,
                "psi": round(psi_val, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 4),
                "status": status,
            }
        )
    return pd.DataFrame(rows)