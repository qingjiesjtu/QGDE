from __future__ import annotations

import numpy as np


EPS = 1e-300


def evaluate_ratio_prediction(true_ratio: np.ndarray, pred_ratio: np.ndarray) -> dict[str, float]:
    """Compute the token-level log-ratio relative error used in the paper."""
    true_logratio = np.log(np.maximum(true_ratio, EPS))
    pred_logratio = np.log(np.maximum(pred_ratio, EPS))
    diff = pred_logratio - true_logratio
    mask = np.abs(true_logratio) >= 1e-12
    rel = np.abs(diff[mask] / true_logratio[mask])
    return {
        "mean_rel_err_logratio": float(np.mean(rel)),
        "median_rel_err_logratio": float(np.median(rel)),
        "mean_abs_err_logratio": float(np.mean(np.abs(diff))),
        "max_abs_err_logratio": float(np.max(np.abs(diff))),
    }

