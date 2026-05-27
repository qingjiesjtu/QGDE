from __future__ import annotations

import numpy as np
import pandas as pd

from metrics import EPS, evaluate_ratio_prediction


def reference_points_from_frame(
    table: pd.DataFrame,
    x_column: str = "position",
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted reference points in Log(Token ID)/Log(Ratio) space."""
    ratio = table["ratio"].to_numpy(dtype=np.float64)
    x_raw = table[x_column].to_numpy(dtype=np.float64)
    mask = ratio > 0
    x = np.log(x_raw[mask])
    y = np.log(np.maximum(ratio[mask], EPS))
    order = np.argsort(x)
    return x[order], y[order]


def target_x_from_frame(table: pd.DataFrame, x_column: str = "position") -> np.ndarray:
    return np.log(table[x_column].to_numpy(dtype=np.float64))


def precompute_local_supports(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    x_target: np.ndarray,
    coefs: dict[float, np.ndarray],
    quantiles: list[float],
    h_x: float = 0.03,
    h_y: float = 0.12,
    max_neighbors: int = 128,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute candidate log-ratios and local density weights for all targets."""
    betas = np.asarray([coefs[q] for q in quantiles], dtype=np.float64)
    n = len(x_target)
    q = len(quantiles)
    z_all = np.empty((n, q), dtype=np.float64)
    w_all = np.empty((n, q), dtype=np.float64)

    left_all = np.searchsorted(x_ref, x_target - h_x, side="left")
    right_all = np.searchsorted(x_ref, x_target + h_x, side="right")

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xs = x_target[start:end]
        z = betas[:, 0][None, :] + xs[:, None] * betas[:, 1][None, :]
        z_all[start:end] = z

        batch_size = end - start
        neigh_y = np.zeros((batch_size, max_neighbors), dtype=np.float64)
        valid = np.zeros((batch_size, max_neighbors), dtype=np.bool_)
        for row, i in enumerate(range(start, end)):
            left = int(left_all[i])
            right = int(right_all[i])
            count = right - left
            if count <= 0:
                continue
            if count <= max_neighbors:
                idx = np.arange(left, right, dtype=np.int64)
            else:
                idx = np.linspace(left, right - 1, max_neighbors, dtype=np.int64)
            m = len(idx)
            neigh_y[row, :m] = y_ref[idx]
            valid[row, :m] = True

        diff = neigh_y[:, :, None] - z[:, None, :]
        kernel = np.exp(-(diff * diff) / (2.0 * h_y * h_y))
        kernel *= valid[:, :, None]
        w = np.sum(kernel, axis=1)
        empty = np.sum(valid, axis=1) == 0
        if np.any(empty):
            w[empty, :] = 1.0
        w_all[start:end] = np.maximum(w, EPS)

    return z_all, w_all


def predict_for_anchor_indices(
    z_all: np.ndarray,
    w_all: np.ndarray,
    indices: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Combine quantile candidates with normalized local density weights."""
    z = z_all[:, indices]
    w = w_all[:, indices]
    denom = np.sum(w, axis=1, keepdims=True)
    bad = denom[:, 0] <= EPS
    if np.any(bad):
        w = w.copy()
        w[bad, :] = 1.0
        denom = np.sum(w, axis=1, keepdims=True)
    y_hat = np.sum((w / denom) * z, axis=1)
    raw = np.exp(np.clip(y_hat, -745.0, 50.0))
    raw = np.maximum(raw, EPS)
    pred_ratio = raw / np.maximum(float(np.sum(raw)), EPS)
    return y_hat, pred_ratio


def run_qgde_sweep(
    source_table: pd.DataFrame,
    target_table: pd.DataFrame,
    coefs: dict[float, np.ndarray],
    selected: dict[int, dict[str, object]],
    quantiles: list[float],
    h_x: float = 0.03,
    h_y: float = 0.12,
    max_neighbors: int = 128,
    chunk_size: int = 1024,
    x_column: str = "position",
) -> pd.DataFrame:
    x_ref, y_ref = reference_points_from_frame(source_table, x_column=x_column)
    x_target = target_x_from_frame(target_table, x_column=x_column)
    true_ratio = target_table["ratio"].to_numpy(dtype=np.float64)
    z_all, w_all = precompute_local_supports(
        x_ref,
        y_ref,
        x_target,
        coefs,
        quantiles,
        h_x=h_x,
        h_y=h_y,
        max_neighbors=max_neighbors,
        chunk_size=chunk_size,
    )

    rows = []
    for k in sorted(selected):
        info = selected[k]
        _, pred_ratio = predict_for_anchor_indices(z_all, w_all, info["indices"])
        metrics = evaluate_ratio_prediction(true_ratio, pred_ratio)
        rows.append(
            {
                "K": k,
                "anchors": ",".join(f"{q:.2f}" for q in info["anchors"]),
                "qac": int(info["qac"]),
                "qac_coverage_ratio": float(info["coverage_ratio"]),
                **metrics,
                "mean_rel_err_percent": 100.0 * metrics["mean_rel_err_logratio"],
            }
        )
    return pd.DataFrame(rows)
