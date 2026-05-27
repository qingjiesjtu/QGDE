from __future__ import annotations

from itertools import combinations

import numpy as np

from quantile_fit import sample_points


def build_qac_masks(
    x: np.ndarray,
    y: np.ndarray,
    coefs: dict[float, np.ndarray],
    h_y: float = 0.12,
    eval_sample_size: int = 100_000,
    seed: int = 1047,
) -> tuple[list[float], np.ndarray, int]:
    """Build packed coverage masks for each candidate quantile trend."""
    x_eval, y_eval = sample_points(x, y, eval_sample_size, seed)
    quantiles = sorted(coefs.keys())
    masks = []
    for q in quantiles:
        beta = coefs[q]
        pred = beta[0] + beta[1] * x_eval
        masks.append(np.abs(y_eval - pred) < h_y)
    mask_bits = np.packbits(np.asarray(masks, dtype=np.bool_), axis=1)
    return quantiles, mask_bits, len(x_eval)


def _count_union(mask_bits: np.ndarray, combo: tuple[int, ...], bit_counts: np.ndarray) -> int:
    union = mask_bits[combo[0]].copy()
    for idx in combo[1:]:
        union |= mask_bits[idx]
    return int(bit_counts[union].sum())


def select_anchors_by_qac(
    quantiles: list[float],
    mask_bits: np.ndarray,
    total_points: int,
    k_min: int = 3,
    k_max: int = 14,
) -> dict[int, dict[str, object]]:
    """Select quantile anchors by maximizing Quantile Anchor Coverage."""
    bit_counts = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    selected: dict[int, dict[str, object]] = {}
    n_quantiles = len(quantiles)
    for k in range(k_min, min(k_max, n_quantiles) + 1):
        best_qac = -1
        best_combo: tuple[int, ...] | None = None
        for combo in combinations(range(n_quantiles), k):
            qac = _count_union(mask_bits, combo, bit_counts)
            if qac > best_qac:
                best_qac = qac
                best_combo = combo
        if best_combo is None:
            raise RuntimeError(f"no anchor set found for K={k}")
        selected[k] = {
            "indices": best_combo,
            "anchors": tuple(quantiles[idx] for idx in best_combo),
            "qac": best_qac,
            "coverage_ratio": best_qac / total_points,
        }
    return selected

