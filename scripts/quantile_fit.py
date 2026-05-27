from __future__ import annotations

import numpy as np
import statsmodels.api as sm


def sample_points(
    x: np.ndarray,
    y: np.ndarray,
    sample_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample points for faster fitting/evaluation while keeping determinism."""
    if sample_size <= 0 or len(x) <= sample_size:
        return x, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=sample_size, replace=False)
    return x[idx], y[idx]


def fit_quantile_family(
    x: np.ndarray,
    y: np.ndarray,
    quantiles: np.ndarray,
    fit_sample_size: int = 80_000,
    seed: int = 47,
) -> dict[float, np.ndarray]:
    """Fit linear quantile trends in Log(Token ID)/Log(Ratio) space."""
    x_fit, y_fit = sample_points(x, y, fit_sample_size, seed)
    design = sm.add_constant(x_fit)
    model = sm.QuantReg(y_fit, design)
    coefs: dict[float, np.ndarray] = {}
    for q in quantiles:
        q_float = float(q)
        try:
            result = model.fit(q=q_float, max_iter=5000, p_tol=1e-6)
            coefs[q_float] = np.asarray(result.params, dtype=np.float64)
        except Exception:
            # Deterministic fallback for environments where one quantile fit fails.
            slope, intercept = np.polyfit(x_fit, y_fit, 1)
            coefs[q_float] = np.asarray([intercept, slope], dtype=np.float64)
    return coefs
