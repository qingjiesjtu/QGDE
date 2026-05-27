from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


def _sample_positive_rows(
    table: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    plot_table = table[table["ratio"] > 0]
    if len(plot_table) > sample_size:
        plot_table = plot_table.iloc[rng.choice(len(plot_table), size=sample_size, replace=False)]
    return plot_table


def plot_source_distribution(
    source_table: pd.DataFrame,
    output_path: str | Path,
    sample_size: int = 30_000,
    seed: int = 7,
) -> None:
    table = _sample_positive_rows(source_table, sample_size, seed)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.scatter(
        np.log10(table["token_id"]),
        np.log10(table["ratio"]),
        s=3,
        alpha=0.18,
        linewidths=0,
        color="#2f6f8f",
    )
    ax.set_xlabel("Log(Token ID)")
    ax.set_ylabel("Log(Ratio)")
    ax.set_title("Token ID - Ratio Distribution")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _fit_display_quantile_lines(
    x: np.ndarray,
    y: np.ndarray,
    anchors: tuple[float, ...],
) -> dict[float, np.ndarray]:
    design = sm.add_constant(x)
    model = sm.QuantReg(y, design)
    lines: dict[float, np.ndarray] = {}
    for q in anchors:
        result = model.fit(q=float(q), max_iter=5000, p_tol=1e-6)
        lines[float(q)] = np.asarray(result.params, dtype=np.float64)
    return lines


def plot_quantile_trends(
    source_table: pd.DataFrame,
    coefs: dict[float, np.ndarray],
    anchors: tuple[float, ...],
    output_path: str | Path,
    sample_size: int = 30_000,
    seed: int = 11,
) -> None:
    table = _sample_positive_rows(source_table, sample_size, seed)
    x = np.log10(table["token_id"].to_numpy(dtype=np.float64))
    y = np.log10(table["ratio"].to_numpy(dtype=np.float64))
    x_grid = np.linspace(x.min(), x.max(), 250)
    display_lines = _fit_display_quantile_lines(x, y, anchors)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.scatter(x, y, s=3, alpha=0.14, linewidths=0, color="#8a8f98")
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(anchors)))
    for q, color in zip(anchors, colors):
        beta = display_lines[float(q)]
        y_grid = beta[0] + beta[1] * x_grid
        ax.plot(x_grid, y_grid, lw=1.5, color=color, label=f"tau={q:.2f}")
    ax.set_xlabel("Log(Token ID)")
    ax.set_ylabel("Log(Ratio)")
    ax.set_title("Quantile Trends")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_k_sweep(results: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax1 = plt.subplots(figsize=(5.5, 3.8))
    ax1.plot(results["K"], results["mean_rel_err_percent"], marker="o", color="#006d77")
    ax1.set_xlabel("Number of quantile anchors K")
    ax1.set_ylabel("Token-level MRE (%)", color="#006d77")
    ax1.tick_params(axis="y", labelcolor="#006d77")

    ax2 = ax1.twinx()
    ax2.plot(results["K"], 100.0 * results["qac_coverage_ratio"], marker="s", color="#aa4a44")
    ax2.set_ylabel("QAC coverage (%)", color="#aa4a44")
    ax2.tick_params(axis="y", labelcolor="#aa4a44")

    ax1.set_title("QGDE K sweep")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
