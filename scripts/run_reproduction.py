from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import load_demo_data, load_metadata, package_root
from plotting import plot_k_sweep, plot_quantile_trends, plot_source_distribution
from qac_anchor_selection import build_qac_masks, select_anchors_by_qac
from qgde import reference_points_from_frame, run_qgde_sweep
from quantile_fit import fit_quantile_family


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the anonymous QGDE reproduction.")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=14)
    parser.add_argument("--q-start", type=float, default=0.05)
    parser.add_argument("--q-end", type=float, default=0.95)
    parser.add_argument("--q-step", type=float, default=0.05)
    parser.add_argument("--h-x", type=float, default=0.03)
    parser.add_argument("--h-y", type=float, default=0.12)
    parser.add_argument("--qac-h-y", type=float, default=0.12)
    parser.add_argument("--max-neighbors", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--fit-sample-size", type=int, default=80_000)
    parser.add_argument("--qac-eval-sample-size", type=int, default=100_000)
    parser.add_argument("--fit-seed", type=int, default=47)
    parser.add_argument("--qac-seed", type=int, default=1047)
    args = parser.parse_args()

    root = package_root()
    output_tables = root / "outputs" / "tables"
    output_figures = root / "outputs" / "figures"
    output_tables.mkdir(parents=True, exist_ok=True)
    output_figures.mkdir(parents=True, exist_ok=True)

    source, target = load_demo_data(root)
    metadata = load_metadata(root)
    print(f"source={metadata['source']['name']}")
    print(f"target={metadata['target']['name']}")
    print(f"source_rows={len(source)} target_rows={len(target)}")

    quantile_grid = np.round(
        np.arange(args.q_start, args.q_end + args.q_step / 2.0, args.q_step),
        6,
    )
    x_ref, y_ref = reference_points_from_frame(source, x_column="position")
    coefs = fit_quantile_family(
        x_ref,
        y_ref,
        quantile_grid,
        fit_sample_size=args.fit_sample_size,
        seed=args.fit_seed,
    )
    quantiles, qac_masks, qac_total = build_qac_masks(
        x_ref,
        y_ref,
        coefs,
        h_y=args.qac_h_y,
        eval_sample_size=args.qac_eval_sample_size,
        seed=args.qac_seed,
    )
    selected = select_anchors_by_qac(
        quantiles,
        qac_masks,
        qac_total,
        k_min=args.k_min,
        k_max=args.k_max,
    )
    anchor_rows = [
        {
            "K": k,
            "anchors": ",".join(f"{q:.2f}" for q in info["anchors"]),
            "qac": int(info["qac"]),
            "qac_coverage_ratio": float(info["coverage_ratio"]),
        }
        for k, info in selected.items()
    ]
    anchors = pd.DataFrame(anchor_rows)
    anchors.to_csv(output_tables / "selected_anchors.csv", index=False)

    results = run_qgde_sweep(
        source,
        target,
        coefs,
        selected,
        quantiles,
        h_x=args.h_x,
        h_y=args.h_y,
        max_neighbors=args.max_neighbors,
        chunk_size=args.chunk_size,
        x_column="position",
    )
    results.to_csv(output_tables / "qgde_fr70_k_sweep.csv", index=False)

    best = results.loc[results["mean_rel_err_percent"].idxmin()]
    print(results[["K", "anchors", "qac_coverage_ratio", "mean_rel_err_percent"]].to_string(index=False))
    print(
        "best: "
        f"K={int(best['K'])}, "
        f"MRE={best['mean_rel_err_percent']:.3f}%, "
        f"anchors={best['anchors']}"
    )

    plot_source_distribution(source, output_figures / "source_distribution.png")
    plot_quantile_trends(
        source,
        coefs,
        selected[int(best["K"])]["anchors"],
        output_figures / "best_quantile_trends.png",
    )
    plot_k_sweep(results, output_figures / "qgde_k_sweep.png")


if __name__ == "__main__":
    main()

