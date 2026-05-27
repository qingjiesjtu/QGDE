from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ("token_id", "position", "count", "ratio")


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_id_ratio_csv(path: str | Path) -> pd.DataFrame:
    """Read a processed token-count table used by the reproduction notebook."""
    table = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if (table["position"] <= 0).any():
        raise ValueError("positions must be positive after trimming initial tokens")
    return table


def load_demo_data(root: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root_path = Path(root) if root is not None else package_root()
    data_dir = root_path / "data" / "processed"
    source = read_id_ratio_csv(data_dir / "source_mc4_fr70_id_ratio.csv")
    target = read_id_ratio_csv(data_dir / "target_oscar_uniform_id_ratio.csv")
    return source, target


def load_metadata(root: str | Path | None = None) -> dict:
    root_path = Path(root) if root is not None else package_root()
    metadata_path = root_path / "data" / "processed" / "metadata.json"
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

