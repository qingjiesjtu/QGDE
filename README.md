# Quantile-Guided Density Estimation

This package provides an anonymized reproduction of the core QGDE workflow.

## What Is Included

- Source setting: mC4 four-language mixture with EN/FR/ZH/JA = 10/70/10/10.
- Target setting: OSCAR four-language uniform mixture.
- Main reproduction: Quantile Anchor Coverage (QAC) selection and QGDE
  token-level ratio estimation for `K=3..14`.

The processed data contain only numeric token-count statistics. Token strings
and local paths are not included.

## Directory Layout

```text
QG/
  README.md
  requirements.txt
  notebooks/
    reproduce_qgde_fr70.ipynb
  scripts/
    data_io.py
    quantile_fit.py
    qac_anchor_selection.py
    qgde.py
    metrics.py
    plotting.py
    run_reproduction.py
  data/
    processed/
      source_mc4_fr70_id_ratio.csv
      target_oscar_uniform_id_ratio.csv
      metadata.json
  outputs/
    figures/
    tables/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Interactive Reproduction

Open and run:

```bash
jupyter notebook notebooks/reproduce_qgde_fr70.ipynb
```

The notebook walks through:

1. loading the processed source and target statistics;
2. fitting quantile trends in `Log(Token ID)`/`Log(Ratio)` space;
3. selecting quantile anchors by QAC;
4. running QGDE for `K=3..14`;
5. saving a K-sweep table and figures under `outputs/`.

## Command-Line Reproduction

The same workflow can be run without the notebook:

```bash
python3 scripts/run_reproduction.py
```

Expected outputs:

- `outputs/tables/selected_anchors.csv`
- `outputs/tables/qgde_fr70_k_sweep.csv`
- `outputs/figures/source_distribution.png`
- `outputs/figures/best_quantile_trends.png`
- `outputs/figures/selected_quantile_trends.png` when running the notebook
- `outputs/figures/qgde_k_sweep.png`

With the default parameters, the best K-sweep row is expected to be around
`K=13` with token-level MRE near `2.76%`.

## Notes

The distribution figures use `Log(Token ID)` and `Log(Ratio)` axes. The metric
is the token-level mean relative error in log-ratio space, reported as a
percentage in the K-sweep table.
