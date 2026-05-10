# Reproducibility Guide

## Environment

The code was designed to run in Google Colab and in a local Python environment. Install dependencies from:

```bash
pip install -r requirements.txt
```

The final pipeline uses packages listed in `requirements.txt`, including `numpy`, `pandas`, `scikit-learn`, `statsmodels`, `tensorflow`, and `pyarrow`.

## Run Order

Run the notebooks in this sequence:

1. `00_prepare_country_macro.ipynb`: prepares the Vietnam panel, merges the Vietnam one-year risk-free-rate input, constructs excess returns, and adds macro predictors.
2. `01_linear_models.ipynb`: estimates OLS, Huber, elastic net, PLS, and PCR variants.
3. `02_tree_models.ipynb`: estimates gradient-boosted regression trees and random forests.
4. `03_nn_models.ipynb`: estimates one-, two-, and three-layer neural networks.
5. `99_master_comparison.ipynb`: builds comparison outputs across all completed model runs.
6. `04_vn30_benchmark.ipynb`: constructs the VN30-style benchmark comparison after model outputs exist.

## Main Output Locations

Full reruns write to the internal run group:

```text
outputs/vietnam/macro_2008_2024_vn1y/
```

In this path name, `vn1y` denotes the Vietnam one-year risk-free-rate specification.

Key aggregate comparison outputs are:

```text
outputs/vietnam/macro_2008_2024_vn1y/comparisons/metrics_comparison.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/long_short_comparison.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/long_only_comparison.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/dm_display.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/feature_coverage.csv
```

## Included Evidence Snapshot

`results_summary/` is a frozen aggregate snapshot from the final dissertation run. It allows readers to inspect the paper-level evidence without access to licensed row-level data.

The final run has:

- 24 model variants.
- 99,585 prepared stock-month rows.
- 61,575 out-of-sample prediction rows per model.
- 96 test months in the main comparison outputs.

Use `scripts/verify_result_summaries.py` to check that the included evidence snapshot still matches these headline counts.
