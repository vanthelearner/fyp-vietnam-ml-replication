# Reproducibility Guide

## Environment

The code was designed to run in Google Colab and in a local Python environment. Install dependencies from:

```bash
pip install -r requirements.txt
```

The original VN1Y rerun used Python packages listed in `requirements.txt`, including `numpy`, `pandas`, `scikit-learn`, `statsmodels`, `tensorflow`, and `pyarrow`.

## Run Order

Run the notebooks in this sequence:

1. `00_prepare_country_macro.ipynb`: prepares the Vietnam panel, merges the Vietnam risk-free rate, constructs excess returns, and adds macro predictors.
2. `01_linear_models.ipynb`: estimates OLS, Huber, elastic net, PLS, and PCR variants.
3. `02_tree_models.ipynb`: estimates gradient-boosted regression trees and random forests.
4. `03_nn_models.ipynb`: estimates one-, two-, and three-layer neural networks.
5. `99_master_comparison.ipynb`: builds comparison outputs across all completed model runs.
6. `04_vn30_sp500_benchmarks.ipynb`: constructs benchmark comparisons after model outputs exist.

## Main Output Locations

Full reruns write to:

```text
outputs/vietnam/macro_2008_2024_vn1y/
```

Key aggregate comparison outputs are:

```text
outputs/vietnam/macro_2008_2024_vn1y/comparisons/metrics_comparison.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/long_short_comparison.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/long_only_comparison.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/dm_display.csv
outputs/vietnam/macro_2008_2024_vn1y/comparisons/feature_coverage.csv
```

## Final Evidence Snapshot

`results_summary/` is a frozen aggregate snapshot from the final VN1Y rerun used for the dissertation draft. It is included so that readers can inspect the paper-level evidence without accessing licensed row-level data.

In the private local handover folder, the full VN1Y run should also be available under:

```text
data/
outputs/vietnam/macro_2008_2024_vn1y/
outputs/benchmarks/vn30_sp500_2016_2024/
```

## Expected Final VN1Y Run Shape

The final VN1Y run has:

- 24 model variants.
- 99,585 prepared stock-month rows.
- 61,575 out-of-sample prediction rows per model.
- 96 test months in the main comparison outputs.

Use `scripts/verify_result_summaries.py` to check that the included evidence snapshot still matches these headline counts.

Use `scripts/verify_private_handover.py` to check the local private data and output files.
