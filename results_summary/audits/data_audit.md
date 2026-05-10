# Data Audit

## Canonical output files for the manuscript

Use these as the primary source of empirical claims:

- `comparisons/metrics_comparison.csv`
- `comparisons/baseline_macro_comparison.csv`
- `comparisons/long_short_comparison.csv`
- `comparisons/dm_display.csv`
- `comparisons/dm_pvalue.csv`
- `comparisons/portfolio_curve_data.csv`
- `comparisons/split_summary.csv`

Use these as appendix-only support:

- `comparisons/feature_coverage.csv`
- `comparisons/preparation_diagnostics.csv`
- `comparisons/common_rows.csv`
- `linear_family_metrics.csv`
- `tree_family_metrics.csv`
- `nn_family_metrics.csv`
- `linear_family_variant_comparison.csv`
- `tree_family_variant_comparison.csv`
- `nn_family_variant_comparison.csv`
- per-model `feature_summary.csv`, `validation_trace.csv`, `split_diagnostics.csv`, `decile_summary.csv`

## Core empirical facts

- Common sample start: `2008-09-30`
- Common sample end: `2024-12-31`
- Analysis months: `184`
- Stock-month rows: `99,585`
- Stocks: `695`
- Macro factors appended in the macro variant: `8`
- Rolling design: `60` train / `24` validation / `12` test
- Rolling splits: `8`
- Scored test months: `96`

## Main findings to preserve

1. The leading stock-level forecast models are baseline `gbrt`, `elastic_net`, and `random_forest`.
   `gbrt_baseline` has the highest `R^2_{OOS}` and the best RMSE among the 24 models on the common prediction sample.

2. Macro augmentation usually worsens stock-level fit.
   The clearest deterioration appears in `gbrt`, `random_forest`, `elastic_net`, `ols_full`, `pcr`, and `pls`.

3. Neural networks are weak in this setting.
   All NN variants have negative `R^2_{OOS}`, and the macro-augmented NN models are materially worse than the baseline NN versions.

4. Economic significance is related to, but not identical with, forecast quality.
   Baseline tree models dominate on equal-weight long-short Sharpe, but some macro linear variants improve value-weighted spread performance.

5. Feature rankings are economically plausible, but scale comparisons across model families are not valid.
   Tree models use native feature importance; most linear and NN models use normalized `R^2`-drop diagnostics.

## Caveats that must be footnoted

1. Pairwise comparison rows are controlled.
   `common_rows.csv` shows that model-to-model comparisons use the same `61,575` prediction rows.

2. `months_scored` and `ic_months` are not the same object.
   Most models have `96` scored months but fewer valid IC months.

3. Thirteen target months have constant actual cross sections.
   In those months the actual return is constant across stocks, so cross-sectional IC is undefined. Strong IC claims should mention this.

4. `random_forest_macro` has additional undefined IC months.
   For several late-sample months the model produces constant within-month predictions, so IC is mechanically undefined.

5. `ols3` and `ols3_huber` do not identify macro effects.
   Their baseline and macro results are identical because those specifications never admit the macro feature block.

6. `age` is not in the final continuous model matrix.
   It survives in the repaired panel but fails the `75%` coverage rule and is excluded from the selected feature set.

## Appendix data-construction points to preserve

1. The target is rebuilt from next-month observed returns in the merge step.
2. The monthly panel keeps the last observed row within each ticker-month before modelling transforms.
3. The stock-level features are constructed from explicit Bloomberg fields rather than a raw field sweep.
4. The baseline and macro variants are forced onto the same common month set before model comparison.
