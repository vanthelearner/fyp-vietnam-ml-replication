# Result Files

## Public Result Snapshot

The folder `results_summary/` contains aggregate evidence copied from the final VN1Y rerun and the final dissertation evidence folder.

## Model Comparison Outputs

`results_summary/model_outputs/comparisons/` contains aggregate model-level CSV files, including:

- `metrics_comparison.csv`: predictive-performance metrics across all model variants.
- `long_short_comparison.csv`: top-minus-bottom long-short portfolio summaries.
- `long_only_comparison.csv`: long-only portfolio summaries.
- `baseline_macro_comparison.csv`: baseline versus macro specification comparison.
- `dm_display.csv`, `dm_pvalue.csv`, `dm_statistic.csv`: Diebold-Mariano comparison outputs.
- `feature_coverage.csv`: feature-availability summary.
- `portfolio_curve_data.csv`: aggregate portfolio curve data used for visual evidence.
- `preparation_diagnostics.csv`, `split_summary.csv`, `common_rows.csv`: sample and preparation diagnostics.

The row-level `prepared_panel_snapshot.csv` is intentionally excluded.

## Per-Model Summaries

`results_summary/model_outputs/model_summaries/` contains selected summary files for each model:

- `config.csv`
- `metrics.csv`
- `strategy_summary.csv`
- `feature_summary.csv`
- `fit_summary.csv`
- `split_diagnostics.csv`

It excludes predictions, decile membership, and row-level portfolio assignment files.

## Paper Evidence

`results_summary/paper_tables/` contains CSV inputs for dissertation tables.

`results_summary/paper_figures/` contains figure PDFs generated for the dissertation evidence set.

`results_summary/audits/` contains audit notes and reference checks used during the final paper revision.

## Benchmark Evidence

`results_summary/benchmark/` contains aggregate benchmark summaries and curve data from the VN30-style benchmark exercise. Stock-level VN30 membership files are excluded from public release.

The complete local private benchmark output, if present, is stored at:

```text
outputs/benchmarks/vn30_sp500_2016_2024/
```

This private output includes the full VN30 proxy membership and monthly benchmark files.
