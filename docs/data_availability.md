# Data Availability

## Two Versions Of The Same Folder

This folder is designed to support both a private handover and a public GitHub release.

- The private local folder may contain licensed raw inputs, processed data, and full outputs under `data/` and `outputs/`.
- The public GitHub version excludes those files through `.gitignore` and retains code, documentation, cleaned notebooks, and aggregate evidence only.

## Publicly Included

This replication package includes:

- Python source code and cleaned notebooks.
- Aggregate model-performance summaries.
- Paper table CSVs and figure PDFs used in the final VN1Y draft.
- A manifest of excluded restricted files.

## Included Only In The Private Local Handover

The following files may be present locally but are intentionally excluded from public release:

- Bloomberg-derived stock panel: `data/raw/ml_ready/Vietnam_ML_Master.csv`
- S&P Global Capital IQ export: `data/reference/SPGlobal_MarketCharts_02-May-2026.xlsx`
- Vietnam one-year bond risk-free-rate file: `data/reference/risk_free.csv`
- Country factor input file: `data/reference/vnm_all_factors_monthly_vw_cap.csv`
- Processed stock-month model panel: `data/processed/vietnam/macro_2008_2024_vn1y/prepared_panel.csv`
- Full VN1Y model outputs containing stock-level predictions and decile membership: `outputs/vietnam/macro_2008_2024_vn1y/`
- Full VN30-style benchmark outputs: `outputs/benchmarks/vn30_sp500_2016_2024/`

The file `private_archive_manifest/private_handover_manifest.csv` records relative paths, file sizes, and hashes for the ignored private files in the local handover folder.

## Required Private Inputs For Full Reproduction

If the private handover files are absent, place the following files in the repository before running from scratch:

```text
data/raw/ml_ready/Vietnam_ML_Master.csv
data/reference/risk_free.csv
data/reference/vnm_all_factors_monthly_vw_cap.csv
```

Optional, for provenance of the risk-free-rate construction:

```text
data/reference/SPGlobal_MarketCharts_02-May-2026.xlsx
```

## Risk-Free Rate

The main dissertation results use a local Vietnam one-year government bond benchmark as the risk-free-rate proxy. The expected processed file is:

```text
data/reference/risk_free.csv
```

with columns:

```text
observation_date,VN_1Y_BOND
```

`VN_1Y_BOND` is the annualized yield series used by the preparation code to construct the monthly excess-return target.

## Licensing Note

The raw and processed datasets cannot be redistributed without checking the relevant Bloomberg and S&P Global Capital IQ license terms. The public repository is therefore a code and aggregate-evidence release, not a full open-data release.
