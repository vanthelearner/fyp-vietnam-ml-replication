# Data Availability

This repository provides code, cleaned notebooks, aggregate model-output summaries, and paper-level evidence files. It does not redistribute the raw or processed stock-level data.

## Publicly Included

This repository includes:

- Python source code and cleaned notebooks.
- Aggregate model-performance summaries.
- Paper table CSVs and figure PDFs.
- Documentation for the data schema and reproducibility workflow.

## Required Licensed Inputs

Full reruns require data from licensed sources:

- Bloomberg-derived Vietnam stock-characteristic panel: `data/raw/ml_ready/Vietnam_ML_Master.csv`
- S&P Global Capital IQ Vietnam one-year government bond benchmark, processed as the risk-free-rate file: `data/reference/risk_free.csv`
- Vietnam country-level factor file for the macro specification: `data/reference/vnm_all_factors_monthly_vw_cap.csv`

Optional, for provenance of the risk-free-rate construction:

```text
data/reference/SPGlobal_MarketCharts_02-May-2026.xlsx
```

The public repository intentionally excludes raw Bloomberg exports, Capital IQ workbooks, processed stock-month panels, stock-level predictions, decile membership files, and full row-level model outputs.

Researchers who wish to discuss the required data inputs may contact me via GitHub or the contact details listed in the dissertation.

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

The raw and processed datasets cannot be redistributed without the relevant Bloomberg and S&P Global Capital IQ permissions. This repository should therefore be read as a code and aggregate-evidence release, not as a full open-data release.
