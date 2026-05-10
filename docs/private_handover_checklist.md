# Private Handover Checklist

This checklist is for the complete local folder that can be handed to a marker for reliability review. These files are intentionally ignored by Git and should not be pushed to the public GitHub repository.

## Included Private VN1Y Data

- Raw Bloomberg-derived Vietnam panel: `data/raw/ml_ready/Vietnam_ML_Master.csv`
- Capital IQ source workbook for the Vietnam one-year benchmark: `data/reference/SPGlobal_MarketCharts_02-May-2026.xlsx`
- Processed Vietnam risk-free-rate file: `data/reference/risk_free.csv`
- Vietnam macro factor file: `data/reference/vnm_all_factors_monthly_vw_cap.csv`
- Final prepared VN1Y model panel: `data/processed/vietnam/macro_2008_2024_vn1y/prepared_panel.csv`

## Included Private VN1Y Outputs

- Full model outputs: `outputs/vietnam/macro_2008_2024_vn1y/`
- Full VN30-style benchmark outputs: `outputs/benchmarks/vn30_sp500_2016_2024/`

## Marker Review Route

1. Read `README.md` for the repository structure.
2. Inspect `docs/reproducibility.md` for the notebook run order.
3. Inspect `docs/data_dictionary.md` for expected input schemas.
4. Run `python scripts/verify_private_handover.py` to confirm the private VN1Y files and headline row counts.
5. Run `python scripts/verify_result_summaries.py` to confirm the public aggregate evidence snapshot.
6. Inspect `private_archive_manifest/private_handover_manifest.csv` for file sizes and checksums.

## Public Release Rule

The same folder can be published to GitHub because `.gitignore` excludes `data/` and `outputs/` private contents. Before publishing, run:

```bash
git status --short
```

No raw data file, processed panel, prediction file, decile membership file, or benchmark membership file should appear in Git status.
