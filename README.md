# Vietnam Equity Return Prediction: Replication Code

This repository contains the code and aggregate evidence for the dissertation:

**Can machine learning models predict returns in the Vietnam equity market?**

The study estimates monthly stock-level return-prediction models for Vietnam and evaluates out-of-sample predictive and portfolio performance. The main specification uses a Vietnam one-year government bond benchmark as the local risk-free-rate proxy.

## Repository Contents

- `src/`: Python modules for data preparation, model estimation, portfolio construction, evaluation, and statistical comparison.
- `notebooks/`: cleaned execution notebooks for the final empirical pipeline.
- `scripts/`: standalone helper scripts, including the VN30-style benchmark construction script and result-summary verifier.
- `results_summary/`: aggregate model outputs, table inputs, and figure files used as evidence in the dissertation.
- `docs/`: data availability, input schema, reproducibility, code-scope, and result-file notes.

The repository is intended to document and support the empirical workflow reported in the dissertation. It is not a full open-data release.

## Data Availability

The raw and processed stock-level data are not redistributed because they are derived from licensed Bloomberg and S&P Global Capital IQ sources.

To rerun the full pipeline, users need:

- A Bloomberg-derived Vietnam stock-characteristic panel.
- A Vietnam one-year government bond benchmark series from S&P Global Capital IQ, processed as the risk-free-rate input.
- The Vietnam country-level factor file used for the macro specification.

The expected file schemas and locations are documented in `docs/data_availability.md` and `docs/data_dictionary.md`. Researchers who wish to discuss the required data inputs may contact me via GitHub or the contact details listed in the dissertation.

## Quick Start

Create an environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

After placing the required licensed input files in the documented `data/` paths, run the notebooks in this order:

1. `notebooks/00_prepare_country_macro.ipynb`
2. `notebooks/01_linear_models.ipynb`
3. `notebooks/02_tree_models.ipynb`
4. `notebooks/03_nn_models.ipynb`
5. `notebooks/99_master_comparison.ipynb`
6. `notebooks/04_vn30_sp500_benchmarks.ipynb`

For Google Colab, upload this repository folder to Google Drive as:

```text
/content/drive/MyDrive/fyp-vietnam-ml-replication
```

The notebooks also search upward from the current working directory for a folder containing `src/` and `requirements.txt`, so local execution is supported as long as paths are preserved.

## Verify Included Evidence

The public repository includes aggregate evidence files. To check the included evidence snapshot:

```bash
python scripts/verify_result_summaries.py
```

This reports the core row counts and confirms that the aggregate result files are present.

## Citation

Public repository URL: `https://github.com/vanthelearner/fyp-vietnam-ml-replication`
