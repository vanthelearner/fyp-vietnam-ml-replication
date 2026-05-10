# Vietnam Equity Return Prediction: Replication Code

This repository contains the code and aggregate evidence used for the dissertation:

**Can machine learning models predict returns in the Vietnam equity market?**

The study estimates monthly stock-level return-prediction models for Vietnam and evaluates out-of-sample predictive and portfolio performance. The final specification uses a Vietnam one-year government bond benchmark as the local risk-free-rate proxy.

## Status

This is a cleaned replication package prepared on 2026-05-10. It supports two uses:

- Private marker handover: the local folder can contain the licensed raw data, processed panel, and full VN1Y outputs.
- Public GitHub release: `.gitignore` excludes private data and full outputs, so only code, documentation, cleaned notebooks, and aggregate evidence are published.

## Repository Contents

- `src/`: reusable Python modules for preparation, model estimation, evaluation, comparison tables, portfolios, and statistical tests.
- `notebooks/`: cleaned Google Colab notebooks, with outputs removed and personal paths replaced by a generic repository path.
- `scripts/`: standalone helper scripts, including the VN30-style benchmark construction script.
- `results_summary/`: aggregate CSV/PDF evidence copied from the final VN1Y rerun and dissertation evidence folder.
- `docs/`: reproducibility, data availability, input-schema, and result-file documentation.
- `private_archive_manifest/`: manifest of excluded private data and full output locations, including file sizes and hashes for key restricted files.
- `data/` and `outputs/`: ignored private handover locations for licensed inputs, processed VN1Y data, and full model outputs.

For the exact boundary between final-paper code and excluded exploratory code, see `docs/code_scope.md`.

## Data Policy

The raw and processed data are not redistributed publicly because they are derived from licensed sources. For private assessment, those files may be present locally in `data/` and `outputs/`.

The public `results_summary/` folder contains aggregate summaries and paper evidence only. It intentionally excludes stock-level predictions, decile membership files, raw Bloomberg exports, Capital IQ workbooks, and the full prepared panel.

For the complete private handover route, see `docs/private_handover_checklist.md`.

## Quick Start

Create an environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place licensed input files in the documented `data/` locations, then run notebooks in this order:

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

Run:

```bash
python scripts/verify_result_summaries.py
```

This checks that the aggregate evidence snapshot has the expected core files and reports key row counts.

For the local private handover folder, also run:

```bash
python scripts/verify_private_handover.py
```

To rebuild checksums for ignored private files, run:

```bash
python scripts/build_private_handover_manifest.py
```

## Citation

Public repository URL: `https://github.com/vanthelearner/fyp-vietnam-ml-replication`
