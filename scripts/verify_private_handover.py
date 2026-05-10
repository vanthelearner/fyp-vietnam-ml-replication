from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path.relative_to(ROOT))
    return path


def csv_row_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def check_rows(path: Path, expected: int) -> None:
    rows = csv_row_count(path)
    print(f"{path.relative_to(ROOT)} rows: {rows}")
    if rows != expected:
        raise SystemExit(f"Expected {expected} rows in {path.relative_to(ROOT)}")


def main() -> None:
    raw_panel = require(ROOT / "data/raw/ml_ready/Vietnam_ML_Master.csv")
    risk_free = require(ROOT / "data/reference/risk_free.csv")
    capiq_workbook = require(ROOT / "data/reference/SPGlobal_MarketCharts_02-May-2026.xlsx")
    macro_factors = require(ROOT / "data/reference/vnm_all_factors_monthly_vw_cap.csv")
    prepared_panel = require(ROOT / "data/processed/vietnam/macro_2008_2024_vn1y/prepared_panel.csv")
    metrics = require(ROOT / "outputs/vietnam/macro_2008_2024_vn1y/comparisons/metrics_comparison.csv")
    first_predictions = require(ROOT / "outputs/vietnam/macro_2008_2024_vn1y/elastic_net_baseline/predictions.csv")
    benchmark_summary = require(ROOT / "outputs/benchmarks/vn30_sp500_2016_2024/benchmark_summary.csv")

    print("Private VN1Y handover verification")
    print(f"Capital IQ workbook bytes: {capiq_workbook.stat().st_size}")
    check_rows(raw_panel, 116600)
    check_rows(risk_free, 4996)
    check_rows(macro_factors, 21267)
    check_rows(prepared_panel, 99585)
    check_rows(metrics, 24)
    check_rows(first_predictions, 61575)
    check_rows(benchmark_summary, 3)
    print("Private handover verification passed.")


if __name__ == "__main__":
    main()
