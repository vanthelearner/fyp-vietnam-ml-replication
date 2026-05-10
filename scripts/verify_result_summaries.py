from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_summary"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path.relative_to(ROOT))
    return path


def main() -> None:
    metrics_path = require(RESULTS / "model_outputs/comparisons/metrics_comparison.csv")
    long_short_path = require(RESULTS / "model_outputs/comparisons/long_short_comparison.csv")
    common_rows_path = require(RESULTS / "model_outputs/comparisons/common_rows.csv")
    benchmark_path = require(RESULTS / "benchmark/benchmark_summary.csv")
    table_path = require(RESULTS / "paper_tables/table_metrics_full.csv")

    metrics = read_rows(metrics_path)
    long_short = read_rows(long_short_path)
    common_rows = read_rows(common_rows_path)
    benchmark = read_rows(benchmark_path)
    table_metrics = read_rows(table_path)

    print("Evidence snapshot verification")
    print(f"metrics_comparison rows: {len(metrics)}")
    print(f"long_short_comparison rows: {len(long_short)}")
    print(f"common_rows rows: {len(common_rows)}")
    print(f"benchmark_summary rows: {len(benchmark)}")
    print(f"table_metrics_full rows: {len(table_metrics)}")

    if len(metrics) != 24:
        raise SystemExit("Expected 24 model variants in metrics_comparison.csv")
    if len(long_short) != 24:
        raise SystemExit("Expected 24 model variants in long_short_comparison.csv")
    if not common_rows:
        raise SystemExit("common_rows.csv is empty")
    if len(benchmark) != 2:
        raise SystemExit("Expected 2 VN30-style benchmark rows in benchmark_summary.csv")

    first_metric = metrics[0]
    common_sample = next(
        (value for key, value in common_rows[0].items() if key != "row_model"),
        "",
    )
    print(
        "First metric row: "
        f"{first_metric.get('model')} | predictions={first_metric.get('predictions')} | "
        f"months={first_metric.get('months_scored')} | "
        f"r2oos={first_metric.get('r2oos_zero_benchmark')}"
    )
    print(f"Common out-of-sample overlap value: {common_sample}")
    print("Verification passed.")


if __name__ == "__main__":
    main()
