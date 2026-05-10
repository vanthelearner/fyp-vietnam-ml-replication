from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import get_country_output_dir, get_country_processed_dir, list_completed_models
from .stat_tests import run_pairwise_dm_tests


def _read_output_table(model_dir: Path, stem: str) -> pd.DataFrame:
    for suffix, reader in (
        (".parquet", pd.read_parquet),
        (".csv", pd.read_csv),
        (".csv.gz", pd.read_csv),
    ):
        path = model_dir / f"{stem}{suffix}"
        if path.exists():
            return reader(path)
    return pd.DataFrame()


def _split_variant_name(model_name: str) -> tuple[str, str]:
    if model_name.endswith("_baseline"):
        return model_name[: -len("_baseline")], "baseline"
    if model_name.endswith("_macro"):
        return model_name[: -len("_macro")], "macro"
    return model_name, "single"


def load_completed_model_tables(
    country: str,
    base_dir: str | Path,
    *,
    run_group: str | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    country_dir = get_country_output_dir(country, base_dir, run_group=run_group)
    completed = {}
    for model_name in list_completed_models(country, base_dir, run_group=run_group):
        model_dir = country_dir / model_name
        completed[model_name] = {
            "predictions": _read_output_table(model_dir, "predictions"),
            "metrics": _read_output_table(model_dir, "metrics"),
            "strategy_summary": _read_output_table(model_dir, "strategy_summary"),
            "strategy_monthly": _read_output_table(model_dir, "strategy_monthly"),
        }
    return completed


def build_comparison_tables(
    country: str,
    base_dir: str | Path,
    *,
    run_group: str | None = None,
) -> dict[str, pd.DataFrame]:
    completed = load_completed_model_tables(country, base_dir, run_group=run_group)
    metrics_frames = []
    long_only_rows = []
    long_short_rows = []
    predictions_for_dm: dict[str, pd.DataFrame] = {}
    strategy_monthly_frames = []

    for model_name, tables in completed.items():
        metrics = tables["metrics"].copy()
        if not metrics.empty:
            metrics_frames.append(metrics)
        strategy_summary = tables["strategy_summary"].copy()
        if not strategy_summary.empty:
            long_only = strategy_summary.loc[strategy_summary["strategy"] == "long_only_top"].copy()
            if not long_only.empty:
                long_only.insert(0, "model", model_name)
                long_only_rows.append(long_only)
            long_short = strategy_summary.loc[strategy_summary["strategy"] == "long_short_top_minus_bottom"].copy()
            if not long_short.empty:
                long_short.insert(0, "model", model_name)
                long_short_rows.append(long_short)
        strategy_monthly = tables["strategy_monthly"].copy()
        if not strategy_monthly.empty:
            strategy_monthly["portfolio_month"] = pd.to_datetime(strategy_monthly["portfolio_month"], errors="coerce")
            strategy_monthly.insert(0, "model", model_name)
            strategy_monthly_frames.append(strategy_monthly)
        predictions = tables["predictions"].copy()
        if not predictions.empty:
            for date_col in ["date", "eom", "target_month"]:
                if date_col in predictions.columns:
                    predictions[date_col] = pd.to_datetime(predictions[date_col], errors="coerce")
            predictions_for_dm[model_name] = predictions

    tables: dict[str, pd.DataFrame] = {
        "metrics_comparison": pd.concat(metrics_frames, ignore_index=True).sort_values("model").reset_index(drop=True)
        if metrics_frames
        else pd.DataFrame(),
        "long_only_comparison": pd.concat(long_only_rows, ignore_index=True).sort_values("model").reset_index(drop=True)
        if long_only_rows
        else pd.DataFrame(),
        "long_short_comparison": pd.concat(long_short_rows, ignore_index=True).sort_values("model").reset_index(drop=True)
        if long_short_rows
        else pd.DataFrame(),
    }

    if len(predictions_for_dm) >= 2:
        tables.update(run_pairwise_dm_tests(predictions_for_dm))
    else:
        for name in ("dm_statistic", "dm_pvalue", "dm_display", "common_rows"):
            tables[name] = pd.DataFrame()

    metrics_comparison = tables["metrics_comparison"]
    if not metrics_comparison.empty:
        variant_rows = []
        for _, row in metrics_comparison.iterrows():
            base_model, variant = _split_variant_name(str(row["model"]))
            variant_rows.append(
                {
                    "base_model": base_model,
                    "variant": variant,
                    "rmse": row.get("rmse"),
                    "mae": row.get("mae"),
                    "hit_rate": row.get("hit_rate"),
                    "r2oos_zero_benchmark": row.get("r2oos_zero_benchmark"),
                    "mean_ic": row.get("mean_ic"),
                }
            )
        variant_frame = pd.DataFrame(variant_rows)
        if not variant_frame.empty and variant_frame["variant"].isin(["baseline", "macro"]).any():
            baseline_macro = variant_frame.loc[variant_frame["variant"].isin(["baseline", "macro"])].copy()
            pivoted = baseline_macro.pivot(index="base_model", columns="variant")
            pivoted.columns = [f"{metric}_{variant}" for metric, variant in pivoted.columns]
            pivoted = pivoted.reset_index()
            for metric in ("rmse", "mae", "hit_rate", "r2oos_zero_benchmark", "mean_ic"):
                baseline_col = f"{metric}_baseline"
                macro_col = f"{metric}_macro"
                if baseline_col in pivoted.columns and macro_col in pivoted.columns:
                    pivoted[f"{metric}_macro_minus_baseline"] = pivoted[macro_col] - pivoted[baseline_col]
            tables["baseline_macro_comparison"] = pivoted.sort_values("base_model").reset_index(drop=True)
        else:
            tables["baseline_macro_comparison"] = pd.DataFrame()
    else:
        tables["baseline_macro_comparison"] = pd.DataFrame()

    processed_dir = get_country_processed_dir(country, base_dir, run_group=run_group)
    coverage_path = processed_dir / "feature_coverage.csv"
    tables["feature_coverage"] = pd.read_csv(coverage_path) if coverage_path.exists() else pd.DataFrame()
    prep_diag_path = processed_dir / "preparation_diagnostics.csv"
    tables["preparation_diagnostics"] = pd.read_csv(prep_diag_path) if prep_diag_path.exists() else pd.DataFrame()
    split_path = processed_dir / "split_metadata.json"
    tables["split_summary"] = pd.DataFrame(json.loads(split_path.read_text())) if split_path.exists() else pd.DataFrame()
    try:
        tables["prepared_panel_snapshot"] = _read_output_table(processed_dir, "prepared_panel").head(1000)
    except FileNotFoundError:
        tables["prepared_panel_snapshot"] = pd.DataFrame()
    if strategy_monthly_frames:
        curves = pd.concat(strategy_monthly_frames, ignore_index=True).sort_values(["model", "strategy", "portfolio_month"])
        curves["cum_log_return_ew"] = curves.groupby(["model", "strategy"])["return_ew"].transform(lambda s: pd.Series(s).fillna(0.0).pipe(np.log1p).cumsum())
        curves["cum_log_return_vw"] = curves.groupby(["model", "strategy"])["return_vw"].transform(lambda s: pd.Series(s).fillna(0.0).pipe(np.log1p).cumsum())
        tables["portfolio_curve_data"] = curves.reset_index(drop=True)
    else:
        tables["portfolio_curve_data"] = pd.DataFrame()
    return tables
