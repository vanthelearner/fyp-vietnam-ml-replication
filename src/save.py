from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .io import get_country_output_dir, get_country_processed_dir
from .models.base import ModelRunResult


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write parquet when available and always keep a CSV fallback for portability."""

    if not isinstance(frame, pd.DataFrame):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(path.with_suffix(".parquet"), index=False)
    except Exception:
        pass
    frame.to_csv(path.with_suffix(".csv"), index=False)


def _write_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def save_prepared_country_artifacts(
    prepared,
    splits,
    *,
    country: str,
    base_dir: str | Path,
    run_group: str | None = None,
    variant: str | None = None,
) -> Path:
    out_dir = get_country_processed_dir(country, base_dir, run_group=run_group, variant=variant)
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_frame(prepared.prepared_panel, out_dir / "prepared_panel")
    _write_frame(prepared.coverage, out_dir / "feature_coverage")
    _write_frame(prepared.diagnostics, out_dir / "preparation_diagnostics")
    _write_json(
        {
            "feature_columns": prepared.feature_columns,
            "continuous_features": prepared.continuous_features,
            "sector_columns": prepared.sector_columns,
            "metadata": prepared.metadata,
        },
        out_dir / "feature_metadata.json",
    )
    _write_json([split.summary for split in splits], out_dir / "split_metadata.json")
    return out_dir


def save_model_outputs(
    run: ModelRunResult,
    evaluation: dict[str, pd.DataFrame],
    portfolios: dict[str, pd.DataFrame],
    portfolio_summary: dict[str, pd.DataFrame],
    *,
    country: str,
    base_dir: str | Path,
    run_group: str | None = None,
) -> Path:
    out_dir = get_country_output_dir(country, base_dir, run_group=run_group) / run.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_frame(run.predictions, out_dir / "predictions")
    _write_frame(run.split_diagnostics, out_dir / "split_diagnostics")
    _write_frame(run.fit_summary, out_dir / "fit_summary")
    _write_frame(run.coefficient_summary, out_dir / "coefficient_summary")
    _write_frame(run.feature_importance, out_dir / "feature_importance")

    validation_traces = [
        artifact.validation_trace
        for artifact in run.artifacts
        if isinstance(artifact.validation_trace, pd.DataFrame) and not artifact.validation_trace.empty
    ]
    _write_frame(pd.concat(validation_traces, ignore_index=True) if validation_traces else pd.DataFrame(), out_dir / "validation_trace")

    for name, frame in evaluation.items():
        _write_frame(frame, out_dir / name)
    for name, frame in portfolios.items():
        _write_frame(frame, out_dir / name)
    for name, frame in portfolio_summary.items():
        _write_frame(frame, out_dir / name)

    _write_json(run.config, out_dir / "run_config.json")
    return out_dir


def save_comparison_outputs(
    tables: dict[str, pd.DataFrame],
    *,
    country: str,
    base_dir: str | Path,
    run_group: str | None = None,
) -> Path:
    out_dir = get_country_output_dir(country, base_dir, run_group=run_group) / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        _write_frame(frame, out_dir / name)
    return out_dir
