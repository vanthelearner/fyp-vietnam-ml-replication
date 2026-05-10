from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import RAW_PANEL_SUFFIX
from .prepare import PreparedPanel


def get_bundle_root(base_dir: Optional[str | Path] = None) -> Path:
    """Resolve the root of the uploaded Colab bundle."""

    if base_dir is not None:
        return Path(base_dir).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def get_raw_ml_ready_dir(base_dir: Optional[str | Path] = None) -> Path:
    return get_bundle_root(base_dir) / "data" / "raw" / "ml_ready"


def get_reference_data_dir(base_dir: Optional[str | Path] = None) -> Path:
    return get_bundle_root(base_dir) / "data" / "reference"


def get_processed_root(base_dir: Optional[str | Path] = None) -> Path:
    return get_bundle_root(base_dir) / "data" / "processed"


def get_output_root(base_dir: Optional[str | Path] = None) -> Path:
    return get_bundle_root(base_dir) / "outputs"


def country_to_slug(country: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(country).strip()).strip("_").lower()
    if not cleaned:
        raise ValueError("Country name cannot be empty.")
    return cleaned


def _canonicalise_country_name(country: str) -> str:
    return country_to_slug(country)


def list_available_countries(base_dir: Optional[str | Path] = None) -> list[str]:
    raw_dir = get_raw_ml_ready_dir(base_dir)
    files = sorted(raw_dir.glob(f"*{RAW_PANEL_SUFFIX}"))
    return [path.stem[: -len("_ML_Master")] for path in files]


def resolve_country_panel_path(country: str, base_dir: Optional[str | Path] = None) -> Path:
    raw_dir = get_raw_ml_ready_dir(base_dir)
    wanted = _canonicalise_country_name(country)
    candidates = {
        _canonicalise_country_name(path.stem[: -len("_ML_Master")]): path
        for path in raw_dir.glob(f"*{RAW_PANEL_SUFFIX}")
    }
    if wanted not in candidates:
        available = ", ".join(sorted(path.stem[: -len("_ML_Master")] for path in raw_dir.glob(f"*{RAW_PANEL_SUFFIX}")))
        raise FileNotFoundError(f"Unknown country '{country}'. Available countries: {available}")
    return candidates[wanted]


def load_country_panel(country: str, base_dir: Optional[str | Path] = None) -> pd.DataFrame:
    path = resolve_country_panel_path(country, base_dir)
    return pd.read_csv(path, parse_dates=["date"])


def load_risk_free(base_dir: Optional[str | Path] = None) -> pd.DataFrame:
    path = get_reference_data_dir(base_dir) / "risk_free.csv"
    if not path.exists():
        raise FileNotFoundError(f"Risk-free file not found: {path}")
    return pd.read_csv(path, parse_dates=["observation_date"])


def _append_optional_path_parts(base: Path, *parts: Optional[str | Path]) -> Path:
    out = base
    for part in parts:
        if part is None:
            continue
        out = out / str(part)
    return out


def get_country_processed_dir(
    country: str,
    base_dir: Optional[str | Path] = None,
    *,
    run_group: Optional[str] = None,
    variant: Optional[str] = None,
) -> Path:
    base = get_processed_root(base_dir) / country_to_slug(country)
    return _append_optional_path_parts(base, run_group, variant)


def get_country_output_dir(
    country: str,
    base_dir: Optional[str | Path] = None,
    *,
    run_group: Optional[str] = None,
) -> Path:
    base = get_output_root(base_dir) / country_to_slug(country)
    return _append_optional_path_parts(base, run_group)


def get_model_output_dir(
    country: str,
    model_name: str,
    base_dir: Optional[str | Path] = None,
    *,
    run_group: Optional[str] = None,
) -> Path:
    return get_country_output_dir(country, base_dir, run_group=run_group) / model_name


def _read_json(path: Path) -> object:
    return json.loads(path.read_text())


def _read_table(base_path: Path, stem: str) -> pd.DataFrame:
    parquet_path = base_path / f"{stem}.parquet"
    csv_path = base_path / f"{stem}.csv"
    csv_gz_path = base_path / f"{stem}.csv.gz"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_gz_path.exists():
        return pd.read_csv(csv_gz_path, parse_dates=True)
    if csv_path.exists():
        return pd.read_csv(csv_path, parse_dates=True)
    raise FileNotFoundError(f"Could not find '{stem}' under {base_path}")


def load_prepared_country_artifacts(
    country: str,
    base_dir: Optional[str | Path] = None,
    *,
    run_group: Optional[str] = None,
    variant: Optional[str] = None,
) -> tuple[PreparedPanel, list[dict[str, object]]]:
    """Reload the saved prepared panel so model notebooks do not need the raw data step."""

    processed_dir = get_country_processed_dir(country, base_dir, run_group=run_group, variant=variant)
    prepared_panel = _read_table(processed_dir, "prepared_panel")
    coverage = _read_table(processed_dir, "feature_coverage")
    diagnostics = _read_table(processed_dir, "preparation_diagnostics")
    metadata = _read_json(processed_dir / "feature_metadata.json")
    split_metadata = _read_json(processed_dir / "split_metadata.json")

    for date_col in ["date", "eom", "target_month"]:
        if date_col in prepared_panel.columns:
            prepared_panel[date_col] = pd.to_datetime(prepared_panel[date_col], errors="coerce")

    prepared = PreparedPanel(
        raw_panel=pd.DataFrame(),
        monthly_panel=pd.DataFrame(),
        prepared_panel=prepared_panel,
        feature_columns=list(metadata["feature_columns"]),
        continuous_features=list(metadata["continuous_features"]),
        sector_columns=list(metadata["sector_columns"]),
        coverage=coverage,
        diagnostics=diagnostics,
        rf_monthly=pd.DataFrame(),
        metadata=dict(metadata.get("metadata", {})),
    )
    return prepared, list(split_metadata)


def load_model_predictions(
    country: str,
    model_name: str,
    base_dir: Optional[str | Path] = None,
    *,
    run_group: Optional[str] = None,
) -> pd.DataFrame:
    return _read_table(get_model_output_dir(country, model_name, base_dir, run_group=run_group), "predictions")


def list_completed_models(
    country: str,
    base_dir: Optional[str | Path] = None,
    *,
    run_group: Optional[str] = None,
) -> list[str]:
    out_dir = get_country_output_dir(country, base_dir, run_group=run_group)
    if not out_dir.exists():
        return []
    completed = []
    for child in sorted(out_dir.iterdir()):
        if child.is_dir() and any((child / name).exists() for name in ("predictions.parquet", "predictions.csv", "predictions.csv.gz")):
            completed.append(child.name)
    return completed
