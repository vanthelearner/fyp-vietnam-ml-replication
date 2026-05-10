from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import CONTINUOUS_FEATURE_SPECS, PrepareConfig, SECTOR_PREFIX


@dataclass(slots=True)
class PreparedPanel:
    raw_panel: pd.DataFrame
    monthly_panel: pd.DataFrame
    prepared_panel: pd.DataFrame
    feature_columns: list[str]
    continuous_features: list[str]
    sector_columns: list[str]
    coverage: pd.DataFrame
    diagnostics: pd.DataFrame
    rf_monthly: pd.DataFrame
    metadata: dict[str, Any]


def month_end(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.to_period("M").dt.to_timestamp("M")


def compound_return(x: pd.Series) -> float:
    clean = pd.Series(x).dropna()
    if clean.empty:
        return np.nan
    return float(np.prod(1.0 + clean.to_numpy(dtype=float)) - 1.0)


def _identity(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _log_positive(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return np.log(numeric.where(numeric > 0))


def _positive_inverse(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    out = 1.0 / numeric.where(numeric > 0)
    return out.replace([np.inf, -np.inf], np.nan)


TRANSFORMS = {
    "identity": _identity,
    "log_positive": _log_positive,
    "positive_inverse": _positive_inverse,
}


def _build_monthly_rf(rf_daily: pd.DataFrame, config: PrepareConfig) -> pd.DataFrame:
    work = rf_daily.copy()
    work = work.rename(columns={config.rf_date_col: "rf_date", config.rf_value_col: "rf_src"})
    work["rf_src"] = pd.to_numeric(work["rf_src"], errors="coerce")
    work = work.dropna(subset=["rf_date", "rf_src"]).sort_values("rf_date").reset_index(drop=True)
    # Treat the risk-free source as an annualised percentage yield, then scale
    # it to a daily simple return before compounding to the month.
    work["rf_daily"] = work["rf_src"] / 100.0 / config.trading_days_per_year
    work["eom"] = month_end(work["rf_date"])
    monthly = work.groupby("eom", as_index=False).agg(rf_1m=("rf_daily", compound_return))
    return monthly.sort_values("eom").reset_index(drop=True)


def _build_engineered_features(frame: pd.DataFrame, candidate_features: list[str]) -> pd.DataFrame:
    engineered = frame.copy()
    for feature_name in candidate_features:
        spec = CONTINUOUS_FEATURE_SPECS[feature_name]
        source = spec["source"]
        transform = TRANSFORMS[spec["transform"]]
        if source in engineered.columns:
            engineered[feature_name] = transform(engineered[source])
        else:
            engineered[feature_name] = np.nan
    return engineered


def _winsorise_by_group(frame: pd.DataFrame, columns: list[str], group_col: str, lower: float, upper: float) -> pd.DataFrame:
    clipped = frame.copy()
    for column in columns:
        low = clipped.groupby(group_col)[column].transform(lambda s: s.quantile(lower))
        high = clipped.groupby(group_col)[column].transform(lambda s: s.quantile(upper))
        clipped[column] = clipped[column].clip(lower=low, upper=high)
    return clipped


def _rank_scale_by_month(frame: pd.DataFrame, columns: list[str], group_col: str) -> pd.DataFrame:
    ranked = frame.copy()
    for column in columns:
        pct_rank = ranked.groupby(group_col)[column].rank(method="average", pct=True)
        ranked[column] = 2.0 * pct_rank - 1.0
    return ranked


def audit_panel(
    frame: pd.DataFrame,
    *,
    config: PrepareConfig | None = None,
) -> dict[str, pd.DataFrame]:
    cfg = config or PrepareConfig()
    audited = frame.copy()
    audited[cfg.date_col] = pd.to_datetime(audited[cfg.date_col], errors="coerce")
    audited["eom"] = month_end(audited[cfg.date_col])
    monthly = (
        audited.sort_values([cfg.id_col, cfg.date_col])
        .drop_duplicates([cfg.id_col, "eom"], keep="last")
        .reset_index(drop=True)
    )

    summary = pd.DataFrame(
        [
            {"metric": "rows", "value": len(audited)},
            {"metric": "unique_assets", "value": audited[cfg.id_col].nunique(dropna=True)},
            {"metric": "unique_months_after_dedup", "value": monthly["eom"].nunique(dropna=True)},
            {"metric": "duplicate_id_month_rows", "value": int(audited.duplicated([cfg.id_col, "eom"]).sum())},
            {
                "metric": "negative_age_rows",
                "value": int((pd.to_numeric(audited.get("age"), errors="coerce") < 0).fillna(False).sum()),
            },
            {"metric": "min_date", "value": monthly[cfg.date_col].min()},
            {"metric": "max_date", "value": monthly[cfg.date_col].max()},
        ]
    )

    engineered = _build_engineered_features(monthly, list(cfg.candidate_features))
    coverage_rows = []
    for feature_name in cfg.candidate_features:
        series = engineered[feature_name]
        coverage_rows.append(
            {
                "feature": feature_name,
                "source": CONTINUOUS_FEATURE_SPECS[feature_name]["source"],
                "transform": CONTINUOUS_FEATURE_SPECS[feature_name]["transform"],
                "non_missing_share": float(series.notna().mean()),
                "non_missing_rows": int(series.notna().sum()),
            }
        )
    coverage = pd.DataFrame(coverage_rows).sort_values("feature").reset_index(drop=True)
    sectors = pd.DataFrame({"sector_column": sorted(col for col in monthly.columns if col.startswith(SECTOR_PREFIX))})
    return {"summary": summary, "feature_coverage": coverage, "sector_columns": sectors}


def prepare_panel(
    frame: pd.DataFrame,
    rf_daily: pd.DataFrame,
    *,
    config: PrepareConfig | None = None,
) -> PreparedPanel:
    cfg = config or PrepareConfig()
    diagnostics: list[dict[str, Any]] = []

    raw_panel = frame.copy()
    raw_panel[cfg.date_col] = pd.to_datetime(raw_panel[cfg.date_col], errors="coerce")
    raw_panel = raw_panel.sort_values([cfg.id_col, cfg.date_col]).reset_index(drop=True)
    raw_panel["eom"] = month_end(raw_panel[cfg.date_col])
    diagnostics.append({"step": "raw_input", "rows": len(raw_panel), "details": "Original repaired dissertation panel."})

    monthly = raw_panel.drop_duplicates([cfg.id_col, "eom"], keep="last").copy()
    monthly = monthly.sort_values([cfg.id_col, "eom"]).reset_index(drop=True)
    diagnostics.append(
        {
            "step": "deduplicate_id_month",
            "rows": len(monthly),
            "details": "Keep the last observed row inside each ticker-month before any modelling transforms.",
        }
    )

    rf_monthly = _build_monthly_rf(rf_daily, cfg)
    monthly = monthly.merge(rf_monthly, on="eom", how="left")
    monthly[cfg.ret_col] = pd.to_numeric(monthly[cfg.ret_col], errors="coerce")
    monthly["ret_exc"] = monthly[cfg.ret_col] - monthly[cfg.rf_month_col]
    monthly["ret_lead1m_raw"] = monthly.groupby(cfg.id_col, sort=False)[cfg.ret_col].shift(-1)
    monthly["ret_exc_lead1m_raw"] = monthly.groupby(cfg.id_col, sort=False)["ret_exc"].shift(-1)
    monthly["target_month"] = monthly["eom"] + pd.offsets.MonthEnd(1)

    # Keep a diagnostic against the repaired CSV target, but do not trust it for modelling.
    provided_target = pd.to_numeric(monthly.get(cfg.raw_target_col), errors="coerce")
    alignment = np.isclose(provided_target, monthly["ret_lead1m_raw"], atol=1e-10, equal_nan=True)
    diagnostics.append(
        {
            "step": "rebuild_targets",
            "rows": int(monthly["ret_exc_lead1m_raw"].notna().sum()),
            "details": f"Rebuilt lead returns directly from next-month observed ret; {int((~alignment).sum())} CSV target rows differed.",
        }
    )

    monthly = _build_engineered_features(monthly, list(cfg.candidate_features))
    monthly.replace([np.inf, -np.inf], np.nan, inplace=True)
    monthly["portfolio_weight"] = pd.to_numeric(monthly.get(cfg.weight_col), errors="coerce")
    monthly["portfolio_weight"] = monthly["portfolio_weight"].where(monthly["portfolio_weight"] > 0)

    model_base = monthly.loc[monthly["ret_exc_lead1m_raw"].notna()].copy()
    diagnostics.append(
        {
            "step": "drop_missing_target",
            "rows": len(model_base),
            "details": "Keep rows with observed next-month excess return targets.",
        }
    )

    coverage_rows: list[dict[str, Any]] = []
    selected_continuous: list[str] = []
    for feature_name in cfg.candidate_features:
        share = float(model_base[feature_name].notna().mean())
        selected = share >= cfg.min_feature_coverage
        coverage_rows.append(
            {
                "feature": feature_name,
                "source": CONTINUOUS_FEATURE_SPECS[feature_name]["source"],
                "transform": CONTINUOUS_FEATURE_SPECS[feature_name]["transform"],
                "non_missing_share": share,
                "non_missing_rows": int(model_base[feature_name].notna().sum()),
                "selected": selected,
            }
        )
        if selected:
            selected_continuous.append(feature_name)
    coverage = pd.DataFrame(coverage_rows).sort_values("feature").reset_index(drop=True)
    if not selected_continuous:
        raise ValueError("No continuous features satisfied the minimum coverage threshold.")
    diagnostics.append(
        {
            "step": "feature_screen",
            "rows": len(model_base),
            "details": f"Selected {len(selected_continuous)} continuous features with coverage >= {cfg.min_feature_coverage:.0%}.",
        }
    )

    sector_columns = sorted(col for col in model_base.columns if col.startswith(SECTOR_PREFIX)) if cfg.include_sector_dummies else []
    if cfg.drop_reference_sector and sector_columns:
        dropped_sector = sector_columns[0]
        kept_sector_columns = sector_columns[1:]
    else:
        dropped_sector = None
        kept_sector_columns = sector_columns

    imputed = model_base.copy()
    for column in selected_continuous:
        month_median = imputed.groupby("eom")[column].transform("median")
        imputed[column] = imputed[column].fillna(month_median)
    diagnostics.append(
        {
            "step": "monthly_median_imputation",
            "rows": len(imputed),
            "details": "Applied one monthly cross-sectional median fill pass to the selected continuous features.",
        }
    )

    required_columns = selected_continuous + kept_sector_columns + ["ret_exc_lead1m_raw", "ret_lead1m_raw"]
    prepared = imputed.dropna(subset=required_columns).copy()
    diagnostics.append(
        {
            "step": "drop_residual_missing",
            "rows": len(prepared),
            "details": "Dropped rows still missing required predictors or realised next-month returns after imputation.",
        }
    )

    lower, upper = cfg.winsor_limits
    prepared = _winsorise_by_group(prepared, selected_continuous + ["ret_exc_lead1m_raw"], "eom", lower, upper)
    prepared[cfg.target_col] = prepared["ret_exc_lead1m_raw"]
    prepared = _rank_scale_by_month(prepared, selected_continuous, "eom")
    diagnostics.append(
        {
            "step": "winsorise_and_rank_scale",
            "rows": len(prepared),
            "details": "Winsorised selected continuous predictors and the excess target, then rank-scaled predictors to [-1, 1].",
        }
    )

    prepared["id"] = prepared[cfg.id_col]
    prepared["actual_raw"] = prepared["ret_lead1m_raw"]
    prepared["actual_excess_raw"] = prepared["ret_exc_lead1m_raw"]
    prepared["benchmark_prediction"] = 0.0
    prepared = prepared.sort_values(["eom", "id"]).reset_index(drop=True)

    feature_columns = selected_continuous + kept_sector_columns
    metadata = {
        "dropped_reference_sector": dropped_sector,
        "selected_continuous_features": selected_continuous,
        "selected_sector_features": kept_sector_columns,
        "coverage_threshold": cfg.min_feature_coverage,
        "winsor_limits": cfg.winsor_limits,
    }
    diagnostics_frame = pd.DataFrame(diagnostics)

    return PreparedPanel(
        raw_panel=raw_panel,
        monthly_panel=monthly,
        prepared_panel=prepared,
        feature_columns=feature_columns,
        continuous_features=selected_continuous,
        sector_columns=kept_sector_columns,
        coverage=coverage,
        diagnostics=diagnostics_frame,
        rf_monthly=rf_monthly,
        metadata=metadata,
    )
