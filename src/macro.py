from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .config import MacroConfig
from .io import get_reference_data_dir
from .prepare import PreparedPanel, month_end


@dataclass(slots=True)
class MacroFactorBuildResult:
    factor_matrix: pd.DataFrame
    factor_metadata: pd.DataFrame
    diagnostics: pd.DataFrame
    selected_macro_features: list[str]
    resolved_sample_start: pd.Timestamp
    resolved_sample_end: pd.Timestamp
    metadata: dict[str, Any]


@dataclass(slots=True)
class MacroPreparedVariants:
    baseline: PreparedPanel
    macro: PreparedPanel
    common_summary: pd.DataFrame
    factor_metadata: pd.DataFrame
    diagnostics: pd.DataFrame
    selected_macro_features: list[str]


def load_macro_factor_panel(
    base_dir: str | None = None,
    factor_filename: str = "vnm_all_factors_monthly_vw_cap.csv",
) -> pd.DataFrame:
    """Load the long monthly factor-return file stored inside the bundle."""

    path = get_reference_data_dir(base_dir) / factor_filename
    if not path.exists():
        raise FileNotFoundError(f"Macro factor file not found: {path}")
    factor_panel = pd.read_csv(path, parse_dates=["date"])
    factor_panel["eom"] = month_end(factor_panel["date"])
    return factor_panel


def build_macro_factor_matrix(
    factor_panel: pd.DataFrame,
    selected_factors: list[str] | tuple[str, ...],
    sample_start: str | pd.Timestamp,
    sample_end: str | pd.Timestamp,
    *,
    factor_prefix: str = "macro_",
    require_complete_macro_rows: bool = True,
) -> MacroFactorBuildResult:
    """Pivot the long factor file wide and resolve the common usable macro sample."""

    wanted = list(selected_factors)
    sample_start_ts = pd.Timestamp(sample_start)
    sample_end_ts = pd.Timestamp(sample_end)

    work = factor_panel.copy()
    work["eom"] = month_end(work["eom"] if "eom" in work.columns else work["date"])
    work = work.loc[work["name"].isin(wanted)].copy()
    if work.empty:
        raise ValueError("None of the selected macro factors were found in the factor file.")

    factor_metadata = (
        work.groupby("name", as_index=False)
        .agg(
            start=("eom", "min"),
            end=("eom", "max"),
            months=("eom", "nunique"),
            mean_n_stocks=("n_stocks", "mean"),
            min_n_stocks=("n_stocks_min", "min"),
            mean_factor_return=("ret", "mean"),
            std_factor_return=("ret", "std"),
        )
        .sort_values("name")
        .reset_index(drop=True)
    )

    factor_matrix = (
        work.loc[:, ["eom", "name", "ret"]]
        .pivot_table(index="eom", columns="name", values="ret", aggfunc="first")
        .reset_index()
        .sort_values("eom")
        .reset_index(drop=True)
    )
    rename_map = {name: f"{factor_prefix}{name}" for name in wanted if name in factor_matrix.columns}
    factor_matrix = factor_matrix.rename(columns=rename_map)
    selected_macro_features = [rename_map[name] for name in wanted if name in rename_map]
    if not selected_macro_features:
        raise ValueError("The selected macro factor matrix is empty after pivoting.")

    factor_matrix = factor_matrix.loc[
        factor_matrix["eom"].between(sample_start_ts, sample_end_ts, inclusive="both")
    ].copy()
    if factor_matrix.empty:
        raise ValueError("No macro rows remain inside the requested sample window.")

    if require_complete_macro_rows:
        complete_mask = factor_matrix[selected_macro_features].notna().all(axis=1)
        complete_rows = factor_matrix.loc[complete_mask].copy()
        if complete_rows.empty:
            raise ValueError("No complete macro months remain after applying the selected factor coverage rule.")
        resolved_start = complete_rows["eom"].min()
        factor_matrix = complete_rows.reset_index(drop=True)
    else:
        resolved_start = factor_matrix["eom"].min()

    resolved_end = factor_matrix["eom"].max()
    diagnostics = pd.DataFrame(
        [
            {
                "metric": "requested_sample_start",
                "value": sample_start_ts,
            },
            {
                "metric": "requested_sample_end",
                "value": sample_end_ts,
            },
            {
                "metric": "resolved_sample_start",
                "value": resolved_start,
            },
            {
                "metric": "resolved_sample_end",
                "value": resolved_end,
            },
            {
                "metric": "macro_months",
                "value": int(factor_matrix["eom"].nunique()),
            },
            {
                "metric": "macro_feature_count",
                "value": len(selected_macro_features),
            },
        ]
    )

    return MacroFactorBuildResult(
        factor_matrix=factor_matrix,
        factor_metadata=factor_metadata,
        diagnostics=diagnostics,
        selected_macro_features=selected_macro_features,
        resolved_sample_start=resolved_start,
        resolved_sample_end=resolved_end,
        metadata={
            "selected_factors": wanted,
            "selected_macro_features": selected_macro_features,
            "factor_prefix": factor_prefix,
            "require_complete_macro_rows": require_complete_macro_rows,
        },
    )


def _clone_prepared_panel(
    prepared: PreparedPanel,
    panel: pd.DataFrame,
    *,
    feature_columns: list[str],
    continuous_features: list[str],
    coverage: pd.DataFrame,
    diagnostics: pd.DataFrame,
    metadata_updates: dict[str, Any],
) -> PreparedPanel:
    metadata = dict(prepared.metadata)
    metadata.update(metadata_updates)
    return PreparedPanel(
        raw_panel=prepared.raw_panel.copy(),
        monthly_panel=prepared.monthly_panel.copy(),
        prepared_panel=panel.reset_index(drop=True),
        feature_columns=feature_columns,
        continuous_features=continuous_features,
        sector_columns=list(prepared.sector_columns),
        coverage=coverage.reset_index(drop=True),
        diagnostics=diagnostics.reset_index(drop=True),
        rf_monthly=prepared.rf_monthly.copy(),
        metadata=metadata,
    )


def augment_prepared_panel_with_macro(
    prepared: PreparedPanel,
    macro_build: MacroFactorBuildResult,
    *,
    config: MacroConfig | None = None,
) -> MacroPreparedVariants:
    """Restrict the stock panel to the macro overlap and create baseline/macro variants."""

    cfg = config or MacroConfig()
    macro_cols = list(macro_build.selected_macro_features)
    common_months = set(pd.to_datetime(macro_build.factor_matrix["eom"], errors="coerce"))

    baseline_panel = prepared.prepared_panel.copy()
    baseline_panel = baseline_panel.loc[
        baseline_panel["eom"].isin(common_months)
        & baseline_panel["eom"].between(macro_build.resolved_sample_start, macro_build.resolved_sample_end, inclusive="both")
    ].copy()
    baseline_panel = baseline_panel.sort_values(["eom", "id"]).reset_index(drop=True)

    macro_panel = baseline_panel.merge(macro_build.factor_matrix, on="eom", how="inner")
    if cfg.require_complete_macro_rows:
        macro_panel = macro_panel.dropna(subset=macro_cols).copy()

    # Keep the baseline sample strictly identical to the macro-augmented sample.
    baseline_panel = baseline_panel.loc[baseline_panel["eom"].isin(macro_panel["eom"].unique())].copy()
    baseline_panel = baseline_panel.reset_index(drop=True)
    macro_panel = macro_panel.reset_index(drop=True)

    macro_coverage_rows = [
        {
            "feature": feature,
            "source": feature.removeprefix(cfg.factor_prefix),
            "transform": "identity",
            "non_missing_share": float(macro_panel[feature].notna().mean()),
            "non_missing_rows": int(macro_panel[feature].notna().sum()),
            "selected": True,
        }
        for feature in macro_cols
    ]
    baseline_coverage = prepared.coverage.copy()
    macro_coverage = pd.concat([prepared.coverage.copy(), pd.DataFrame(macro_coverage_rows)], ignore_index=True)

    baseline_diagnostics = pd.concat(
        [
            prepared.diagnostics.copy(),
            pd.DataFrame(
                [
                    {
                        "step": "macro_overlap_filter",
                        "rows": len(baseline_panel),
                        "details": (
                            f"Restricted the prepared panel to the common {cfg.run_group} sample "
                            f"from {macro_build.resolved_sample_start.date()} to {macro_build.resolved_sample_end.date()}."
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    macro_diagnostics = pd.concat(
        [
            baseline_diagnostics,
            pd.DataFrame(
                [
                    {
                        "step": "macro_merge",
                        "rows": len(macro_panel),
                        "details": f"Merged {len(macro_cols)} month-level macro factors onto each stock-month row.",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    common_summary = pd.DataFrame(
        [
            {"metric": "analysis_start", "value": macro_build.resolved_sample_start},
            {"metric": "analysis_end", "value": macro_build.resolved_sample_end},
            {"metric": "analysis_months", "value": int(macro_panel["eom"].nunique())},
            {"metric": "analysis_rows", "value": int(len(macro_panel))},
            {"metric": "analysis_stocks", "value": int(macro_panel["id"].nunique())},
            {"metric": "macro_factor_count", "value": len(macro_cols)},
        ]
    )

    baseline_prepared = _clone_prepared_panel(
        prepared,
        baseline_panel,
        feature_columns=list(prepared.feature_columns),
        continuous_features=list(prepared.continuous_features),
        coverage=baseline_coverage,
        diagnostics=baseline_diagnostics,
        metadata_updates={
            "run_group": cfg.run_group,
            "variant": "baseline",
            "macro_features": [],
            "macro_sample_start": macro_build.resolved_sample_start,
            "macro_sample_end": macro_build.resolved_sample_end,
            "selected_macro_features": macro_cols,
            "scale_macro_with_train_window": cfg.scale_macro_with_train_window,
        },
    )
    macro_prepared = _clone_prepared_panel(
        prepared,
        macro_panel,
        feature_columns=list(prepared.feature_columns) + macro_cols,
        continuous_features=list(prepared.continuous_features),
        coverage=macro_coverage,
        diagnostics=macro_diagnostics,
        metadata_updates={
            "run_group": cfg.run_group,
            "variant": "macro",
            "macro_features": macro_cols,
            "macro_sample_start": macro_build.resolved_sample_start,
            "macro_sample_end": macro_build.resolved_sample_end,
            "selected_macro_features": macro_cols,
            "scale_macro_with_train_window": cfg.scale_macro_with_train_window,
        },
    )

    return MacroPreparedVariants(
        baseline=baseline_prepared,
        macro=macro_prepared,
        common_summary=common_summary,
        factor_metadata=macro_build.factor_metadata.copy(),
        diagnostics=macro_build.diagnostics.copy(),
        selected_macro_features=macro_cols,
    )
