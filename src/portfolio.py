from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .config import PortfolioConfig


def _assign_deciles(group: pd.DataFrame, n_buckets: int) -> pd.Series:
    pct_rank = group["prediction"].rank(method="first", pct=True)
    return np.ceil(pct_rank * n_buckets).clip(1, n_buckets).astype(int)


def _weighted_average(values: pd.Series, weights: pd.Series) -> float:
    valid = values.notna() & weights.notna() & (weights > 0)
    if valid.sum() == 0:
        return np.nan
    val = values.loc[valid].to_numpy(dtype=float)
    wgt = weights.loc[valid].to_numpy(dtype=float)
    wgt = wgt / wgt.sum()
    return float(np.sum(val * wgt))


def _cumulative_log_path(series: pd.Series) -> pd.Series:
    clean = pd.Series(series).fillna(0.0)
    return np.log1p(clean).cumsum()


def build_portfolios(
    predictions: pd.DataFrame,
    *,
    config: PortfolioConfig | None = None,
) -> dict[str, pd.DataFrame]:
    cfg = config or PortfolioConfig()
    work = predictions.copy()
    if work.empty:
        empty = pd.DataFrame()
        return {
            "decile_membership": empty,
            "decile_monthly": empty,
            "strategy_monthly": empty,
            "decile_cumulative": empty,
            "strategy_cumulative": empty,
            "config": pd.DataFrame([asdict(cfg)]),
        }

    work["decile"] = work.groupby("eom", group_keys=False).apply(lambda g: _assign_deciles(g, cfg.n_buckets))

    decile_rows = []
    for (formation_month, target_month, decile), group in work.groupby(["eom", "target_month", "decile"], sort=True):
        decile_rows.append(
            {
                "formation_month": formation_month,
                "portfolio_month": target_month,
                "decile": int(decile),
                "n_assets": int(len(group)),
                "pred_excess_return_ew": float(group["prediction"].mean()),
                "pred_excess_return_vw": _weighted_average(group["prediction"], group["portfolio_weight"]),
                "excess_return_ew": float(group["actual_excess_raw"].mean()),
                "excess_return_vw": _weighted_average(group["actual_excess_raw"], group["portfolio_weight"]),
                "return_ew": float(group["actual_raw"].mean()),
                "return_vw": _weighted_average(group["actual_raw"], group["portfolio_weight"]),
                "weight_sum_vw": float(group["portfolio_weight"].dropna().sum()),
            }
        )
    decile_monthly = pd.DataFrame(decile_rows).sort_values(["portfolio_month", "decile"]).reset_index(drop=True)

    strategy_rows = []
    for portfolio_month, month_frame in decile_monthly.groupby("portfolio_month", sort=True):
        top = month_frame.loc[month_frame["decile"] == cfg.long_bucket]
        bottom = month_frame.loc[month_frame["decile"] == cfg.short_bucket]
        if top.empty:
            continue
        top_row = top.iloc[0]
        strategy_rows.append(
            {
                "portfolio_month": portfolio_month,
                "strategy": "long_only_top",
                "pred_excess_return_ew": top_row["pred_excess_return_ew"],
                "pred_excess_return_vw": top_row["pred_excess_return_vw"],
                "excess_return_ew": top_row["excess_return_ew"],
                "excess_return_vw": top_row["excess_return_vw"],
                "return_ew": top_row["return_ew"],
                "return_vw": top_row["return_vw"],
            }
        )
        if not bottom.empty:
            bottom_row = bottom.iloc[0]
            strategy_rows.append(
                {
                    "portfolio_month": portfolio_month,
                    "strategy": "long_short_top_minus_bottom",
                    "pred_excess_return_ew": top_row["pred_excess_return_ew"] - bottom_row["pred_excess_return_ew"],
                    "pred_excess_return_vw": top_row["pred_excess_return_vw"] - bottom_row["pred_excess_return_vw"],
                    "excess_return_ew": top_row["excess_return_ew"] - bottom_row["excess_return_ew"],
                    "excess_return_vw": top_row["excess_return_vw"] - bottom_row["excess_return_vw"],
                    "return_ew": top_row["return_ew"] - bottom_row["return_ew"],
                    "return_vw": top_row["return_vw"] - bottom_row["return_vw"],
                }
            )
    strategy_monthly = pd.DataFrame(strategy_rows).sort_values(["portfolio_month", "strategy"]).reset_index(drop=True)

    if not decile_monthly.empty:
        decile_cumulative = decile_monthly.copy()
        decile_cumulative["cum_log_return_ew"] = decile_cumulative.groupby("decile")["return_ew"].transform(_cumulative_log_path)
        decile_cumulative["cum_log_return_vw"] = decile_cumulative.groupby("decile")["return_vw"].transform(_cumulative_log_path)
    else:
        decile_cumulative = pd.DataFrame()

    if not strategy_monthly.empty:
        strategy_cumulative = strategy_monthly.copy()
        strategy_cumulative["cum_log_return_ew"] = strategy_cumulative.groupby("strategy")["return_ew"].transform(_cumulative_log_path)
        strategy_cumulative["cum_log_return_vw"] = strategy_cumulative.groupby("strategy")["return_vw"].transform(_cumulative_log_path)
    else:
        strategy_cumulative = pd.DataFrame()

    return {
        "decile_membership": work.sort_values(["eom", "decile", "prediction"], ascending=[True, True, False]).reset_index(drop=True),
        "decile_monthly": decile_monthly,
        "strategy_monthly": strategy_monthly,
        "decile_cumulative": decile_cumulative,
        "strategy_cumulative": strategy_cumulative,
        "config": pd.DataFrame([asdict(cfg)]),
    }


def summarize_portfolios(
    portfolios: dict[str, pd.DataFrame],
    *,
    config: PortfolioConfig | None = None,
) -> dict[str, pd.DataFrame]:
    cfg = config or PortfolioConfig()
    decile_monthly = portfolios["decile_monthly"].copy()
    strategy_monthly = portfolios["strategy_monthly"].copy()

    def _summary(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        rows = []
        for label, group in frame.groupby(group_col, sort=True):
            vol_ew = float(group["return_ew"].std())
            vol_vw = float(group["return_vw"].std())
            rows.append(
                {
                    group_col: label,
                    "months": int(group["portfolio_month"].nunique()),
                    "mean_excess_return_ew": float(group["excess_return_ew"].mean()),
                    "mean_excess_return_vw": float(group["excess_return_vw"].mean()),
                    "mean_return_ew": float(group["return_ew"].mean()),
                    "mean_return_vw": float(group["return_vw"].mean()),
                    "vol_return_ew": vol_ew,
                    "vol_return_vw": vol_vw,
                    "sharpe_ew": float(group["excess_return_ew"].mean() / vol_ew * np.sqrt(cfg.annualisation))
                    if pd.notna(vol_ew) and vol_ew > 0
                    else np.nan,
                    "sharpe_vw": float(group["excess_return_vw"].mean() / vol_vw * np.sqrt(cfg.annualisation))
                    if pd.notna(vol_vw) and vol_vw > 0
                    else np.nan,
                }
            )
        return pd.DataFrame(rows)

    return {
        "decile_summary": _summary(decile_monthly, "decile"),
        "strategy_summary": _summary(strategy_monthly, "strategy"),
    }
