from __future__ import annotations

import numpy as np
import pandas as pd

from .models.base import ModelRunResult, zero_benchmark_r2


def _spearman_ic(group: pd.DataFrame) -> float:
    if len(group) < 3:
        return np.nan
    if group["prediction"].nunique() < 2 or group["actual"].nunique() < 2:
        return np.nan
    return float(group["prediction"].corr(group["actual"], method="spearman"))


def compute_feature_importance(run: ModelRunResult) -> pd.DataFrame:
    frame = run.feature_importance.copy()
    if frame.empty:
        return pd.DataFrame()

    summary = (
        frame.groupby(["model", "importance_type", "feature"], sort=True)
        .agg(
            mean_value=("value", "mean"),
            median_value=("value", "median"),
            mean_abs_value=("value", lambda x: float(np.mean(np.abs(x)))),
            observations=("value", "size"),
        )
        .reset_index()
    )

    # Normalise zero-out importance so the model-level contributions sum to one.
    zero_mask = summary["importance_type"].eq("zero_out_r2_drop")
    if zero_mask.any():
        totals = summary.loc[zero_mask].groupby("model")["mean_abs_value"].transform("sum")
        summary.loc[zero_mask, "relative_importance"] = summary.loc[zero_mask, "mean_abs_value"] / totals.replace(0, np.nan)
    else:
        summary["relative_importance"] = np.nan

    return summary.sort_values(["model", "importance_type", "mean_abs_value"], ascending=[True, True, False]).reset_index(drop=True)


def evaluate_model(run: ModelRunResult) -> dict[str, pd.DataFrame]:
    predictions = run.predictions.copy()
    if predictions.empty:
        empty = pd.DataFrame()
        return {
            "metrics": empty,
            "monthly_ic": empty,
            "feature_summary": empty,
            "predictions": predictions,
            "split_diagnostics": run.split_diagnostics.copy(),
            "fit_summary": run.fit_summary.copy(),
            "coefficient_summary": run.coefficient_summary.copy(),
            "feature_importance": run.feature_importance.copy(),
        }

    errors = predictions["actual"] - predictions["prediction"]
    metrics = pd.DataFrame(
        [
            {
                "model": run.model_name,
                "predictions": int(len(predictions)),
                "months_scored": int(predictions["target_month"].nunique()),
                "rmse": float(np.sqrt(np.mean(np.square(errors)))),
                "mae": float(np.mean(np.abs(errors))),
                "hit_rate": float((np.sign(predictions["prediction"]) == np.sign(predictions["actual"])).mean()),
                "r2oos_zero_benchmark": zero_benchmark_r2(predictions["actual"], predictions["prediction"]),
                "avg_actual_excess": float(predictions["actual"].mean()),
                "avg_predicted_excess": float(predictions["prediction"].mean()),
            }
        ]
    )

    monthly_ic = (
        predictions.groupby(["model", "target_month"], sort=True)
        .apply(_spearman_ic, include_groups=False)
        .rename("ic")
        .reset_index()
    )
    if not monthly_ic.empty:
        ic_stats = (
            monthly_ic.groupby("model", sort=True)["ic"]
            .agg(["mean", "std", "count", "median"])
            .rename(columns={"mean": "mean_ic", "std": "std_ic", "count": "ic_months", "median": "median_ic"})
            .reset_index()
        )
        ic_stats["ic_tstat"] = ic_stats["mean_ic"] / (ic_stats["std_ic"] / np.sqrt(ic_stats["ic_months"]))
        metrics = metrics.merge(ic_stats, on="model", how="left")

    feature_summary = compute_feature_importance(run)

    return {
        "metrics": metrics,
        "monthly_ic": monthly_ic,
        "feature_summary": feature_summary,
        "predictions": predictions,
        "split_diagnostics": run.split_diagnostics.copy(),
        "fit_summary": run.fit_summary.copy(),
        "coefficient_summary": run.coefficient_summary.copy(),
        "feature_importance": run.feature_importance.copy(),
    }
