from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..prepare import PreparedPanel
from ..splits import TimeSplit


@dataclass(slots=True)
class SplitArtifact:
    split_id: int
    estimator: Any
    feature_names: list[str]
    trainval_frame: pd.DataFrame
    test_frame: pd.DataFrame
    selected_params: dict[str, Any]
    validation_trace: pd.DataFrame


@dataclass(slots=True)
class ModelRunResult:
    model_name: str
    predictions: pd.DataFrame
    split_diagnostics: pd.DataFrame
    fit_summary: pd.DataFrame
    coefficient_summary: pd.DataFrame
    feature_importance: pd.DataFrame
    artifacts: list[SplitArtifact]
    config: dict[str, Any]


def zero_benchmark_r2(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = float(np.square(y_true).sum())
    if denom == 0:
        return np.nan
    return 1.0 - float(np.square(y_true - y_pred).sum()) / denom


def _split_frames(prepared: PreparedPanel, split: TimeSplit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = prepared.prepared_panel
    train = panel.iloc[split.train_index].copy().reset_index(drop=True)
    val = panel.iloc[split.val_index].copy().reset_index(drop=True)
    test = panel.iloc[split.test_index].copy().reset_index(drop=True)
    return train, val, test


def _build_prediction_frame(
    model_name: str,
    split: TimeSplit,
    test: pd.DataFrame,
    prediction: np.ndarray,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "model": model_name,
            "split_id": split.split_id,
            "id": test["id"].to_numpy(),
            "date": test["date"].to_numpy(),
            "eom": test["eom"].to_numpy(),
            "target_month": test["target_month"].to_numpy(),
            "actual": test["target"].to_numpy(dtype=float),
            "actual_excess_raw": test["actual_excess_raw"].to_numpy(dtype=float),
            "actual_raw": test["actual_raw"].to_numpy(dtype=float),
            "prediction": np.asarray(prediction, dtype=float).reshape(-1),
            "benchmark_prediction": test["benchmark_prediction"].to_numpy(dtype=float),
            "portfolio_weight": test["portfolio_weight"].to_numpy(dtype=float),
            "train_start": split.train_months[0],
            "train_end": split.train_months[-1],
            "val_start": split.val_months[0],
            "val_end": split.val_months[-1],
            "test_start": split.test_months[0],
            "test_end": split.test_months[-1],
        }
    )
    return out


def _coefficient_frame(model_name: str, split_id: int, estimator: Any, feature_names: list[str]) -> pd.DataFrame:
    intercept = float(getattr(estimator, "intercept_", np.nan))
    coefs = np.asarray(getattr(estimator, "coef_", np.repeat(np.nan, len(feature_names))), dtype=float).reshape(-1)
    if len(coefs) != len(feature_names):
        coefs = np.repeat(np.nan, len(feature_names))
    return pd.DataFrame(
        {
            "model": model_name,
            "split_id": split_id,
            "feature": ["intercept"] + feature_names,
            "coefficient": np.concatenate(([intercept], coefs)),
        }
    )


def _native_importance_frame(model_name: str, split_id: int, feature_names: list[str], values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": model_name,
            "split_id": split_id,
            "feature": feature_names,
            "importance_type": "native_importance",
            "value": np.asarray(values, dtype=float).reshape(-1),
        }
    )


def _zero_out_importance_frame(
    model_name: str,
    split_id: int,
    estimator: Any,
    feature_names: list[str],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    # Zeroing one feature at a time keeps the importance calculation model-agnostic.
    base_pred = np.asarray(estimator.predict(X_test), dtype=float).reshape(-1)
    base_r2 = zero_benchmark_r2(y_test, base_pred)
    rows = []
    for feature in feature_names:
        X_zero = X_test.copy()
        X_zero[feature] = 0.0
        zero_pred = np.asarray(estimator.predict(X_zero), dtype=float).reshape(-1)
        zero_r2 = zero_benchmark_r2(y_test, zero_pred)
        rows.append(
            {
                "model": model_name,
                "split_id": split_id,
                "feature": feature,
                "importance_type": "zero_out_r2_drop",
                "value": base_r2 - zero_r2,
            }
        )
    return pd.DataFrame(rows)


def _stack_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _build_fit_summary(
    model_name: str,
    split: TimeSplit,
    train_rows: int,
    val_rows: int,
    test_rows: int,
    **extra: Any,
) -> dict[str, Any]:
    row = {
        "model": model_name,
        "split_id": split.split_id,
        "train_rows": int(train_rows),
        "val_rows": int(val_rows),
        "test_rows": int(test_rows),
        "train_start": split.train_months[0],
        "train_end": split.train_months[-1],
        "val_start": split.val_months[0],
        "val_end": split.val_months[-1],
        "test_start": split.test_months[0],
        "test_end": split.test_months[-1],
    }
    row.update(extra)
    return row


def _build_diagnostic_row(model_name: str, split_id: int, notes: str) -> dict[str, Any]:
    return {"model": model_name, "split_id": split_id, "status": "ok", "notes": notes}


def _get_macro_feature_names(prepared: PreparedPanel, feature_names: list[str]) -> list[str]:
    wanted = prepared.metadata.get("macro_features", [])
    return [feature for feature in wanted if feature in feature_names]


def _scale_macro_features(
    fit_frame: pd.DataFrame,
    apply_frames: list[pd.DataFrame],
    macro_features: list[str],
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    X_fit = fit_frame.copy()
    X_apply = [frame.copy() for frame in apply_frames]
    if not macro_features:
        return X_fit, X_apply

    for column in macro_features:
        mean_value = X_fit[column].mean()
        std_value = X_fit[column].std(ddof=0)
        if pd.isna(std_value) or std_value == 0:
            X_fit[column] = 0.0
            for frame in X_apply:
                frame[column] = 0.0
            continue
        X_fit[column] = (X_fit[column] - mean_value) / std_value
        for frame in X_apply:
            frame[column] = (frame[column] - mean_value) / std_value
    return X_fit, X_apply


def relabel_run_result(run: ModelRunResult, model_name: str) -> ModelRunResult:
    """Rename a finished model run so one notebook can save baseline and macro variants side by side."""

    run.model_name = model_name
    run.config = dict(run.config)
    run.config["output_model_name"] = model_name

    for frame_name in (
        "predictions",
        "split_diagnostics",
        "fit_summary",
        "coefficient_summary",
        "feature_importance",
    ):
        frame = getattr(run, frame_name)
        if isinstance(frame, pd.DataFrame) and not frame.empty and "model" in frame.columns:
            frame["model"] = model_name

    for artifact in run.artifacts:
        if isinstance(artifact.validation_trace, pd.DataFrame) and not artifact.validation_trace.empty:
            artifact.validation_trace["model"] = model_name
    return run


__all__ = [
    "ModelRunResult",
    "SplitArtifact",
    "_build_diagnostic_row",
    "_build_fit_summary",
    "_build_prediction_frame",
    "_coefficient_frame",
    "_native_importance_frame",
    "_get_macro_feature_names",
    "_scale_macro_features",
    "_split_frames",
    "_stack_frames",
    "_zero_out_importance_frame",
    "relabel_run_result",
    "zero_benchmark_r2",
]
