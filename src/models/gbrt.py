from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from ..config import GBRTConfig
from ..prepare import PreparedPanel
from ..splits import TimeSplit
from .base import (
    ModelRunResult,
    SplitArtifact,
    _build_diagnostic_row,
    _build_fit_summary,
    _build_prediction_frame,
    _get_macro_feature_names,
    _native_importance_frame,
    _scale_macro_features,
    _split_frames,
    _stack_frames,
    _zero_out_importance_frame,
)


def huber_loss_error(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray, *, delta: float) -> float:
    residual = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    quadratic = np.minimum(residual, delta)
    linear = residual - quadratic
    return float(np.mean(0.5 * quadratic**2 + delta * linear))


def run_gbrt_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
    *,
    config: GBRTConfig | None = None,
) -> ModelRunResult:
    """Tune the huber-boosting grid on validation Huber loss, then refit on train+validation."""

    cfg = config or GBRTConfig()
    feature_names = list(prepared.feature_columns)
    macro_features = _get_macro_feature_names(prepared, feature_names)
    prediction_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    importance_frames: list[pd.DataFrame] = []
    artifacts: list[SplitArtifact] = []

    for split in splits:
        train, val, test = _split_frames(prepared, split)
        X_train, [X_val] = _scale_macro_features(train[feature_names], [val[feature_names]], macro_features)
        y_train = train["target"]
        y_val = val["target"]
        y_test = test["target"]

        best_params = None
        best_loss = np.inf
        validation_rows = []
        for max_depth in cfg.depth_grid:
            for n_estimators in cfg.n_estimators_grid:
                for learning_rate in cfg.learning_rate_grid:
                    for max_features in cfg.max_features_grid:
                        for min_samples_split in cfg.min_samples_split_grid:
                            for min_samples_leaf in cfg.min_samples_leaf_grid:
                                params = {
                                    "loss": "huber",
                                    "max_depth": int(max_depth),
                                    "n_estimators": int(n_estimators),
                                    "learning_rate": float(learning_rate),
                                    "max_features": max_features,
                                    "min_samples_split": int(min_samples_split),
                                    "min_samples_leaf": int(min_samples_leaf),
                                    "random_state": cfg.random_state,
                                }
                                model = GradientBoostingRegressor(**params)
                                model.fit(X_train, y_train)
                                pred_val = model.predict(X_val)
                                loss = huber_loss_error(y_val, pred_val, delta=cfg.huber_delta)
                                validation_rows.append({"split_id": split.split_id, **params, "validation_huber_loss": loss})
                                if loss < best_loss:
                                    best_loss = loss
                                    best_params = params

        if best_params is None:
            raise RuntimeError("GBRT tuning failed to select hyperparameters.")

        trainval = pd.concat([train, val], ignore_index=True)
        X_trainval, [X_test] = _scale_macro_features(trainval[feature_names], [test[feature_names]], macro_features)
        estimator = GradientBoostingRegressor(**best_params)
        estimator.fit(X_trainval, trainval["target"])
        prediction = estimator.predict(X_test)
        validation_trace = pd.DataFrame(validation_rows)

        prediction_frames.append(_build_prediction_frame("gbrt", split, test, prediction))
        importance_frames.append(_native_importance_frame("gbrt", split.split_id, feature_names, estimator.feature_importances_))
        importance_frames.append(_zero_out_importance_frame("gbrt", split.split_id, estimator, feature_names, X_test, y_test))
        fit_rows.append(
            _build_fit_summary(
                "gbrt",
                split,
                len(train),
                len(val),
                len(test),
                validation_huber_loss=best_loss,
                **best_params,
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("gbrt", split.split_id, "Selected GBRT hyperparameters on validation Huber loss and refit on train+validation."))
        artifacts.append(
            SplitArtifact(
                split_id=split.split_id,
                estimator=estimator,
                feature_names=feature_names,
                trainval_frame=trainval[["id", "eom", "target"] + feature_names].copy(),
                test_frame=test[["id", "eom", "target"] + feature_names].copy(),
                selected_params=best_params,
                validation_trace=validation_trace,
            )
        )

    return ModelRunResult(
        model_name="gbrt",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=pd.DataFrame(),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config=asdict(cfg),
    )
