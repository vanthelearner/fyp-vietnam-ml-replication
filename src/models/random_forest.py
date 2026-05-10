from __future__ import annotations

from dataclasses import asdict

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from ..config import RandomForestConfig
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


def _resolve_max_features_grid(feature_count: int, config: RandomForestConfig) -> list[int]:
    return sorted({int(value) for value in config.max_features_grid if 0 < int(value) <= feature_count})


def run_random_forest_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
    *,
    config: RandomForestConfig | None = None,
) -> ModelRunResult:
    """Tune max_depth and max_features on the validation set before the final refit."""

    cfg = config or RandomForestConfig()
    feature_names = list(prepared.feature_columns)
    macro_features = _get_macro_feature_names(prepared, feature_names)
    max_features_grid = _resolve_max_features_grid(len(feature_names), cfg)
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
        best_mse = float("inf")
        validation_rows = []
        for max_depth in cfg.depth_grid:
            for max_features in max_features_grid:
                model = RandomForestRegressor(
                    bootstrap=cfg.bootstrap,
                    random_state=cfg.random_state,
                    n_estimators=cfg.n_estimators,
                    n_jobs=cfg.n_jobs,
                    max_depth=int(max_depth),
                    max_features=int(max_features),
                )
                model.fit(X_train, y_train)
                pred_val = model.predict(X_val)
                mse = float(mean_squared_error(y_val, pred_val))
                validation_rows.append(
                    {
                        "split_id": split.split_id,
                        "max_depth": int(max_depth),
                        "max_features": int(max_features),
                        "validation_mse": mse,
                    }
                )
                if mse < best_mse:
                    best_mse = mse
                    best_params = {"max_depth": int(max_depth), "max_features": int(max_features)}

        if best_params is None:
            raise RuntimeError("Random forest tuning failed to select hyperparameters.")

        trainval = pd.concat([train, val], ignore_index=True)
        X_trainval, [X_test] = _scale_macro_features(trainval[feature_names], [test[feature_names]], macro_features)
        estimator = RandomForestRegressor(
            bootstrap=cfg.bootstrap,
            random_state=cfg.random_state,
            n_estimators=cfg.n_estimators,
            n_jobs=cfg.n_jobs,
            max_depth=best_params["max_depth"],
            max_features=best_params["max_features"],
        )
        estimator.fit(X_trainval, trainval["target"])
        prediction = estimator.predict(X_test)
        validation_trace = pd.DataFrame(validation_rows)

        prediction_frames.append(_build_prediction_frame("random_forest", split, test, prediction))
        importance_frames.append(_native_importance_frame("random_forest", split.split_id, feature_names, estimator.feature_importances_))
        importance_frames.append(_zero_out_importance_frame("random_forest", split.split_id, estimator, feature_names, X_test, y_test))
        fit_rows.append(
            _build_fit_summary(
                "random_forest",
                split,
                len(train),
                len(val),
                len(test),
                selected_max_depth=best_params["max_depth"],
                selected_max_features=best_params["max_features"],
                validation_mse=best_mse,
                n_estimators=cfg.n_estimators,
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("random_forest", split.split_id, "Selected max_depth and max_features on validation MSE and refit on train+validation."))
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
        model_name="random_forest",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=pd.DataFrame(),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config={**asdict(cfg), "resolved_max_features_grid": max_features_grid},
    )
