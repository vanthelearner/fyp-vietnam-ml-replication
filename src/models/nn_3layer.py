from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd

from ..config import NeuralNetConfig
from ..prepare import PreparedPanel
from ..splits import TimeSplit
from .base import (
    ModelRunResult,
    SplitArtifact,
    _build_diagnostic_row,
    _build_fit_summary,
    _build_prediction_frame,
    _get_macro_feature_names,
    _scale_macro_features,
    _split_frames,
    _stack_frames,
    _zero_out_importance_frame,
)
from .nn_common import KerasRegressorWrapper, fit_dense_model


def run_nn_3layer_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
    *,
    config: NeuralNetConfig | None = None,
) -> ModelRunResult:
    cfg = replace(config, hidden_layers=(128, 64, 32)) if config is not None else NeuralNetConfig(hidden_layers=(128, 64, 32))
    feature_names = list(prepared.feature_columns)
    macro_features = _get_macro_feature_names(prepared, feature_names)
    prediction_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    importance_frames: list[pd.DataFrame] = []
    artifacts: list[SplitArtifact] = []

    for split in splits:
        train, val, test = _split_frames(prepared, split)
        X_train, [X_val, X_test] = _scale_macro_features(train[feature_names], [val[feature_names], test[feature_names]], macro_features)
        model, history = fit_dense_model(X_train, train["target"], X_val, val["target"], cfg)
        estimator = KerasRegressorWrapper(model=model)
        prediction = estimator.predict(X_test)

        prediction_frames.append(_build_prediction_frame("nn_3layer", split, test, prediction))
        importance_frames.append(_zero_out_importance_frame("nn_3layer", split.split_id, estimator, feature_names, X_test, test["target"]))
        fit_rows.append(
            _build_fit_summary(
                "nn_3layer",
                split,
                len(train),
                len(val),
                len(test),
                hidden_layers=list(cfg.hidden_layers),
                best_val_loss=float(history["val_loss"].min()) if "val_loss" in history else None,
                epochs_ran=int(len(history)),
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("nn_3layer", split.split_id, "Fitted 3-layer dense network with early stopping."))
        artifacts.append(
            SplitArtifact(
                split_id=split.split_id,
                estimator=estimator,
                feature_names=feature_names,
                trainval_frame=pd.concat([train, val], ignore_index=True)[["id", "eom", "target"] + feature_names].copy(),
                test_frame=test[["id", "eom", "target"] + feature_names].copy(),
                selected_params={"hidden_layers": list(cfg.hidden_layers)},
                validation_trace=history.assign(split_id=split.split_id),
            )
        )

    return ModelRunResult(
        model_name="nn_3layer",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=pd.DataFrame(),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config=asdict(cfg),
    )
