from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error

from ..config import ElasticNetConfig
from ..prepare import PreparedPanel
from ..splits import TimeSplit
from .base import (
    ModelRunResult,
    SplitArtifact,
    _build_diagnostic_row,
    _build_fit_summary,
    _build_prediction_frame,
    _coefficient_frame,
    _get_macro_feature_names,
    _scale_macro_features,
    _split_frames,
    _stack_frames,
    _zero_out_importance_frame,
)


def run_elastic_net_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
    *,
    config: ElasticNetConfig | None = None,
) -> ModelRunResult:
    """Tune alpha on the validation window, then refit Elastic Net on train+validation."""

    cfg = config or ElasticNetConfig()
    feature_names = list(prepared.feature_columns)
    macro_features = _get_macro_feature_names(prepared, feature_names)
    prediction_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    coefficient_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []
    artifacts: list[SplitArtifact] = []

    for split in splits:
        train, val, test = _split_frames(prepared, split)
        X_train, [X_val] = _scale_macro_features(train[feature_names], [val[feature_names]], macro_features)
        y_train = train["target"]
        y_val = val["target"]
        y_test = test["target"]

        validation_rows = []
        best_alpha = None
        best_rmse = np.inf
        for alpha in cfg.alpha_grid:
            model = ElasticNet(
                alpha=float(alpha),
                l1_ratio=cfg.l1_ratio,
                max_iter=cfg.max_iter,
                selection=cfg.selection,
                random_state=cfg.random_state,
            )
            model.fit(X_train, y_train)
            pred_val = model.predict(X_val)
            rmse = float(np.sqrt(mean_squared_error(y_val, pred_val)))
            validation_rows.append({"split_id": split.split_id, "alpha": float(alpha), "validation_rmse": rmse})
            if rmse < best_rmse:
                best_rmse = rmse
                best_alpha = float(alpha)

        if best_alpha is None:
            raise RuntimeError("Elastic Net tuning failed to select an alpha.")

        trainval = pd.concat([train, val], ignore_index=True)
        X_trainval, [X_test] = _scale_macro_features(trainval[feature_names], [test[feature_names]], macro_features)
        estimator = ElasticNet(
            alpha=best_alpha,
            l1_ratio=cfg.l1_ratio,
            max_iter=cfg.max_iter,
            selection=cfg.selection,
            random_state=cfg.random_state,
        )
        estimator.fit(X_trainval, trainval["target"])
        prediction = estimator.predict(X_test)
        validation_trace = pd.DataFrame(validation_rows)

        prediction_frames.append(_build_prediction_frame("elastic_net", split, test, prediction))
        coefficient_frames.append(_coefficient_frame("elastic_net", split.split_id, estimator, feature_names))
        importance_frames.append(_zero_out_importance_frame("elastic_net", split.split_id, estimator, feature_names, X_test, y_test))
        fit_rows.append(
            _build_fit_summary(
                "elastic_net",
                split,
                len(train),
                len(val),
                len(test),
                selected_alpha=best_alpha,
                validation_rmse=best_rmse,
                l1_ratio=cfg.l1_ratio,
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("elastic_net", split.split_id, "Selected alpha on validation RMSE and refit on train+validation."))
        artifacts.append(
            SplitArtifact(
                split_id=split.split_id,
                estimator=estimator,
                feature_names=feature_names,
                trainval_frame=trainval[["id", "eom", "target"] + feature_names].copy(),
                test_frame=test[["id", "eom", "target"] + feature_names].copy(),
                selected_params={"alpha": best_alpha, "l1_ratio": cfg.l1_ratio},
                validation_trace=validation_trace,
            )
        )

    return ModelRunResult(
        model_name="elastic_net",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=_stack_frames(coefficient_frames),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config=asdict(cfg),
    )
