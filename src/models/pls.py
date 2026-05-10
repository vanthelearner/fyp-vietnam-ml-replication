from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error

from ..config import PLSConfig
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


@dataclass(slots=True)
class PLSWrapper:
    model: PLSRegression

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=float).reshape(-1)


def _resolve_component_grid(config: PLSConfig, X_train: pd.DataFrame) -> list[int]:
    max_components = max(1, min(X_train.shape[1], max(1, X_train.shape[0] - 1)))
    return [value for value in config.component_grid if 1 <= int(value) <= max_components]


def run_pls_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
    *,
    config: PLSConfig | None = None,
) -> ModelRunResult:
    """Tune the number of latent components on validation RMSE, then refit on train+validation."""

    cfg = config or PLSConfig()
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

        component_grid = _resolve_component_grid(cfg, X_train)
        validation_rows = []
        best_components = None
        best_rmse = np.inf
        for n_components in component_grid:
            model = PLSRegression(n_components=int(n_components), scale=False)
            model.fit(X_train, y_train)
            pred_val = np.asarray(model.predict(X_val), dtype=float).reshape(-1)
            rmse = float(np.sqrt(mean_squared_error(y_val, pred_val)))
            validation_rows.append({"split_id": split.split_id, "n_components": int(n_components), "validation_rmse": rmse})
            if rmse < best_rmse:
                best_rmse = rmse
                best_components = int(n_components)

        if best_components is None:
            raise RuntimeError("PLS tuning failed to select a component count.")

        trainval = pd.concat([train, val], ignore_index=True)
        X_trainval, [X_test] = _scale_macro_features(trainval[feature_names], [test[feature_names]], macro_features)
        estimator = PLSWrapper(model=PLSRegression(n_components=best_components, scale=False))
        estimator.model.fit(X_trainval, trainval["target"])
        prediction = estimator.predict(X_test)
        validation_trace = pd.DataFrame(validation_rows)

        prediction_frames.append(_build_prediction_frame("pls", split, test, prediction))
        importance_frames.append(_zero_out_importance_frame("pls", split.split_id, estimator, feature_names, X_test, y_test))
        fit_rows.append(
            _build_fit_summary(
                "pls",
                split,
                len(train),
                len(val),
                len(test),
                selected_n_components=best_components,
                validation_rmse=best_rmse,
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("pls", split.split_id, "Selected PLS components on validation RMSE and refit on train+validation."))
        artifacts.append(
            SplitArtifact(
                split_id=split.split_id,
                estimator=estimator,
                feature_names=feature_names,
                trainval_frame=trainval[["id", "eom", "target"] + feature_names].copy(),
                test_frame=test[["id", "eom", "target"] + feature_names].copy(),
                selected_params={"n_components": best_components},
                validation_trace=validation_trace,
            )
        )

    return ModelRunResult(
        model_name="pls",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=pd.DataFrame(),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config=asdict(cfg),
    )
