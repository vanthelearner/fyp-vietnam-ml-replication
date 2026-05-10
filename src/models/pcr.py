from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from ..config import PCRConfig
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
class PCRWrapper:
    pca: PCA
    regression: LinearRegression

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        transformed = self.pca.transform(X)
        return np.asarray(self.regression.predict(transformed), dtype=float).reshape(-1)


def _resolve_component_grid(config: PCRConfig, X_train: pd.DataFrame) -> list[int]:
    max_components = max(1, min(X_train.shape[0], X_train.shape[1]))
    return [value for value in config.component_grid if 1 <= int(value) <= max_components]


def run_pcr_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
    *,
    config: PCRConfig | None = None,
) -> ModelRunResult:
    """Tune PCA dimensionality on validation RMSE, then refit PCR on train+validation."""

    cfg = config or PCRConfig()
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
            pca = PCA(n_components=int(n_components))
            X_train_reduced = pca.fit_transform(X_train)
            X_val_reduced = pca.transform(X_val)
            regression = LinearRegression()
            regression.fit(X_train_reduced, y_train)
            pred_val = np.asarray(regression.predict(X_val_reduced), dtype=float).reshape(-1)
            rmse = float(np.sqrt(mean_squared_error(y_val, pred_val)))
            validation_rows.append({"split_id": split.split_id, "n_components": int(n_components), "validation_rmse": rmse})
            if rmse < best_rmse:
                best_rmse = rmse
                best_components = int(n_components)

        if best_components is None:
            raise RuntimeError("PCR tuning failed to select a component count.")

        trainval = pd.concat([train, val], ignore_index=True)
        X_trainval, [X_test] = _scale_macro_features(trainval[feature_names], [test[feature_names]], macro_features)
        pca = PCA(n_components=best_components)
        regression = LinearRegression()
        regression.fit(pca.fit_transform(X_trainval), trainval["target"])
        estimator = PCRWrapper(pca=pca, regression=regression)
        prediction = estimator.predict(X_test)
        validation_trace = pd.DataFrame(validation_rows)

        prediction_frames.append(_build_prediction_frame("pcr", split, test, prediction))
        importance_frames.append(_zero_out_importance_frame("pcr", split.split_id, estimator, feature_names, X_test, y_test))
        fit_rows.append(
            _build_fit_summary(
                "pcr",
                split,
                len(train),
                len(val),
                len(test),
                selected_n_components=best_components,
                validation_rmse=best_rmse,
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("pcr", split.split_id, "Selected PCR components on validation RMSE and refit on train+validation."))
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
        model_name="pcr",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=pd.DataFrame(),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config=asdict(cfg),
    )
