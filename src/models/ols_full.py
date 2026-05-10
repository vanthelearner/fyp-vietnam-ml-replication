from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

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


def run_ols_full_model(
    prepared: PreparedPanel,
    splits: list[TimeSplit],
) -> ModelRunResult:
    """Run the full-characteristic plain OLS benchmark using all prepared features."""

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
        trainval = pd.concat([train, val], ignore_index=True)
        X_trainval, [X_test] = _scale_macro_features(trainval[feature_names], [test[feature_names]], macro_features)
        y_trainval = trainval["target"]
        y_test = test["target"]

        estimator = LinearRegression()
        estimator.fit(X_trainval, y_trainval)
        prediction = estimator.predict(X_test)

        prediction_frames.append(_build_prediction_frame("ols_full", split, test, prediction))
        coefficient_frames.append(_coefficient_frame("ols_full", split.split_id, estimator, feature_names))
        importance_frames.append(_zero_out_importance_frame("ols_full", split.split_id, estimator, feature_names, X_test, y_test))
        fit_rows.append(
            _build_fit_summary(
                "ols_full",
                split,
                len(train),
                len(val),
                len(test),
                selected_params="estimator=LinearRegression",
            )
        )
        diagnostic_rows.append(_build_diagnostic_row("ols_full", split.split_id, "Fitted plain full-characteristic OLS on train+validation."))
        artifacts.append(
            SplitArtifact(
                split_id=split.split_id,
                estimator=estimator,
                feature_names=feature_names,
                trainval_frame=trainval[["id", "eom", "target"] + feature_names].copy(),
                test_frame=test[["id", "eom", "target"] + feature_names].copy(),
                selected_params={"estimator": "LinearRegression"},
                validation_trace=pd.DataFrame(),
            )
        )

    return ModelRunResult(
        model_name="ols_full",
        predictions=_stack_frames(prediction_frames),
        split_diagnostics=pd.DataFrame(diagnostic_rows),
        fit_summary=pd.DataFrame(fit_rows),
        coefficient_summary=_stack_frames(coefficient_frames),
        feature_importance=_stack_frames(importance_frames),
        artifacts=artifacts,
        config={"estimator": "LinearRegression"},
    )
