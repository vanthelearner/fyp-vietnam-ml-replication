from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import NeuralNetConfig

try:
    import tensorflow as tf
    from tensorflow import keras
except ModuleNotFoundError:  # pragma: no cover - local smoke tests may not have TensorFlow.
    tf = None
    keras = None


@dataclass(slots=True)
class KerasRegressorWrapper:
    model: object

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(X, dtype=np.float32), verbose=0), dtype=float).reshape(-1)


def require_tensorflow() -> None:
    if tf is None or keras is None:
        raise ModuleNotFoundError(
            "TensorFlow is required for the neural-network models. Install the bundle requirements in Colab first."
        )


def build_dense_model(input_dim: int, config: NeuralNetConfig):
    require_tensorflow()
    tf.keras.utils.set_random_seed(config.random_state)

    model = keras.Sequential(name="dense_return_model")
    model.add(keras.layers.Input(shape=(input_dim,)))
    for width in config.hidden_layers:
        model.add(keras.layers.Dense(int(width), activation="relu"))
    model.add(keras.layers.Dense(1))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def fit_dense_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: NeuralNetConfig,
):
    model = build_dense_model(X_train.shape[1], config)
    callback = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
    )
    history = model.fit(
        np.asarray(X_train, dtype=np.float32),
        np.asarray(y_train, dtype=np.float32),
        validation_data=(np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=np.float32)),
        epochs=config.epochs,
        batch_size=config.batch_size,
        verbose=config.verbose,
        callbacks=[callback],
    )
    return model, pd.DataFrame(history.history)
