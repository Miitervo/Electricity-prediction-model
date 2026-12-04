#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np

import keras
from model_support.results import calculate_metrics

# ================================================================================================
# Fit target transformations using training observations only
# ================================================================================================

def fit_target_transform(y_train, baseline_train, mode):

    if mode not in ["raw", "scaled", "residual", "scaled_residual"]:
        raise ValueError("Unknown target transformation!")
    residual = "residual" in mode
    target = np.asarray(y_train, dtype=np.float64)
    if residual:
        target = target - baseline_train

    mean = float(target.mean()) if "scaled" in mode else 0.0
    scale = float(target.std()) if "scaled" in mode else 1.0
    if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training target transformation is invalid!")
    return {"mode": mode, "residual": residual, "mean": mean, "scale": scale}


def restore_consumption_output(core, transformation, baseline_index, baseline_mean, baseline_scale):

    if transformation["mode"] == "raw":
        return core

    inputs = keras.Input(shape=core.input_shape[1:])
    outputs = core(inputs)
    outputs = keras.layers.Rescaling(
        scale=transformation["scale"], offset=transformation["mean"]
    )(outputs)
    if transformation["residual"]:
        previous_day = inputs[:, baseline_index:baseline_index + 1]
        previous_day = keras.layers.Rescaling(scale=baseline_scale, offset=baseline_mean)(previous_day)
        outputs = keras.layers.Add()([outputs, previous_day])
    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

# ================================================================================================
# Record prediction errors in MW even when the optimization target is transformed
# ================================================================================================

class ConsumptionMetrics(keras.callbacks.Callback):

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["mse_MW2"] = logs["mse"] * self.scale ** 2
            logs["val_mse_MW2"] = logs["val_mse"] * self.scale ** 2
            logs["mae_MW"] = logs["mae"] * self.scale
            logs["val_mae_MW"] = logs["val_mae"] * self.scale

# ================================================================================================
# Train a configuration and return a model that predicts consumption in MW
# ================================================================================================

def train_experiment(view, prepared, settings, feature_metadata, seed, epochs,
                     history_file, verbose=0, *, model_builder, patience, early_stopping=True):

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    train_inputs, val_inputs = view["train"], view["val"]
    residual = "residual" in settings["target"]
    baseline_index = view["columns"].index("consumption_lag_24h") if "consumption_lag_24h" in view["columns"] else None
    if residual and baseline_index is None:
        raise ValueError("Residual prediction requires consumption_lag_24h as an input.")
    baseline_mean = feature_metadata["baseline_feature_mean"]
    baseline_scale = feature_metadata["baseline_feature_scale"]

    def baseline(values):
        return values[:, baseline_index].astype(np.float64) * baseline_scale + baseline_mean

    transformation = fit_target_transform(
        prepared["y_train"], baseline(train_inputs) if residual else None, settings["target"]
    )

    def training_target(values, inputs):
        target = values.astype(np.float64)
        if transformation["residual"]:
            target = target - baseline(inputs)
        return ((target - transformation["mean"]) / transformation["scale"]).astype(np.float32)

    core = model_builder(
        train_inputs.shape[1], hidden_units=settings["hidden_units"],
        learning_rate=settings["learning_rate"], regularization=settings["regularization"],
        initializer=settings["initializer"], include_mse=True
    )
    callbacks = []
    if early_stopping:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_mse", patience=patience, restore_best_weights=True))
    callbacks.extend([
        keras.callbacks.TerminateOnNaN(),
        ConsumptionMetrics(transformation["scale"]),
        keras.callbacks.CSVLogger(str(history_file))
    ])
    start = time.perf_counter()
    history = core.fit(
        train_inputs, training_target(prepared["y_train"], train_inputs),
        validation_data=(val_inputs, training_target(prepared["y_val"], val_inputs)),
        epochs=epochs, batch_size=settings["batch_size"], shuffle=True, verbose=verbose,
        callbacks=callbacks
    )
    elapsed = time.perf_counter() - start
    if not all(np.isfinite(values).all() for values in history.history.values()):
        raise ValueError("Non-finite experimental training metrics!")

    model = restore_consumption_output(
        core, transformation, baseline_index, baseline_mean, baseline_scale
    )
    predicted = model.predict(val_inputs, batch_size=settings["batch_size"], verbose=0).reshape(-1)
    train_prediction = model.predict(train_inputs, batch_size=settings["batch_size"], verbose=0).reshape(-1)
    best_epoch = int(np.argmin(history.history["val_mse"]) + 1)
    metrics = {
        "seed": seed, "features": train_inputs.shape[1],
        "epochs_run": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "saved_epoch": best_epoch if early_stopping else len(history.history["loss"]),
        "training_seconds": elapsed,
        "train_mae_MW": calculate_metrics(prepared["y_train"], train_prediction)["mae_MW"],
        **calculate_metrics(prepared["y_val"], predicted)
    }
    return model, history, predicted, metrics, transformation

# ================================================================================================
# Keep the original raw-target training procedure available as a comparison control
# ================================================================================================

def train_reference_model(train_inputs, y_train, val_inputs, y_val, seed, epochs,
                          batch_size, verbose, history_file, *, model_builder, patience):

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = model_builder(train_inputs.shape[1])
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        keras.callbacks.TerminateOnNaN()
    ]
    if history_file is not None:
        callbacks.append(keras.callbacks.CSVLogger(str(history_file)))

    start = time.perf_counter()
    history = model.fit(
        train_inputs, y_train, validation_data=(val_inputs, y_val),
        epochs=epochs, batch_size=batch_size, callbacks=callbacks,
        shuffle=True, verbose=verbose
    )
    elapsed = time.perf_counter() - start
    if not all(np.isfinite(values).all() for values in history.history.values()):
        raise ValueError("Non-finite training metrics detected!")

    predicted = model.predict(val_inputs, batch_size=batch_size, verbose=0).reshape(-1)
    train_metrics = model.evaluate(
        train_inputs, y_train, batch_size=batch_size, verbose=0, return_dict=True
    )
    metrics = {
        "seed": seed, "features": train_inputs.shape[1],
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "training_seconds": elapsed,
        "train_mae_MW": float(train_metrics["mae"]),
        **calculate_metrics(y_val, predicted)
    }
    return model, history, predicted, metrics
