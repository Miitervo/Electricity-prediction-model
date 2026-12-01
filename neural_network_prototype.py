#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

os.environ["KERAS_BACKEND"] = "torch"

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers

from model_support.data import MODELS_DIRECTORY, get_experiments, load_prepared_data, select_inputs
from model_support.results import (
    calculate_metrics, create_run_directory, save_model_artifacts,
    save_prediction_reports, save_run_configuration
)

# ================================================================================================
# 1. Global training parameters
# ================================================================================================

EPOCHS = 50
BATCH_SIZE = 128
SEED = 42
PATIENCE = 10
LEARNING_RATE = 0.001

# ================================================================================================
# 2. Shared network definition
# ================================================================================================

def build_model(n_features):

    model = keras.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(1)
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"]
    )
    return model

# ================================================================================================
# 3. Shared training procedure for the combined model and comparison experiments
# ================================================================================================

def train_model(train_inputs, y_train, val_inputs, y_val, seed=SEED, epochs=EPOCHS,
                batch_size=BATCH_SIZE, verbose=2, history_file=None):

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_model(train_inputs.shape[1])

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        ),
        keras.callbacks.TerminateOnNaN()
    ]
    if history_file is not None:
        callbacks.append(keras.callbacks.CSVLogger(str(history_file)))

    start_time = time.perf_counter()
    history = model.fit(
        train_inputs, y_train,
        validation_data=(val_inputs, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=callbacks, shuffle=True, verbose=verbose
    )
    training_seconds = time.perf_counter() - start_time

    if not all(np.isfinite(values).all() for values in history.history.values()):
        raise ValueError("Non-finite training metrics detected!")

    # Evaluate the restored best weights, rather than the last epoch's weights.
    predicted = model.predict(val_inputs, batch_size=batch_size, verbose=0).reshape(-1)
    train_metrics = model.evaluate(
        train_inputs, y_train, batch_size=batch_size, verbose=0, return_dict=True
    )
    metrics = {
        "seed": seed,
        "features": train_inputs.shape[1],
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "training_seconds": training_seconds,
        "train_mae_MW": float(train_metrics["mae"]),
        **calculate_metrics(y_val, predicted)
    }
    return model, history, predicted, metrics

# ================================================================================================
# 4. Train and save the combined model when this file is executed directly
# ================================================================================================

def main():

    parser = argparse.ArgumentParser(description="Train the combined electricity consumption model.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--results-dir", type=Path, default=MODELS_DIRECTORY)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("Seed must be an integer between 0 and 2**32 - 1.")

    prepared = load_prepared_data()
    experiment = "history_weather_calendar"
    selected_columns = get_experiments(prepared)[experiment]
    train_inputs, val_inputs = select_inputs(prepared, selected_columns)
    output_directory = create_run_directory(args.results_dir)

    save_run_configuration(
        output_directory, prepared, {experiment: selected_columns},
        [args.seed], args.epochs, args.batch_size, PATIENCE, LEARNING_RATE
    )

    print("Training the combined history, weather, and calendar model.")
    print("Input features:", train_inputs.shape[1])
    print("Training observations:", len(prepared["y_train"]))
    print("Validation observations:", len(prepared["y_val"]))
    print("Evaluation uses observed weather; this is not an operational 24-hour forecast.")
    print("Saving model to:", output_directory)

    name = f"{experiment}_seed{args.seed}"
    model, history, predicted, metrics = train_model(
        train_inputs, prepared["y_train"], val_inputs, prepared["y_val"],
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        verbose=args.verbose, history_file=output_directory / f"{name}_history.csv"
    )

    save_model_artifacts(output_directory, name, model, history)
    pd.DataFrame([{"experiment": experiment, **metrics}]).to_csv(
        output_directory / "metrics.csv", index=False
    )
    predictions = pd.DataFrame({
        "actual_MW": prepared["y_val"], name: predicted
    }, index=pd.to_datetime(prepared["val_timestamps"], utc=True))
    predictions.index.name = "Time"
    predictions.to_csv(output_directory / "validation_predictions.csv")
    save_prediction_reports(output_directory, predictions, ["actual_MW", name])

    print(f"\nValidation MAE: {metrics['mae_MW']:.2f} MW")
    print(f"Validation RMSE: {metrics['rmse_MW']:.2f} MW")
    print("Model saved successfully:", output_directory)


if __name__ == "__main__":
    main()
