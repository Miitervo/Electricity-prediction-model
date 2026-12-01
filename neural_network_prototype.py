#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

os.environ["KERAS_BACKEND"] = "torch"

import json

import joblib
import pandas as pd
import keras
from keras import layers

from model_support.data import MODELS_DIRECTORY, PROCESSED_DATA_DIRECTORY, load_prepared_data
from model_support.features import prepare_feature_views
from model_support.bundle import save_bundle
from model_support.training import train_experiment
from model_support.results import (
    create_run_directory, save_model_artifacts, save_run_configuration, save_training_results
)

# ================================================================================================
# 1. Best tested configuration: scaled residuals with temperature and consumption history
# ================================================================================================

EPOCHS = 50
BATCH_SIZE = 128
SEED = 42
PATIENCE = 10
LEARNING_RATE = 0.001

MODEL_NAME = "combined_model"
MODEL_SETTINGS = {
    "view": "temperature_and_consumption_history", "target": "scaled_residual",
    "hidden_units": [128, 64], "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE, "regularization": 0.0, "initializer": "glorot_uniform"
}

# ================================================================================================
# 2. Shared network definition
# ================================================================================================

def build_model(n_features, hidden_units=(128, 64), learning_rate=LEARNING_RATE,
                regularization=0.0, initializer="glorot_uniform", include_mse=False):

    model = keras.Sequential([
        layers.Input(shape=(n_features,)),
        *[layers.Dense(
            units, activation="relu", kernel_initializer=initializer,
            kernel_regularizer=keras.regularizers.L2(regularization) if regularization else None
        ) for units in hidden_units],
        layers.Dense(1)
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse", metrics=["mae", "mse"] if include_mse else ["mae"]
    )
    return model

# ================================================================================================
# 3. Train the promoted model, optionally averaging several seeded models
# ================================================================================================

def train_combined_model(epochs=EPOCHS, batch_size=BATCH_SIZE, seeds=(SEED,),
                         results_dir=MODELS_DIRECTORY, verbose=2, early_stopping=True):

    seeds = list(seeds)
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        raise ValueError("Seeds must be unique integers between 0 and 2**32 - 1.")

    prepared = load_prepared_data()
    views, feature_metadata = prepare_feature_views(prepared)
    settings = {**MODEL_SETTINGS, "batch_size": batch_size}
    view = views[settings["view"]]
    output_directory = create_run_directory(results_dir)

    save_run_configuration(
        output_directory, prepared, {MODEL_NAME: view["columns"]}, seeds,
        epochs, batch_size, PATIENCE if early_stopping else None, LEARNING_RATE,
        source_files=[PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv"],
        extra_configuration={
            "experiment_settings": {MODEL_NAME: settings},
            "input_feature_columns": view["columns"],
            "feature_preprocessing_file": "feature_preprocessing.pkl",
            "saved_model_output_units": "MW",
            "early_stopping_enabled": early_stopping,
            "early_stopping_monitor": "val_mse" if early_stopping else None,
            "saved_weight_selection": "best_validation_epoch" if early_stopping else "final_epoch",
            "history_units": "loss/mse/mae use scaled-residual units; *_MW and *_MW2 use consumption units."
        }
    )
    joblib.dump(feature_metadata, output_directory / "feature_preprocessing.pkl")
    predictions = pd.DataFrame({
        "actual_MW": prepared["y_val"]
    }, index=pd.to_datetime(prepared["val_timestamps"], utc=True))
    predictions.index.name = "Time"
    results, model_names, transformations = [], [], {}

    print("Training scaled residuals with weather, calendar, temperature history, and consumption history.")
    print("Input features:", len(view["columns"]))
    print("Training observations:", len(prepared["y_train"]))
    print("Validation observations:", len(prepared["y_val"]))
    print("Evaluation uses observed weather on a separate validation period.")
    print("Saving models to:", output_directory)

    for seed in seeds:
        name = f"{MODEL_NAME}_seed{seed}"
        model, history, predicted, metrics, transformation = train_experiment(
            view, prepared, settings, feature_metadata, seed, epochs,
            output_directory / f"{name}_history.csv", verbose=verbose,
            model_builder=build_model, patience=PATIENCE, early_stopping=early_stopping
        )
        save_model_artifacts(output_directory, name, model, history)
        model_names.append(name)
        predictions[name] = predicted
        results.append({"experiment": MODEL_NAME, **metrics})
        transformations[name] = transformation
        pd.DataFrame(results).to_csv(output_directory / "metrics.csv", index=False)
        predictions.to_csv(output_directory / "validation_predictions.csv")
        (output_directory / "target_transformations.json").write_text(
            json.dumps(transformations, indent=4), encoding="utf-8"
        )
        print(f"Seed {seed}: validation MAE {metrics['mae_MW']:.2f} MW")

    metrics = save_training_results(output_directory, predictions, results, model_names, MODEL_NAME)
    save_bundle(output_directory, model_names, view["columns"], {
        "training_run": output_directory.name, "early_stopping_enabled": early_stopping,
        "saved_weight_selection": "best_validation_epoch" if early_stopping else "final_epoch"
    })
    print(f"\nValidation MAE: {metrics['mae_MW']:.2f} MW")
    print(f"Validation RMSE: {metrics['rmse_MW']:.2f} MW")
    print("Training outputs saved successfully:", output_directory)
    return output_directory


def main(argv=None):

    import sys
    from main import main as run
    return run(["--train", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
