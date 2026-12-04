#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# Save plots without opening a window for each training run.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_support.data import (
    LOCAL_TIMEZONE, PREPARED_DATA_FILE, PREPROCESSING_FILE, PROJECT_DIRECTORY
)

# ================================================================================================
# Calculate prediction errors in the original consumption units
# ================================================================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)

    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite and match the validation targets!")

    error = predicted - actual
    target_variation = np.sum((actual - actual.mean()) ** 2)

    return {
        "mae_MW": float(np.mean(np.abs(error))),
        "rmse_MW": float(np.sqrt(np.mean(error ** 2))),
        "bias_MW": float(np.mean(error)),
        "r2": float(1 - np.sum(error ** 2) / target_variation) if target_variation > 0 else np.nan
    }

# ================================================================================================
# Preserve the configuration and preprocessing objects for each training run
# ================================================================================================

def create_run_directory(directory):

    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_directory = Path(directory) / run_name
    output_directory.mkdir(parents=True, exist_ok=False)
    return output_directory


def save_run_configuration(output_directory, prepared, experiments, seeds, epochs,
                           batch_size, patience, learning_rate, source_files=(),
                           extra_configuration=None):

    shutil.copy2(PREPROCESSING_FILE, output_directory / PREPROCESSING_FILE.name)
    train_time = pd.to_datetime(prepared["train_timestamps"], utc=True)
    val_time = pd.to_datetime(prepared["val_timestamps"], utc=True)
    files = [
        PREPARED_DATA_FILE, PREPROCESSING_FILE,
        PROJECT_DIRECTORY / "data_preprocessing.py",
        PROJECT_DIRECTORY / "neural_network_prototype.py",
        *sorted(Path(__file__).parent.glob("*.py")),
        *[Path(path) for path in source_files]
    ]

    configuration = {
        "epochs": epochs,
        "batch_size": batch_size,
        "seeds": seeds,
        "patience": patience,
        "learning_rate": learning_rate,
        "hidden_units": [128, 64],
        "target": prepared["target_name"].item(),
        "weather_data_kind": prepared["weather_data_kind"].item(),
        "prepared_consumption_lags_hours": prepared["consumption_lags_hours"].tolist(),
        "consumption_lags_hours": sorted({
            int(column.removeprefix("consumption_lag_").removesuffix("h"))
            for columns in experiments.values() for column in columns
            if column.startswith("consumption_lag_") and column.endswith("h")
        }),
        "train_end_utc": prepared["train_end_utc"].item(),
        "training_period": [train_time.min().isoformat(), train_time.max().isoformat()],
        "validation_period": [val_time.min().isoformat(), val_time.max().isoformat()],
        "training_observations": len(prepared["y_train"]),
        "validation_observations": len(prepared["y_val"]),
        "local_timezone": LOCAL_TIMEZONE,
        "feature_columns": prepared["feature_columns"].tolist(),
        "experiments": experiments,
        "versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "keras", "torch"]},
        "file_sha256": {
            path.resolve().relative_to(PROJECT_DIRECTORY).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
        "evaluation": "Retrospective validation using observed weather; no independent test set.",
        "availability": "Real forecasts require weather forecasts and consumption measurements published before the issue time."
    }

    if extra_configuration:
        configuration.update(extra_configuration)

    with (output_directory / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=4, ensure_ascii=False)

# ================================================================================================
# Save the trained model and its learning curve
# ================================================================================================

def save_model_artifacts(output_directory, name, model, history):

    model.save(output_directory / f"{name}.keras")
    plt.figure(figsize=(12, 5))
    epochs = np.arange(1, len(history.history["loss"]) + 1)
    train_key = "mse_MW2" if "mse_MW2" in history.history else "loss"
    val_key = "val_mse_MW2" if "val_mse_MW2" in history.history else "val_loss"
    plt.plot(epochs, history.history[train_key], label="Training MSE")
    plt.plot(epochs, history.history[val_key], label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (MW²)")
    plt.title(name.replace("_", " "))
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(output_directory / f"{name}_loss.png")
    plt.close()

# ================================================================================================
# Save errors by local calendar period and plot the first validation week
# ================================================================================================

def save_prediction_reports(output_directory, predictions, example_columns, example_labels=None):

    local_time = predictions.index.tz_convert(LOCAL_TIMEZONE)
    periods = {
        "month": local_time.strftime("%Y-%m"),
        "weekday": local_time.dayofweek,
        "hour": local_time.hour
    }
    period_results = []

    for name in predictions.columns.drop("actual_MW"):
        error = predictions[name].to_numpy(dtype=np.float64) - predictions["actual_MW"].to_numpy(dtype=np.float64)

        for period_type, labels in periods.items():
            errors = pd.DataFrame({
                "period": np.asarray(labels, dtype=str),
                "absolute_error": np.abs(error),
                "squared_error": error ** 2,
                "error": error
            })
            grouped = errors.groupby("period").agg(
                observations=("error", "size"),
                mae_MW=("absolute_error", "mean"),
                mse=("squared_error", "mean"),
                bias_MW=("error", "mean")
            ).reset_index()
            grouped["rmse_MW"] = np.sqrt(grouped.pop("mse"))
            grouped.insert(0, "period_type", period_type)
            grouped.insert(0, "prediction", name)
            period_results.append(grouped)

    pd.concat(period_results, ignore_index=True).to_csv(output_directory / "errors_by_period.csv", index=False)

    week_end = predictions.index.min() + pd.Timedelta(days=7)
    week = predictions.loc[predictions.index < week_end].copy()
    week.index = week.index.tz_convert(LOCAL_TIMEZONE)
    week[example_columns].rename(columns=example_labels or {}).plot(figsize=(14, 5), linewidth=1)
    plt.ylabel("Electricity consumption (MW)")
    plt.xlabel("Time (Europe/Helsinki)")
    plt.title("First validation week: actual and predicted consumption")
    plt.grid()
    plt.tight_layout()
    plt.savefig(output_directory / "prediction_example.png")
    plt.close()

# ================================================================================================
# Save normal training results and an optional equal-weight seed ensemble
# ================================================================================================

def save_training_results(output_directory, predictions, results, model_names, experiment):

    example_columns = ["actual_MW", model_names[0]]
    final_metrics = results[0]
    ensembles = {}
    if len(model_names) > 1:
        name = f"{experiment}_ensemble"
        predictions[name] = predictions[model_names].to_numpy(dtype=np.float64).mean(axis=1)
        final_metrics = calculate_metrics(predictions["actual_MW"].to_numpy(), predictions[name].to_numpy())
        results.append({"experiment": name, "seed": None, **final_metrics})
        ensembles[name] = {"members": model_names, "weight_per_member": 1 / len(model_names)}
        example_columns.append(name)

    pd.DataFrame(results).to_csv(output_directory / "metrics.csv", index=False)
    predictions.to_csv(output_directory / "validation_predictions.csv")
    (output_directory / "ensembles.json").write_text(
        json.dumps(ensembles, indent=4), encoding="utf-8"
    )
    save_prediction_reports(output_directory, predictions, example_columns)
    return final_metrics
