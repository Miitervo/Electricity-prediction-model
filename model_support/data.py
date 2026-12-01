#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd

# ================================================================================================
# Project paths and data settings
# ================================================================================================

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
TRAINING_DATA_DIRECTORY = PROJECT_DIRECTORY / "training_data"
PREDICTION_DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
PROCESSED_DATA_DIRECTORY = TRAINING_DATA_DIRECTORY / "processed_data"
PREPARED_DATA_FILE = PROCESSED_DATA_DIRECTORY / "prepared_data.npz"
PREPROCESSING_FILE = PROCESSED_DATA_DIRECTORY / "preprocessing_objects.pkl"
MODELS_DIRECTORY = PROJECT_DIRECTORY / "models"
PREDICTIONS_DIRECTORY = PROJECT_DIRECTORY / "predictions"
LOCAL_TIMEZONE = "Europe/Helsinki"

# ================================================================================================
# Load prepared arrays and verify the feature schema
# ================================================================================================

def load_prepared_data():

    required_keys = {
        "schema_version", "X_train", "y_train", "X_val", "y_val",
        "feature_columns", "weather_columns", "calendar_columns", "history_columns",
        "train_timestamps", "val_timestamps", "baseline_day_val", "baseline_week_val",
        "target_name", "weather_data_kind", "consumption_lags_hours", "train_end_utc"
    }

    if not PREPARED_DATA_FILE.is_file() or not PREPROCESSING_FILE.is_file():
        raise FileNotFoundError("Prepared training data is missing. Run python main.py --train first.")

    with np.load(PREPARED_DATA_FILE, allow_pickle=False) as archive:
        if not required_keys.issubset(archive.files):
            raise ValueError("Prepared data is outdated. Run data_preprocessing.py again.")
        prepared = {key: archive[key] for key in required_keys}

    if prepared["schema_version"].item() != 2:
        raise ValueError("Unsupported prepared data format. Run data_preprocessing.py again.")

    feature_columns = prepared["feature_columns"].tolist()
    grouped_columns = sum(get_feature_groups(prepared).values(), [])
    if len(feature_columns) != len(set(feature_columns)) or sorted(grouped_columns) != sorted(feature_columns):
        raise ValueError("Prepared feature groups must contain every feature exactly once!")

    timestamps = {}
    for split in ["train", "val"]:
        target = prepared[f"y_{split}"]
        inputs = prepared[f"X_{split}"]
        timestamps[split] = pd.to_datetime(prepared[f"{split}_timestamps"], utc=True)

        if target.ndim != 1 or len(target) == 0:
            raise ValueError("Training and validation targets must be nonempty one-dimensional arrays!")
        if inputs.shape != (len(target), len(feature_columns)):
            raise ValueError("Prepared feature and target dimensions do not match!")
        if len(timestamps[split]) != len(target):
            raise ValueError("Prepared timestamps and targets do not match!")
        if timestamps[split].hasnans or timestamps[split].has_duplicates or not timestamps[split].is_monotonic_increasing:
            raise ValueError("Prepared timestamps must be valid, unique, and chronological!")
        if not np.isfinite(inputs).all() or not np.isfinite(target).all():
            raise ValueError("Prepared data contains non-finite observations!")

    if timestamps["train"].max() >= timestamps["val"].min():
        raise ValueError("Training and validation periods overlap!")

    for key in ["baseline_day_val", "baseline_week_val"]:
        if prepared[key].shape != prepared["y_val"].shape or not np.isfinite(prepared[key]).all():
            raise ValueError("Historical baselines must be finite and match validation targets!")

    return prepared

# ================================================================================================
# Select input features for normal training or comparison experiments
# ================================================================================================

def get_feature_groups(prepared):

    weather = prepared["weather_columns"].tolist()
    calendar = prepared["calendar_columns"].tolist()
    history = prepared["history_columns"].tolist()

    if not weather or not calendar or not history:
        raise ValueError("Weather, calendar, and consumption-history feature groups must be nonempty!")

    return {"weather": weather, "calendar": calendar, "history": history}


def get_experiments(prepared):

    groups = get_feature_groups(prepared)
    weather, calendar, history = groups["weather"], groups["calendar"], groups["history"]
    return {
        "weather_calendar": weather + calendar,
        "history_calendar": history + calendar,
        "history_weather_calendar": history + weather + calendar
    }


def select_inputs(prepared, selected_columns):

    feature_columns = prepared["feature_columns"].tolist()
    indices = [feature_columns.index(column) for column in selected_columns]
    return prepared["X_train"][:, indices], prepared["X_val"][:, indices]
