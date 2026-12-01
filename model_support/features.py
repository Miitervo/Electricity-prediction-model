#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from model_support.data import (
    PREPROCESSING_FILE, PROCESSED_DATA_DIRECTORY, get_experiments, select_inputs
)

# ================================================================================================
# Create historical features on the full timeline, before selecting model rows
# ================================================================================================

def temperature_history(temperature):

    result = {}
    for column in temperature.columns:
        values = temperature[column]
        result[f"{column}_lag_24h"] = values.reindex(
            temperature.index - pd.Timedelta(hours=24)
        ).to_numpy()
        # Windows exclude the current timestamp and require 75% measurement coverage.
        result[f"{column}_mean_24h"] = values.rolling("24h", closed="left", min_periods=72).mean()
        result[f"{column}_mean_72h"] = values.rolling("72h", closed="left", min_periods=216).mean()
    return pd.DataFrame(result, index=temperature.index)


def consumption_history(consumption):

    result = {}
    for hours in [48, 72, 336]:
        result[f"consumption_lag_{hours}h"] = consumption.reindex(
            consumption.index - pd.Timedelta(hours=hours)
        ).to_numpy()
    # These windows end 24 hours before the target, excluding that endpoint.
    for hours in [24, 168]:
        means = consumption.rolling(
            f"{hours}h", closed="left", min_periods=hours * 3
        ).mean()
        result[f"consumption_mean_{hours}h_before_previous_day"] = means.reindex(
            consumption.index - pd.Timedelta(hours=24)
        ).to_numpy()
    return pd.DataFrame(result, index=consumption.index)

# ================================================================================================
# Fit added-feature imputation and scaling on training rows only
# ================================================================================================

def prepare_extra_features(features, train_time, val_time):

    train = features.reindex(train_time).copy()
    val = features.reindex(val_time).copy()
    medians = train.median()
    if medians.isna().any():
        raise ValueError("An experimental feature contains no valid training observations!")

    scaler = StandardScaler()
    train_values = scaler.fit_transform(train.fillna(medians)).astype(np.float32)
    val_values = scaler.transform(val.fillna(medians)).astype(np.float32)
    if not np.isfinite(train_values).all() or not np.isfinite(val_values).all():
        raise ValueError("Experimental inputs must be finite!")

    return train_values, val_values, {
        "feature_columns": features.columns.tolist(),
        "training_medians": medians,
        "scaler": scaler,
        "training_missing_percent": (train.isna().mean() * 100).to_dict(),
        "validation_missing_percent": (val.isna().mean() * 100).to_dict()
    }

# ================================================================================================
# Build input views while retaining exactly the original training and validation rows
# ================================================================================================

def prepare_feature_views(prepared):

    raw = pd.read_csv(
        PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv",
        index_col=0, low_memory=False
    )
    raw.index = pd.to_datetime(raw.index, utc=True)
    raw = raw.apply(pd.to_numeric, errors="coerce").sort_index()
    if raw.index.has_duplicates or raw.index.hasnans:
        raise ValueError("Raw timestamps must be valid and unique!")

    train_time = pd.to_datetime(prepared["train_timestamps"], utc=True)
    val_time = pd.to_datetime(prepared["val_timestamps"], utc=True)
    for split, timestamps in [("train", train_time), ("val", val_time)]:
        np.testing.assert_array_equal(
            raw["electricity_MW"].reindex(timestamps).to_numpy(dtype=np.float32),
            prepared[f"y_{split}"]
        )

    base_columns = get_experiments(prepared)["history_weather_calendar"]
    base_train, base_val = select_inputs(prepared, base_columns)
    weather = prepared["weather_columns"].tolist()
    temperature_columns = [column for column in weather if column.endswith("_temperature")]
    added = {
        "temperature": temperature_history(raw[temperature_columns]),
        "consumption": consumption_history(raw["electricity_MW"]),
        "station_average": pd.DataFrame({
            f"station_mean_{variable}": raw[[
                column for column in weather if column.endswith(f"_{variable}")
            ]].mean(axis=1)
            for variable in ["temperature", "wind", "humidity"]
        }, index=raw.index)
    }

    extensions = {}
    metadata = {}
    for name, features in added.items():
        train, val, information = prepare_extra_features(features, train_time, val_time)
        extensions[name] = (train, val)
        metadata[name] = information

    views = {"base": {"train": base_train, "val": base_val, "columns": base_columns}}
    no_weather = [column for column in base_columns if column not in weather]
    reduced_train, reduced_val = select_inputs(prepared, no_weather)

    for name, families, averaged in [
        ("temperature_history", ["temperature"], False),
        ("consumption_history", ["consumption"], False),
        ("temperature_and_consumption_history", ["temperature", "consumption"], False),
        ("station_average", ["station_average"], True),
        ("station_average_temperature_history", ["station_average", "temperature"], True)
    ]:
        views[name] = {
            "train": np.column_stack([
                reduced_train if averaged else base_train,
                *[extensions[family][0] for family in families]
            ]),
            "val": np.column_stack([
                reduced_val if averaged else base_val,
                *[extensions[family][1] for family in families]
            ]),
            "columns": (no_weather if averaged else base_columns) + [
                column for family in families for column in metadata[family]["feature_columns"]
            ]
        }

    original = joblib.load(PREPROCESSING_FILE)
    lag_index = original["feature_columns"].index("consumption_lag_24h")
    metadata["baseline_feature_mean"] = float(original["scaler"].mean_[lag_index])
    metadata["baseline_feature_scale"] = float(original["scaler"].scale_[lag_index])
    return views, metadata
