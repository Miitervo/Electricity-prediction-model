#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler

from model_support.data import (
    PROCESSED_DATA_DIRECTORY, PREPARED_DATA_FILE, PREPROCESSING_FILE
)

# ================================================================================================
# Global parameter
# ================================================================================================

DATA_FILE = PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv"

# Training: 2.5 years
TRAIN_END = "2026-04-01 00:00"

# Dataset is in UTC, but split dates are defined in Finnish local time.
LOCAL_TIMEZONE = "Europe/Helsinki"

TARGET = "electricity_MW"

# Historical measurements relative to each target timestamp, in elapsed UTC hours.
# This comparison uses observed weather, not archived weather forecasts.
CONSUMPTION_LAGS_HOURS = [24, 168]

def prepare_data(training_cutoff=TRAIN_END):

    # ================================================================================================
    # 1. Load dataset
    # ================================================================================================

    data = pd.read_csv(
        DATA_FILE,
        sep=",",
        engine="python"
    )

    # Set timestamp column as index
    data = data.rename(columns={"Unnamed: 0": "Time"})

    data["Time"] = pd.to_datetime(
        data["Time"],
        utc=True
    )

    data = data.set_index("Time")

    data = data.sort_index()

    # Check duplicate timestamps
    if data.index.has_duplicates:
        raise ValueError("Duplicate timestamps detected!")

    print("Original dataset shape:", data.shape)
    print(data.head())

    # ================================================================================================
    # 2. Identify weather columns and ensure numerical data
    # ================================================================================================

    weather_columns = [
        col for col in data.columns
        if col != TARGET
    ]

    # Convert electricity consumption to numeric
    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce"
    )

    # Convert all weather columns to numeric
    for col in weather_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    print("\nData types after conversion:")
    print(data.dtypes.value_counts())

    # Check whether any unexpected values were converted to NaN
    print("\nMissing values after numerical conversion:")
    print(data.isna().sum().sort_values(ascending=False).head(10))

    # ================================================================================================
    # 3. Create historical electricity consumption features
    # ================================================================================================

    history_columns = []

    for hours in CONSUMPTION_LAGS_HOURS:

        column = f"consumption_lag_{hours}h"
        history_columns.append(column)

        # Match exact timestamps before removing rows with missing observations.
        # A shift by row count would give incorrect lags when timestamps are missing.
        previous_timestamps = data.index - pd.Timedelta(hours=hours)
        data[column] = data[TARGET].reindex(previous_timestamps).to_numpy()

    print("\nHistorical consumption features:", history_columns)

    # ================================================================================================
    # 4. Remove observations with missing target, weather, or consumption history
    # ================================================================================================

    # Remove missing electricity observations
    missing_target = data[TARGET].isna().sum()

    data = data.dropna(subset=[TARGET])

    print("Removed observations with missing electricity:", missing_target)

    # Remove observations where all weather stations are missing
    all_weather_missing = data[weather_columns].isna().all(axis=1)

    print(
        "Observations with all weather stations missing:",
        all_weather_missing.sum()
    )

    data = data.loc[~all_weather_missing].copy()

    # Use the same complete history for every model and both historical baselines.
    # Missing historical consumption is not replaced with invented measurements.
    missing_history = data[history_columns].isna().any(axis=1)
    print("Observations with missing consumption history:", missing_history.sum())
    data = data.loc[~missing_history].copy()

    print("Dataset shape after removing missing observations:", data.shape)

    # ================================================================================================
    # 5. Create time-related features (weekday, daytime, weekend indicator)
    # ================================================================================================

    # Convert UTC timestamps to Finnish local time
    local_time = data.index.tz_convert(LOCAL_TIMEZONE)

    # Hour of day, including minutes
    hour = (
        local_time.hour
        + local_time.minute / 60
    )

    # Day of week: Monday = 0, Sunday = 6
    day_of_week = local_time.dayofweek

    # Day of year
    day_of_year = local_time.dayofyear

    # Cyclical encoding of hour of day
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Cyclical encoding of day of week
    data["weekday_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    data["weekday_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    # Cyclical encoding of day of year
    # 366 is used to accommodate leap years
    data["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 366)
    data["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 366)

    # Weekend indicator
    data["is_weekend"] = (day_of_week >= 5).astype(int)

    calendar_columns = [
        "hour_sin", "hour_cos",
        "weekday_sin", "weekday_cos",
        "day_of_year_sin", "day_of_year_cos",
        "is_weekend"
    ]

    # ================================================================================================
    # 6. Separate input features and target
    # ================================================================================================

    feature_columns = [
        col for col in data.columns
        if col != TARGET
    ]

    X = data[feature_columns].copy()
    y = data[TARGET].copy()

    print("Number of input features:", len(feature_columns))

    # ================================================================================================
    # 7. Split training and validation data chronologically
    # ================================================================================================

    train_end = pd.Timestamp(
        training_cutoff,
        tz=LOCAL_TIMEZONE
    ).tz_convert("UTC")

    train_mask = X.index < train_end
    val_mask = X.index >= train_end

    X_train = X.loc[train_mask].copy()
    X_val = X.loc[val_mask].copy()

    y_train = y.loc[train_mask].copy()
    y_val = y.loc[val_mask].copy()

    print("\nTraining period:")
    print("Start:", X_train.index.min())
    print("End:", X_train.index.max())

    print("\nValidation period:")
    print("Start:", X_val.index.min())
    print("End:", X_val.index.max())

    print("\nTraining observations:", len(X_train))
    print("Validation observations:", len(X_val))

    if X_train.empty or X_val.empty:
        raise ValueError("Training and validation periods must both contain observations!")

    # ================================================================================================
    # 8. Handle remaining missing weather values
    # ================================================================================================

    # Check that all input features are numerical
    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X_train.dtypes
    ):
        raise TypeError("Non-numerical features detected!")

    # Calculate medians using ONLY training data
    training_medians = X_train.median()

    # Exclude features that cannot be imputed from training observations.
    # Make this decision using training data only, and keep both splits identical.
    missing_features = training_medians.index[training_medians.isna()].tolist()

    if missing_features:
        print("\nDropping features with no valid training observations:")
        for column in missing_features:
            print(column)

        X_train = X_train.drop(columns=missing_features)
        X_val = X_val.drop(columns=missing_features)
        training_medians = training_medians.drop(index=missing_features)

    feature_columns = X_train.columns.tolist()
    weather_columns = [col for col in weather_columns if col in feature_columns]

    if not weather_columns:
        raise ValueError("No weather features contain valid training observations!")

    print("Number of usable input features:", len(feature_columns))

    # Apply the training medians to both datasets
    X_train = X_train.fillna(training_medians)
    X_val = X_val.fillna(training_medians)

    print("\nRemaining missing values:")
    print("Training:", X_train.isna().sum().sum())
    print("Validation:", X_val.isna().sum().sum())

    # ================================================================================================
    # 9. Standardize input features
    # ================================================================================================

    scaler = StandardScaler()

    # Fit scaler ONLY on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply the same transformation to validation data
    X_val_scaled = scaler.transform(X_val)

    # Convert target to NumPy arrays
    y_train = y_train.to_numpy(dtype=np.float32)
    y_val = y_val.to_numpy(dtype=np.float32)

    # Convert inputs to NumPy arrays
    X_train = X_train_scaled.astype(np.float32)
    X_val = X_val_scaled.astype(np.float32)

    # ================================================================================================
    # 10. Final verification
    # ================================================================================================

    print("\n================================================")
    print("FINAL DATASET")
    print("================================================")

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("X_val shape:", X_val.shape)
    print("y_val shape:", y_val.shape)

    print("\nTraining feature means (first 10):")
    print(np.mean(X_train, axis=0)[:10])

    print("\nTraining feature standard deviations (first 10):")
    print(np.std(X_train, axis=0)[:10])

    print("\nNaN values:")
    print("X_train:", np.isnan(X_train).sum())
    print("X_val:", np.isnan(X_val).sum())
    print("y_train:", np.isnan(y_train).sum())
    print("y_val:", np.isnan(y_val).sum())

    for name, values in [
        ("X_train", X_train), ("X_val", X_val),
        ("y_train", y_train), ("y_val", y_val)
    ]:
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values detected in {name}!")

    # ================================================================================================
    # 11. Save prepared datasets and preprocessing objects
    # ================================================================================================

    PROCESSED_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        PREPARED_DATA_FILE,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        schema_version=np.array(2),
        target_name=np.array(TARGET),
        weather_data_kind=np.array("observations"),
        feature_columns=np.array(feature_columns, dtype=str),
        weather_columns=np.array(weather_columns, dtype=str),
        calendar_columns=np.array(calendar_columns, dtype=str),
        history_columns=np.array(history_columns, dtype=str),
        consumption_lags_hours=np.array(CONSUMPTION_LAGS_HOURS),
        train_end_utc=np.array(train_end.isoformat()),
        train_timestamps=X.index[train_mask].astype(str).to_numpy(dtype=str),
        val_timestamps=X.index[val_mask].astype(str).to_numpy(dtype=str),
        baseline_day_val=X.loc[val_mask, "consumption_lag_24h"].to_numpy(dtype=np.float32),
        baseline_week_val=X.loc[val_mask, "consumption_lag_168h"].to_numpy(dtype=np.float32)
    )

    # Save scaler and imputation values for later use
    joblib.dump(
        {
            "scaler": scaler,
            "training_medians": training_medians,
            "feature_columns": feature_columns,
            "weather_columns": weather_columns,
            "calendar_columns": calendar_columns,
            "history_columns": history_columns,
            "missing_features": missing_features,
            "consumption_lags_hours": CONSUMPTION_LAGS_HOURS,
            "train_end_utc": train_end.isoformat(),
            "weather_data_kind": "observations",
            "schema_version": 2
        },
        PREPROCESSING_FILE
    )

    print("\nPrepared datasets saved successfully!")




if __name__ == "__main__":
    prepare_data()
