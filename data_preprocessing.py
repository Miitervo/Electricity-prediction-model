#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler

# ================================================================================================
# Global parameter
# ================================================================================================

DATA_FILE = "electricity_and_weather.csv"

# Training: 2.5 years
TRAIN_END = "2026-04-01 00:00"

# Dataset is in UTC, but split dates are defined in Finnish local time.
LOCAL_TIMEZONE = "Europe/Helsinki"

TARGET = "electricity_MW"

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
# 3. Remove observations with missing target or no weather data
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

print("Dataset shape after removing missing observations:", data.shape)

# ================================================================================================
# 4. Create time-related features (weekday, daytime, weekend indicator)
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

# ================================================================================================
# 5. Separate input features and target
# ================================================================================================

feature_columns = [
    col for col in data.columns
    if col != TARGET
]

X = data[feature_columns].copy()
y = data[TARGET].copy()

print("Number of input features:", len(feature_columns))

# ================================================================================================
# 6. Split training and validation data chronologically
# ================================================================================================

train_end = pd.Timestamp(
    TRAIN_END,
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

# ================================================================================================
# 7. Handle remaining missing weather values
# ================================================================================================

# Check that all input features are numerical
if not all(
    pd.api.types.is_numeric_dtype(dtype)
    for dtype in X_train.dtypes
):
    raise TypeError("Non-numerical features detected!")

training_medians = X_train.median()

# Calculate medians using ONLY training data
training_medians = X_train.median()

# Check that no feature is entirely missing in training data
if training_medians.isna().any():
    raise ValueError(
        "Some features contain no valid training observations!"
    )

# Apply the training medians to both datasets
X_train = X_train.fillna(training_medians)
X_val = X_val.fillna(training_medians)

print("\nRemaining missing values:")
print("Training:", X_train.isna().sum().sum())
print("Validation:", X_val.isna().sum().sum())

# ================================================================================================
# 8. Standardize input features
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
# 9. Final verification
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

# ================================================================================================
# 10. Save prepared datasets and preprocessing objects
# ================================================================================================

np.savez_compressed(
    "prepared_data.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    feature_columns=np.array(feature_columns),
    train_timestamps=X.index[train_mask].astype(str).to_numpy(),
    val_timestamps=X.index[val_mask].astype(str).to_numpy()
)

# Save scaler and imputation values for later use
import joblib

joblib.dump(
    {
        "scaler": scaler,
        "training_medians": training_medians,
        "feature_columns": feature_columns
    },
    "preprocessing_objects.pkl"
)

print("\nPrepared datasets saved successfully!")


