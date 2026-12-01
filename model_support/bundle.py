#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import json
from pathlib import Path

import joblib

from model_support.data import MODELS_DIRECTORY

DEFAULT_MODEL_DIRECTORY = MODELS_DIRECTORY / "frozen_combined"
BUNDLE_FILE = "frozen_model.json"

# ================================================================================================
# Preserve the exact model members, input order, and preprocessing used for inference
# ================================================================================================

def save_bundle(directory, model_names, columns, extra=None):

    directory = Path(directory)
    files = [f"{name}.keras" for name in model_names] + ["preprocessing_objects.pkl", "feature_preprocessing.pkl"]
    configuration = {
        "schema_version": 1, "model_files": files[:-2], "input_feature_columns": list(columns),
        "output_units": "MW", "interval_minutes": 15, "consumption_history_hours": 336,
        "weather_history_hours": 72, "maximum_forecast_hours": 24,
        "feature_view": "temperature_and_consumption_history",
        "file_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in files},
        **(extra or {})
    }
    (directory / BUNDLE_FILE).write_text(json.dumps(configuration, indent=4), encoding="utf-8")
    return configuration


def load_bundle(directory):

    directory = Path(directory)
    configuration = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    if configuration.get("schema_version") != 1 or configuration.get("feature_view") != "temperature_and_consumption_history":
        raise ValueError("Unsupported frozen model bundle.")
    if not configuration.get("model_files") or not configuration.get("input_feature_columns"):
        raise ValueError("Frozen bundle has no models or input schema.")
    for name in [*configuration["model_files"], "preprocessing_objects.pkl", "feature_preprocessing.pkl"]:
        path = (directory / name).resolve()
        if path.parent != directory.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != configuration["file_sha256"][name]:
            raise ValueError(f"Frozen model artifact is missing or changed: {name}")
    return configuration, joblib.load(directory / "preprocessing_objects.pkl"), joblib.load(directory / "feature_preprocessing.pkl")
