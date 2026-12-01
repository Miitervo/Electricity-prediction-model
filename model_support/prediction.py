#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

os.environ["KERAS_BACKEND"] = "torch"

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_support.bundle import load_bundle
from model_support.features import temperature_history, consumption_history
from model_support.inputs import read_electricity, read_weather, merge_frames, align_weather, associate_forecast_stations
from model_support.results import create_run_directory, calculate_metrics, plt

# ================================================================================================
# Reconstruct the frozen model's features without fitting any preprocessing statistics
# ================================================================================================

def calendar_features(index):

    local = index.tz_convert("Europe/Helsinki")
    hour = local.hour + local.minute / 60
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "weekday_sin": np.sin(2 * np.pi * local.dayofweek / 7), "weekday_cos": np.cos(2 * np.pi * local.dayofweek / 7),
        "day_of_year_sin": np.sin(2 * np.pi * local.dayofyear / 366), "day_of_year_cos": np.cos(2 * np.pi * local.dayofyear / 366),
        "is_weekend": (local.dayofweek >= 5).astype(int)
    }, index=index)


def build_frozen_inputs(raw, index, configuration, base, extra, forecast_start=None):

    raw = raw.copy().sort_index()
    if raw.index.has_duplicates or raw.index.hasnans:
        raise ValueError("Prediction source timestamps must be valid and unique.")
    if forecast_start is not None:
        raw.loc[raw.index >= forecast_start, "electricity_MW"] = np.nan
    weather = base["weather_columns"]
    missing_columns = set(weather) - set(raw)
    if missing_columns:
        raise ValueError("Missing weather columns: " + ", ".join(sorted(missing_columns)))
    current = raw[weather].reindex(index)
    if current.isna().all(axis=1).any():
        raise ValueError("Prediction weather is missing at one or more requested timestamps.")
    temperature_columns = [c for c in weather if c.endswith("_temperature")]
    history = raw[temperature_columns].loc[(raw.index >= index.min() - pd.Timedelta(hours=72)) & (raw.index < index.min())]
    insufficient = history.count().loc[lambda values: values < 216].index.tolist()
    if insufficient:
        raise ValueError("Provide 72 hours of weather history (at least 75% coverage) for: " + ", ".join(insufficient))
    frame = pd.concat([raw[weather], calendar_features(raw.index)], axis=1)
    for hours in [24, 168]:
        frame[f"consumption_lag_{hours}h"] = raw.electricity_MW.reindex(raw.index - pd.Timedelta(hours=hours)).to_numpy()
    added = {
        "temperature": temperature_history(raw[temperature_columns]),
        "consumption": consumption_history(raw.electricity_MW)
    }
    consumption = pd.concat([frame[["consumption_lag_24h", "consumption_lag_168h"]], added["consumption"]], axis=1).reindex(index)
    missing = consumption.isna()
    if missing.any().any():
        examples = [f"{column}: {missing.index[missing[column]][0].isoformat()}" for column in missing if missing[column].any()]
        raise ValueError("Missing consumption history. Supply the previous 14 days of 15-minute measurements. Missing features at target times: " + "; ".join(examples))
    transformed, imputed = [], {}
    for name, values, preprocessing in [("base", frame, base), *[(name, values, extra[name]) for name, values in added.items()]]:
        columns = preprocessing["feature_columns"]
        selected = values.reindex(index)[columns]
        imputed.update({column: int(count) for column, count in selected.isna().sum().items() if count})
        transformed.append(pd.DataFrame(
            preprocessing["scaler"].transform(selected.fillna(preprocessing["training_medians"])).astype(np.float32),
            columns=columns, index=index
        ))
    scaled = pd.concat(transformed, axis=1)
    inputs = scaled[configuration["input_feature_columns"]].to_numpy(dtype=np.float32)
    if not np.isfinite(inputs).all():
        raise ValueError("Frozen prediction inputs contain non-finite values.")
    return inputs, imputed

# ================================================================================================
# Merge new files with available training history, retaining exact timestamps across gaps
# ================================================================================================

def load_prediction_data(data_directory, history_directory, start, end, weather_kind, weather_columns=None, forecast_file=None):

    data_directory, history_directory = Path(data_directory), Path(history_directory)
    if weather_kind == "forecast" and end - start > pd.Timedelta(hours=24):
        raise ValueError("Forecast mode supports up to 24 hours per issue time. Use observations mode for rolling monthly evaluation.")
    new_electricity, new_electricity_files = read_electricity(data_directory / "electricity")
    new_weather, new_weather_files = read_weather(data_directory / "weather")
    forecast_files = []
    if weather_kind == "forecast":
        prediction_weather, forecast_files = read_weather(forecast_file if forecast_file is not None else data_directory / "forecast", issued_at=start)
        if prediction_weather.empty:
            raise ValueError("Add forecast CSVs to data/forecast/ (including the requested period).")
    else:
        prediction_weather = new_weather
        if prediction_weather.empty:
            raise ValueError("Add prediction observation CSVs to data/weather/ (including the requested period).")
    old_electricity, old_electricity_files = read_electricity(history_directory / "electricity")
    old_weather, old_weather_files = read_weather(history_directory / "weather")
    index = pd.date_range(start - pd.Timedelta(days=14), end, freq="15min", inclusive="left", name="Time")
    electricity = merge_frames([old_electricity, new_electricity]).reindex(index)
    if "electricity_MW" not in electricity:
        electricity["electricity_MW"] = np.nan
    observed_weather = merge_frames([old_weather, new_weather])
    if weather_kind == "forecast":
        reference_columns = observed_weather.columns if weather_columns is None else weather_columns
        if len(reference_columns):
            prediction_weather = associate_forecast_stations(prediction_weather, reference_columns)
        # Observations provide history; only forecast files provide target-period weather.
        history_index, prediction_index = index[index < start], index[index >= start]
        history_weather = align_weather(observed_weather.loc[observed_weather.index < start], history_index)
        target_weather = align_weather(prediction_weather, prediction_index)
        weather = pd.concat([history_weather, target_weather]).reindex(index)
    else:
        weather = align_weather(observed_weather, index)
    sources = [*old_electricity_files, *old_weather_files, *new_electricity_files, *new_weather_files, *forecast_files]
    return electricity.join(weather), sources, prediction_weather

# ================================================================================================
# Predict with fixed models and save optional comparisons against measured consumption
# ================================================================================================

def predict(args, start, end):

    import keras

    configuration, base, extra = load_bundle(args.model_dir)
    raw, sources, prediction_weather = load_prediction_data(args.data_dir, args.history_dir, start, end, args.weather_kind,
        base["weather_columns"], forecast_file=getattr(args, "fetched_forecast_file", None))
    index = pd.date_range(start, end, freq="15min", inclusive="left", name="Time")
    missing_columns = set(base["weather_columns"]) - set(prediction_weather)
    if missing_columns:
        raise ValueError("Prediction exports are missing model weather columns: " + ", ".join(sorted(missing_columns)))
    if args.weather_kind == "forecast":
        target_weather = align_weather(prediction_weather, index)
        missing = set(base["weather_columns"]) - set(target_weather)
        if missing:
            raise ValueError("Forecast input is missing model weather columns: " + ", ".join(sorted(missing)))
        if target_weather[base["weather_columns"]].isna().all(axis=1).any():
            raise ValueError("Forecast weather does not cover the full requested horizon.")
        unavailable = target_weather[base["weather_columns"]].columns[target_weather[base["weather_columns"]].isna().all()].tolist()
        if unavailable:
            raise ValueError("No forecast values in the requested period for: " + ", ".join(unavailable))
    inputs, imputed = build_frozen_inputs(raw, index, configuration, base, extra,
        forecast_start=start if args.weather_kind == "forecast" else None)
    output = create_run_directory(args.results_dir)
    processed = output / "processed_data"
    processed.mkdir()
    raw.to_csv(processed / "electricity_and_weather.csv")
    np.savez_compressed(processed / "prediction_inputs.npz", X=inputs,
        timestamps=index.astype(str).to_numpy(dtype=str), feature_columns=np.array(configuration["input_feature_columns"], dtype=str))
    predictions = pd.DataFrame({"actual_MW": raw.electricity_MW.reindex(index)}, index=index)
    member_names = []
    for filename in configuration["model_files"]:
        model = keras.models.load_model(Path(args.model_dir) / filename, compile=False)
        if model.input_shape[-1] != inputs.shape[1]:
            raise ValueError("Frozen model input dimensions do not match its saved feature schema.")
        name = Path(filename).stem
        predictions[name] = model.predict(inputs, batch_size=128, verbose=0).reshape(-1)
        member_names.append(name)
    predictions["predicted_MW"] = predictions[member_names].to_numpy(dtype=np.float64).mean(axis=1)
    for name, hours in [("previous_day", 24), ("previous_week", 168)]:
        predictions[name] = raw.electricity_MW.reindex(index - pd.Timedelta(hours=hours)).to_numpy()
    predictions["forecast_issued_at"] = [start if args.weather_kind == "forecast" else start + pd.Timedelta(days=int((time - start) // pd.Timedelta(days=1))) for time in index]
    predictions.to_csv(output / "predictions.csv")
    scored = predictions.actual_MW.notna()
    rows = []
    for name in [*member_names, "predicted_MW", "previous_day", "previous_week"]:
        if scored.any():
            rows.append({"prediction": name, "observations": int(scored.sum()), **calculate_metrics(predictions.loc[scored, "actual_MW"], predictions.loc[scored, name])})
    pd.DataFrame(rows, columns=["prediction", "observations", "mae_MW", "rmse_MW", "bias_MW", "r2"]).to_csv(output / "metrics.csv", index=False)
    plot = predictions.loc[predictions.index < start + pd.Timedelta(days=7), ["actual_MW", "predicted_MW"]].copy()
    plot.index = plot.index.tz_convert("Europe/Helsinki")
    if not scored.any():
        plot = plot.drop(columns="actual_MW")
    plot.plot(figsize=(14, 5), linewidth=1, color=["tab:blue", "tab:orange"] if scored.any() else ["tab:orange"])
    plt.ylabel("Electricity consumption (MW)")
    plt.xlabel("Time (Europe/Helsinki)")
    plt.title("Actual and predicted consumption" if scored.any() else "Predicted consumption")
    plt.grid()
    plt.tight_layout()
    plt.savefig(output / "prediction_example.png")
    plt.close()
    report = {
        "model_directory": str(Path(args.model_dir).resolve()), "model_sha256": configuration["file_sha256"],
        "start_utc": start.isoformat(), "end_utc_exclusive": end.isoformat(), "weather_kind": args.weather_kind,
        "evaluation": "Rolling daily 24-hour predictions using measured history." if args.weather_kind == "observations" else "Single forecast issued at the start; future consumption excluded from inputs.",
        "prediction_observations": len(index), "scored_observations": int(scored.sum()), "imputed_weather_features": imputed,
        "forecast_station_mapping": prediction_weather.attrs.get("station_mapping", {}),
        "fetched_forecast_file": str(args.fetched_forecast_file.resolve()) if getattr(args, "fetched_forecast_file", None) is not None else None,
        "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    }
    (output / "prediction_config.json").write_text(json.dumps(report, indent=4), encoding="utf-8")
    print("Predicted intervals:", len(index), "; scored intervals:", int(scored.sum()))
    if imputed:
        print("Weather feature values filled with saved training medians:", sum(imputed.values()))
    if rows:
        print(f"Ensemble MAE: {next(row['mae_MW'] for row in rows if row['prediction'] == 'predicted_MW'):.2f} MW")
    print("Saved predictions to:", output)
    return output
