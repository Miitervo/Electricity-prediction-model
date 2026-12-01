#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import pandas as pd

from model_support.bundle import DEFAULT_MODEL_DIRECTORY, load_bundle
from model_support.data import (
    MODELS_DIRECTORY, PREDICTIONS_DIRECTORY, TRAINING_DATA_DIRECTORY, PREDICTION_DATA_DIRECTORY
)

# ================================================================================================
# One entry point for preparing/training models or predicting with a frozen model
# ================================================================================================

def prediction_period(start, end=None, hours=None, forecast=False):

    def utc(value):
        value = pd.Timestamp(value)
        return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")

    start = utc(start)
    end = utc(end) if end is not None else start + pd.Timedelta(hours=hours if hours is not None else 24)
    if pd.isna(start) or pd.isna(end) or end <= start or start.value % pd.Timedelta(minutes=15).value or end.value % pd.Timedelta(minutes=15).value:
        raise ValueError("Prediction boundaries must be valid 15-minute timestamps, with end after start.")
    if forecast and end - start > pd.Timedelta(hours=24):
        raise ValueError("Forecast mode supports up to 24 hours per issue time.")
    return start, end


def main(argv=None):

    parser = argparse.ArgumentParser(description="Train electricity models or predict using frozen models and saved preprocessing.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--predict", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIRECTORY)
    parser.add_argument("--data-dir", type=Path, default=PREDICTION_DATA_DIRECTORY, help="Root containing electricity/, weather/ observations, and forecast/.")
    parser.add_argument("--history-dir", type=Path, default=TRAINING_DATA_DIRECTORY)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--start", help="Prediction start, UTC unless an offset is supplied; inferred when --fetch-forecast is used.")
    period = parser.add_mutually_exclusive_group()
    period.add_argument("--end", help="Prediction end (excluded), UTC unless an offset is supplied.")
    period.add_argument("--hours", type=int, help="Prediction duration; defaults to 24.")
    parser.add_argument("--weather-kind", choices=["observations", "forecast"], default="observations", help="Use weather/ observations or forecast/ for the predicted period.")
    parser.add_argument("--fetch-forecast", action="store_true", help="Download fresh Kilotavu forecasts before prediction; requires --predict --weather-kind forecast. Start is inferred if omitted.")
    parser.add_argument("--train-start", default="2023-10-01 00:00", help="Training-data start in Finnish local time.")
    parser.add_argument("--train-end", default="2026-11-01 00:00", help="Training-data end in Finnish local time (excluded).")
    parser.add_argument("--train-cutoff", default="2026-04-01 00:00", help="Training/validation split in Finnish local time.")
    parser.add_argument("--reuse-prepared", action="store_true", help="Train using existing prepared training arrays.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--no-early-stopping", action="store_true", help="Train all requested epochs and save final-epoch weights.")
    parser.add_argument("--batch-size", type=int, default=128)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", type=int, nargs="+")
    seeds.add_argument("--seed", type=int)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args(argv)
    if args.fetch_forecast and (not args.predict or args.weather_kind != "forecast"):
        parser.error("--fetch-forecast requires --predict --weather-kind forecast.")

    try:
        if args.train:
            selected = args.seeds if args.seeds else [args.seed] if args.seed is not None else [42, 43, 44]
            if args.epochs < 1 or args.batch_size < 1 or len(selected) != len(set(selected)) or any(seed < 0 or seed >= 2**32 for seed in selected):
                parser.error("Epochs/batch size must be positive; seeds must be unique integers between 0 and 2**32 - 1.")
            if not args.reuse_prepared:
                from Dataset import build_dataset
                from data_preprocessing import prepare_data
                build_dataset(args.train_start, args.train_end)
                prepare_data(args.train_cutoff)
            from neural_network_prototype import train_combined_model
            return train_combined_model(epochs=args.epochs, batch_size=args.batch_size,
                seeds=selected, verbose=args.verbose, results_dir=args.results_dir or MODELS_DIRECTORY,
                early_stopping=not args.no_early_stopping)
        if not args.start and not args.fetch_forecast:
            parser.error("--predict requires --start. Add --end for a rolling monthly evaluation.")
        if args.fetch_forecast and args.end and not args.start:
            parser.error("Use --start with --end when fetching forecasts, or select duration with --hours.")
        if args.hours is not None and (args.hours < 1 or args.weather_kind == "forecast" and args.hours > 24):
            parser.error("--hours must be positive; forecast mode allows up to 24.")
        start, end = prediction_period(args.start, args.end, args.hours, args.weather_kind == "forecast") if args.start else (None, None)
        if args.fetch_forecast:
            from fetch_forecasts import fetch_forecasts, places_from_columns
            _, base, _ = load_bundle(args.model_dir)
            snapshot = fetch_forecasts(places_from_columns(base["weather_columns"]),
                output_dir=args.data_dir / "forecast", start=start)
            metadata = json.loads(snapshot.with_suffix(".json").read_text(encoding="utf-8"))
            fetched_start = pd.Timestamp(metadata["start_utc"])
            if start is not None and fetched_start != start:
                raise ValueError("Downloaded forecast start does not match the requested prediction start.")
            start, end = prediction_period(fetched_start, args.end, args.hours, True)
            args.fetched_forecast_file = snapshot
        args.results_dir = args.results_dir or PREDICTIONS_DIRECTORY
        from model_support.prediction import predict
        return predict(args, start, end)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
