#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd

from neural_network_prototype import BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, MODEL_SETTINGS
from model_support.data import PREPARED_DATA_FILE, PROCESSED_DATA_DIRECTORY, load_prepared_data
from model_support.results import (
    calculate_metrics, create_run_directory, save_model_artifacts,
    save_prediction_reports, save_run_configuration
)
from model_comparison.features import prepare_feature_views, prepare_input_comparison
from model_comparison.experiment_training import train_experiment
from model_comparison.reporting import add_seed_ensembles, save_comparison_summary, save_input_comparison_reports

# ================================================================================================
# 1. Controlled comparisons using existing data only
# ================================================================================================

RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results" / "improvements"
DEFAULT_SETTINGS = {
    "view": "base", "target": "raw", "hidden_units": [128, 64],
    "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
    "regularization": 0.0, "initializer": "glorot_uniform"
}
CORE_SETTINGS = {
    "combined_reference": {},
    "target_scaled": {"target": "scaled"},
    "residual": {"target": "residual"},
    "temperature_history": {"view": "temperature_history"},
    "scaled_residual": {"target": "scaled_residual"},
    "scaled_residual_temperature_history": {
        "target": "scaled_residual", "view": "temperature_history"
    }
}
CORE_SETTINGS = {name: {**DEFAULT_SETTINGS, **settings} for name, settings in CORE_SETTINGS.items()}


def tuning_settings(base_name):

    base = CORE_SETTINGS[base_name]
    temperature = base["view"] == "temperature_history"
    changes = {
        "tuning_reference": {},
        "smaller_network": {"hidden_units": [64, 32]},
        "lower_learning_rate": {"learning_rate": 0.0003},
        "larger_batch": {"batch_size": 256},
        "l2_regularization": {"regularization": 0.0001},
        "he_initialization": {"initializer": "he_normal"},
        "consumption_history": {
            "view": "temperature_and_consumption_history" if temperature else "consumption_history"
        },
        "station_average": {
            "view": "station_average_temperature_history" if temperature else "station_average"
        }
    }
    return {name: {**copy.deepcopy(base), **change} for name, change in changes.items()}


def input_settings():

    # Calendar-only learns scaled consumption directly; no hidden consumption baseline.
    names = ["calendar_only", "history_calendar", "history_weather_calendar", "three_station_history_weather_calendar"]
    return {name: {**copy.deepcopy(MODEL_SETTINGS), "view": name,
                   "target": "scaled" if name == "calendar_only" else "scaled_residual"} for name in names}

# ================================================================================================
# 2. Reuse an existing reference only when data, feature order, and settings match
# ================================================================================================

def reuse_reference(directory, source_experiment, destination_name, settings, view,
                    prepared, seeds, epochs, output_directory):

    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    data_hash = hashlib.sha256(PREPARED_DATA_FILE.read_bytes()).hexdigest()
    recorded_hash = next(value for key, value in config["file_sha256"].items() if key.endswith("prepared_data.npz"))
    if data_hash.lower() != recorded_hash.lower() or config["epochs"] != epochs:
        raise ValueError("Reference data or epoch budget does not match this comparison!")
    if config["experiments"][source_experiment] != view["columns"]:
        raise ValueError("Reference input feature order does not match!")

    recorded_settings = config.get("experiment_settings", {}).get(source_experiment)
    if recorded_settings is None:
        recorded_settings = {**DEFAULT_SETTINGS, "batch_size": config["batch_size"],
                             "learning_rate": config["learning_rate"], "hidden_units": config["hidden_units"]}
    if recorded_settings != settings or config["patience"] != PATIENCE:
        raise ValueError("Reference training settings do not match!")
    if settings["view"] != "base":
        # Older runs recorded this unchanged implementation under model_comparison/.
        for source in [PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv", Path(__file__).parents[1] / "model_support/features.py"]:
            recorded = [value.lower() for key, value in config["file_sha256"].items() if key.endswith(source.name)]
            if hashlib.sha256(source.read_bytes()).hexdigest().lower() not in recorded:
                raise ValueError("Reference experimental features were built from different data or code!")
    for package in ["numpy", "keras", "torch"]:
        from importlib.metadata import version
        if config["versions"][package] != version(package):
            raise ValueError("Reference library versions do not match!")

    previous = pd.read_csv(directory / "validation_predictions.csv", index_col="Time")
    expected_time = pd.to_datetime(prepared["val_timestamps"], utc=True)
    if not pd.to_datetime(previous.index, utc=True).equals(expected_time):
        raise ValueError("Reference validation timestamps do not match!")
    np.testing.assert_array_equal(previous["actual_MW"].to_numpy(dtype=np.float32), prepared["y_val"])
    table = pd.read_csv(directory / "metrics.csv")
    rows = []
    columns = {}
    for seed in seeds:
        selected = table.loc[(table["experiment"] == source_experiment) & (table["seed"] == seed)]
        if len(selected) != 1:
            raise ValueError(f"Reference run does not contain seed {seed}!")
        row = selected.iloc[0].to_dict()
        old_name, new_name = f"{source_experiment}_seed{seed}", f"{destination_name}_seed{seed}"
        predicted = previous[old_name].to_numpy()
        np.testing.assert_allclose(row["mae_MW"], calculate_metrics(prepared["y_val"], predicted)["mae_MW"])
        row.update({"experiment": destination_name, "seed": seed, "source": "reused_reference",
                    "reference_training_seconds": row["training_seconds"], "training_seconds": 0.0})
        rows.append(row)
        columns[new_name] = predicted
        for suffix in [".keras", "_history.csv", "_loss.png"]:
            shutil.copy2(directory / f"{old_name}{suffix}", output_directory / f"{new_name}{suffix}")
    return rows, columns

# ================================================================================================
# 3. Run core experiments or focused tuning against a specified core configuration
# ================================================================================================

def main(argv=None):

    parser = argparse.ArgumentParser(description="Compare improvements using existing consumption and weather data.")
    parser.add_argument("--stage", choices=["core", "tuning", "inputs"], default="core")
    parser.add_argument("--base", choices=CORE_SETTINGS, default="scaled_residual")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--variants", nargs="+", help="Run only the named configurations, plus the reference.")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--stations", nargs=3, default=["Helsinki-Vantaa", "Kuopio", "Rovaniemi"],
        help="Three stations for --stage inputs; municipality aliases or full station names.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args(argv)
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Epochs must be positive and seeds must be unique valid integers.")

    if args.stage == "inputs" and (len(args.seeds) != 3 or args.variants or args.reference_run):
        parser.error("The inputs comparison requires exactly three seeds and all four configurations; omit --variants and --reference-run.")
    configurations = CORE_SETTINGS if args.stage == "core" else tuning_settings(args.base) if args.stage == "tuning" else input_settings()
    reference = {"core": "combined_reference", "tuning": "tuning_reference", "inputs": "history_weather_calendar"}[args.stage]
    if args.variants:
        if not set(args.variants).issubset(configurations):
            parser.error("Unknown variant. Available variants: " + ", ".join(configurations))
        configurations = {name: value for name, value in configurations.items() if name == reference or name in args.variants}

    prepared = load_prepared_data()
    views, feature_metadata = prepare_feature_views(prepared)
    station_mapping = prepare_input_comparison(prepared, views, args.stations) if args.stage == "inputs" else None
    output_directory = create_run_directory(args.results_dir)
    experiments = {name: views[settings["view"]]["columns"] for name, settings in configurations.items()}
    save_run_configuration(
        output_directory, prepared, experiments, args.seeds, args.epochs, BATCH_SIZE,
        PATIENCE, LEARNING_RATE, source_files=[
            *sorted(Path(__file__).parent.glob("*.py")),
            PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv"
        ]
    )
    config_file = output_directory / "run_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config.update({"stage": args.stage, "reference_experiment": reference,
                   "experiment_settings": configurations, "tuning_base": args.base if args.stage == "tuning" else None,
                   "reference_run": str(args.reference_run.resolve()) if args.reference_run else None,
                   "early_stopping_monitor": "val_mse", "saved_model_output_units": "MW",
                   "history_units": "loss/mse/mae are optimization units; *_MW and *_MW2 columns are consumption errors."})
    if args.stage == "inputs":
        config.update({"selected_station_mapping": station_mapping,
                       "comparison_groups": {
                           "station_comparison": "All versus three weather stations; both retain calendar and full consumption history.",
                           "input_comparison": "Calendar, calendar + consumption history, calendar + consumption history + weather."
                       }})
    config_file.write_text(json.dumps(config, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    joblib.dump(feature_metadata, output_directory / "feature_preprocessing.pkl")

    predictions = pd.DataFrame({"actual_MW": prepared["y_val"]}, index=pd.to_datetime(prepared["val_timestamps"], utc=True))
    predictions.index.name = "Time"
    rows = []
    for name, values in {
        "previous_day": prepared["baseline_day_val"], "previous_week": prepared["baseline_week_val"],
        "training_mean": np.full(len(prepared["y_val"]), prepared["y_train"].mean(dtype=np.float64))
    }.items():
        predictions[name] = values
        rows.append({"experiment": name, "seed": None, "source": "baseline", **calculate_metrics(prepared["y_val"], values)})

    print("Saving improvement comparison to:", output_directory, flush=True)
    print("Shared rows:", len(prepared["y_train"]), "training;", len(prepared["y_val"]), "validation", flush=True)
    print("Observed-weather development comparison; no new data or independent test period.", flush=True)
    if station_mapping:
        print("Three-station model:", ", ".join(station_mapping.values()), flush=True)
    transformations = {}

    for experiment, settings in configurations.items():
        view = views[settings["view"]]
        if experiment == reference and args.reference_run:
            source_experiment = "history_weather_calendar" if args.stage == "core" else args.base
            old_rows, old_predictions = reuse_reference(
                args.reference_run, source_experiment, reference, settings, view,
                prepared, args.seeds, args.epochs, output_directory
            )
            rows.extend(old_rows)
            for name, values in old_predictions.items():
                predictions[name] = values
            print("Reused verified reference:", experiment, flush=True)
        else:
            for seed in args.seeds:
                name = f"{experiment}_seed{seed}"
                print(f"Training {name}: {len(view['columns'])} features, target={settings['target']}", flush=True)
                model, history, predicted, metrics, transformation = train_experiment(
                    view, prepared, settings, feature_metadata, seed, args.epochs,
                    output_directory / f"{name}_history.csv", verbose=args.verbose
                )
                save_model_artifacts(output_directory, name, model, history)
                predictions[name] = predicted
                rows.append({"experiment": experiment, "source": "trained", **metrics})
                transformations[name] = transformation
                print(f"Finished {name}: MAE {metrics['mae_MW']:.2f} MW; RMSE {metrics['rmse_MW']:.2f} MW", flush=True)
                pd.DataFrame(rows).to_csv(output_directory / "metrics.csv", index=False)
                predictions.to_csv(output_directory / "validation_predictions.csv")
                (output_directory / "target_transformations.json").write_text(json.dumps(transformations, indent=4), encoding="utf-8")

        print(f"Completed {experiment}", flush=True)
        pd.DataFrame(rows).to_csv(output_directory / "metrics.csv", index=False)
        predictions.to_csv(output_directory / "validation_predictions.csv")

    # Average all requested seeds, with no fitting or selection of ensemble weights.
    ensemble_rows, ensembles = add_seed_ensembles(predictions, configurations, args.seeds)
    rows.extend(ensemble_rows)
    (output_directory / "ensembles.json").write_text(json.dumps(ensembles, indent=4), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output_directory / "metrics.csv", index=False)
    predictions.to_csv(output_directory / "validation_predictions.csv")
    summary = save_comparison_summary(output_directory, rows, reference)
    if args.stage == "inputs":
        save_input_comparison_reports(output_directory, predictions)

    table = pd.DataFrame(rows)
    reference_rows = table.loc[table.experiment == reference].set_index("seed")
    paired = []
    for row in rows:
        if row.get("seed") in args.seeds:
            paired.append({"experiment": row["experiment"], "seed": row["seed"],
                           "mae_reduction_MW": reference_rows.loc[row["seed"], "mae_MW"] - row["mae_MW"]})
    pd.DataFrame(paired).to_csv(output_directory / "paired_seed_differences.csv", index=False)
    winner = summary.loc[[name for name in summary.index if name in configurations]].mae_MW.idxmin()
    winner_column = f"{winner}_ensemble" if ensembles else f"{winner}_seed{args.seeds[0]}"
    reference_column = f"{reference}_ensemble" if ensembles else f"{reference}_seed{args.seeds[0]}"
    save_prediction_reports(output_directory, predictions, list(dict.fromkeys([
        "actual_MW", "previous_day", reference_column, winner_column
    ])))
    print("Saved complete comparison:", output_directory, flush=True)


if __name__ == "__main__":
    main()
