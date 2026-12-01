#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neural_network_prototype import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, SEED, build_model
)
from model_support.data import get_experiments, load_prepared_data, select_inputs
from model_support.training import train_reference_model
from model_support.results import (
    calculate_metrics, create_run_directory, save_model_artifacts,
    save_prediction_reports, save_run_configuration
)
from model_comparison.reporting import save_comparison_summary

# ================================================================================================
# 1. Comparison output directory
# ================================================================================================

RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"

# ================================================================================================
# 2. Compare baselines and network feature groups when executed as a module
# ================================================================================================

def main():

    parser = argparse.ArgumentParser(description="Compare electricity consumption models.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be unique integers between 0 and 2**32 - 1.")

    prepared = load_prepared_data()
    experiments = get_experiments(prepared)
    y_train, y_val = prepared["y_train"], prepared["y_val"]
    output_directory = create_run_directory(args.results_dir)

    save_run_configuration(
        output_directory, prepared, experiments, args.seeds,
        args.epochs, args.batch_size, PATIENCE, LEARNING_RATE,
        source_files=sorted(Path(__file__).parent.glob("*.py"))
    )

    print("Training observations:", len(y_train))
    print("Validation observations:", len(y_val))
    print("Comparison uses observed weather and historical consumption.")
    print("These are retrospective validation results, not an operational 24-hour forecast.")
    print("\nSaving comparison to:", output_directory)

    # ============================================================================================
    # 3. Evaluate baselines on exactly the same validation observations
    # ============================================================================================

    predictions = pd.DataFrame({
        "actual_MW": y_val
    }, index=pd.to_datetime(prepared["val_timestamps"], utc=True))
    predictions.index.name = "Time"
    results = []

    baselines = {
        "training_mean": np.full(len(y_val), y_train.mean(dtype=np.float64)),
        "previous_day": prepared["baseline_day_val"],
        "previous_week": prepared["baseline_week_val"]
    }

    for name, predicted in baselines.items():
        metrics = calculate_metrics(y_val, predicted)
        predictions[name] = predicted
        results.append({
            "experiment": name, "seed": None, "features": 0,
            "epochs_run": 0, "best_epoch": 0, **metrics
        })
        print(f"{name}: MAE {metrics['mae_MW']:.2f} MW, RMSE {metrics['rmse_MW']:.2f} MW")

    pd.DataFrame(results).to_csv(output_directory / "metrics.csv", index=False)
    predictions.to_csv(output_directory / "validation_predictions.csv")

    # ============================================================================================
    # 4. Train each feature group through the shared network training function
    # ============================================================================================

    for seed in args.seeds:
        for experiment, selected_columns in experiments.items():
            train_inputs, val_inputs = select_inputs(prepared, selected_columns)
            name = f"{experiment}_seed{seed}"
            print(f"\nTraining {name}: {train_inputs.shape[1]} input features")

            model, history, predicted, metrics = train_reference_model(
                train_inputs, y_train, val_inputs, y_val,
                seed=seed, epochs=args.epochs, batch_size=args.batch_size,
                verbose=args.verbose, history_file=output_directory / f"{name}_history.csv",
                model_builder=build_model, patience=PATIENCE
            )
            predictions[name] = predicted
            results.append({"experiment": experiment, **metrics})

            save_model_artifacts(output_directory, name, model, history)
            pd.DataFrame(results).to_csv(output_directory / "metrics.csv", index=False)
            predictions.to_csv(output_directory / "validation_predictions.csv")
            print(f"{name}: MAE {metrics['mae_MW']:.2f} MW, RMSE {metrics['rmse_MW']:.2f} MW")

    # ============================================================================================
    # 5. Save comparison summaries and prediction diagnostics
    # ============================================================================================

    save_comparison_summary(output_directory, results)
    save_prediction_reports(output_directory, predictions, [
        "actual_MW", "previous_day",
        f"weather_calendar_seed{args.seeds[0]}",
        f"history_weather_calendar_seed{args.seeds[0]}"
    ])
    print("\nComparison saved successfully:", output_directory)


if __name__ == "__main__":
    main()
