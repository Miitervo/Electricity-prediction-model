#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from model_support.results import calculate_metrics, plt, save_prediction_reports

INPUT_COMPARISON_GROUPS = {
    "station_comparison": {
        "history_weather_calendar_ensemble": "All stations",
        "three_station_history_weather_calendar_ensemble": "Three stations"
    },
    "input_comparison": {
        "calendar_only_ensemble": "Cal.",
        "history_calendar_ensemble": "Cal. + hist.",
        "history_weather_calendar_ensemble": "Cal. + hist. + weather"
    }
}

# ================================================================================================
# Plot seed ensembles separately from individual runs
# ================================================================================================

def add_seed_ensembles(predictions, experiments, seeds):

    rows, ensembles = [], {}
    if len(seeds) > 1:
        for experiment in experiments:
            name = f"{experiment}_ensemble"
            members = [f"{experiment}_seed{seed}" for seed in seeds]
            values = predictions[members].to_numpy(dtype=np.float64).mean(axis=1)
            predictions[name] = values
            rows.append({"experiment": name, "seed": None, "source": "seed_ensemble",
                         **calculate_metrics(predictions.actual_MW, values)})
            ensembles[name] = {"members": members, "weight_per_member": 1 / len(members)}
    return rows, ensembles


def save_input_comparison_reports(output_directory, predictions):

    required = {"actual_MW", "previous_day", "previous_week"} | {
        column for group in INPUT_COMPARISON_GROUPS.values() for column in group
    }
    missing = required - set(predictions)
    if missing:
        raise ValueError("Missing input-comparison predictions: " + ", ".join(sorted(missing)))
    if not np.isfinite(predictions[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Input comparison requires finite predictions on the same validation rows.")
    for name, models in INPUT_COMPARISON_GROUPS.items():
        directory = output_directory / name
        directory.mkdir(exist_ok=True)
        labels = {"actual_MW": "Actual", **models,
                  "previous_day": "Prev. day", "previous_week": "Prev. week"}
        save_prediction_reports(directory, predictions[["actual_MW", *models, "previous_day", "previous_week"]],
            ["actual_MW", *models], example_labels=labels)
        rows = [{"prediction": column, "label": labels[column], "observations": len(predictions),
                 **calculate_metrics(predictions.actual_MW, predictions[column])}
                for column in [*models, "previous_day", "previous_week"]]
        table = pd.DataFrame(rows)
        table.to_csv(directory / "comparison_summary.csv", index=False)
        plotted = table.loc[table.prediction.isin(models)]
        # Match the line colors: actual is blue, followed by each model.
        colors = [f"C{position}" for position in range(1, len(models) + 1)]
        figure, axis = plt.subplots(figsize=(12, 5))
        bars = axis.barh(plotted.label, plotted.mae_MW, color=colors)
        axis.bar_label(bars, fmt="%.1f MW", padding=4)
        axis.invert_yaxis()
        axis.set_xlim(0, plotted.mae_MW.max() * 1.18 if plotted.mae_MW.max() else 1)
        axis.set_xlabel("Validation MAE (MW), lower is better")
        axis.set_title("Weather station comparison" if name == "station_comparison" else "Input data comparison")
        axis.grid(axis="x")
        figure.tight_layout()
        figure.savefig(directory / "comparison.png")
        plt.close(figure)

# ================================================================================================
# Summarize validation metrics and variation between random seeds
# ================================================================================================

def save_comparison_summary(output_directory, results, reference_experiment=None):

    summary = pd.DataFrame(results).groupby("experiment", sort=False).agg(
        runs=("mae_MW", "size"),
        mae_MW=("mae_MW", "mean"),
        mae_std_MW=("mae_MW", "std"),
        rmse_MW=("rmse_MW", "mean"),
        rmse_std_MW=("rmse_MW", "std")
    )

    day_mae = summary.loc["previous_day", "mae_MW"]
    summary["improvement_over_previous_day_percent"] = (
        (1 - summary["mae_MW"] / day_mae) * 100 if day_mae > 0 else np.nan
    )
    if reference_experiment is not None:
        reference_mae = summary.loc[reference_experiment, "mae_MW"]
        summary["improvement_over_reference_percent"] = (
            (1 - summary["mae_MW"] / reference_mae) * 100 if reference_mae > 0 else np.nan
        )
    summary = summary.sort_values("mae_MW")
    summary.to_csv(output_directory / "comparison_summary.csv")

    print("\n================================================")
    print("VALIDATION COMPARISON")
    print("================================================")
    print(summary.round(2).to_string())
    print("\nPositive improvement percentages mean lower MAE than the previous-day baseline.")
    print("Standard deviation is undefined when only one run is available.")

    plt.figure(figsize=(12, 5))
    plt.barh(
        summary.index.str.replace("_", " "), summary["mae_MW"],
        xerr=summary["mae_std_MW"].fillna(0), capsize=4
    )
    plt.gca().invert_yaxis()
    plt.xlabel("Validation MAE (MW), lower is better")
    plt.title("Consumption model comparison")
    plt.grid(axis="x")
    plt.tight_layout()
    plt.savefig(output_directory / "comparison.png")
    plt.close()
    return summary
