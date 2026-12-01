#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from model_support.results import plt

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
