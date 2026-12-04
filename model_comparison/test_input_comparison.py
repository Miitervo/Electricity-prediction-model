#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from model_comparison.features import prepare_input_comparison
from model_comparison.improvements import input_settings
from model_comparison.reporting import add_seed_ensembles, save_input_comparison_reports
from model_support.training import train_experiment
from neural_network_prototype import build_model

# ================================================================================================
# Check station selection, absence of hidden history, and metrics of averaged predictions
# ================================================================================================

class InputComparisonTests(unittest.TestCase):

    def setUp(self):
        stations = ["Helsinki-Vantaa lentoasema", "Kuopio Savilahti", "Rovaniemi lentoasema", "Oulu lentoasema"]
        weather = [f"{station}_{variable}" for station in stations for variable in ["temperature", "wind", "humidity"]]
        calendar = ["hour_sin", "hour_cos"]
        self.history = ["consumption_lag_24h", "consumption_lag_168h", "consumption_lag_336h"]
        columns = self.history + weather + calendar + [f"{station}_temperature_mean_72h" for station in stations]
        self.full = {"columns": columns, "train": np.arange(4 * len(columns), dtype=np.float32).reshape(4, -1),
                     "val": np.arange(2 * len(columns), dtype=np.float32).reshape(2, -1)}
        self.prepared = {"weather_columns": np.array(weather), "calendar_columns": np.array(calendar)}
        self.views = {"temperature_and_consumption_history": self.full}

    def test_selected_stations_keep_calendar_and_all_consumption_history(self):
        mapping = prepare_input_comparison(self.prepared, self.views, ["Helsinki-vantaa", "kuopio", "rovaniemi"])
        self.assertEqual(list(mapping.values()), ["Helsinki-Vantaa lentoasema", "Kuopio Savilahti", "Rovaniemi lentoasema"])
        reduced = self.views["three_station_history_weather_calendar"]
        self.assertTrue(set(self.history).issubset(reduced["columns"]))
        self.assertTrue(set(self.prepared["calendar_columns"]).issubset(reduced["columns"]))
        self.assertFalse(any("Oulu" in column for column in reduced["columns"]))
        self.assertIn("Kuopio Savilahti_temperature_mean_72h", reduced["columns"])
        indices = [self.full["columns"].index(column) for column in reduced["columns"]]
        np.testing.assert_array_equal(reduced["train"], self.full["train"][:, indices])
        np.testing.assert_array_equal(reduced["val"], self.full["val"][:, indices])

    def test_calendar_and_history_views_exclude_all_weather(self):
        prepare_input_comparison(self.prepared, self.views, ["Helsinki", "Kuopio", "Rovaniemi"])
        self.assertEqual(self.views["calendar_only"]["columns"], self.prepared["calendar_columns"].tolist())
        self.assertEqual(set(self.views["history_calendar"]["columns"]), set(self.history + self.prepared["calendar_columns"].tolist()))
        self.assertEqual(self.views["history_weather_calendar"]["columns"], self.full["columns"])
        settings = input_settings()
        self.assertEqual(settings["calendar_only"]["target"], "scaled")
        self.assertTrue(all(settings[name]["target"] == "scaled_residual" for name in settings if name != "calendar_only"))

    def test_invalid_or_duplicate_stations_are_rejected(self):
        for stations in [["Helsinki", "Kuopio"], ["Helsinki", "Kuopio", "Espoo"], ["Helsinki", "Kuopio", "kuopio"]]:
            with self.subTest(stations=stations), self.assertRaises(ValueError):
                prepare_input_comparison(self.prepared, self.views, stations)

    def test_calendar_only_can_train_without_a_consumption_baseline(self):
        view = {"columns": ["hour_sin", "hour_cos"], "train": np.ones((4, 2), dtype=np.float32),
                "val": np.ones((2, 2), dtype=np.float32)}
        prepared = {"y_train": np.array([9000, 10000, 11000, 12000], dtype=np.float32),
                    "y_val": np.array([10000, 11000], dtype=np.float32)}
        metadata = {"baseline_feature_mean": 10000., "baseline_feature_scale": 1000.}
        with tempfile.TemporaryDirectory() as directory:
            _, _, predicted, _, transformation = train_experiment(view, prepared, input_settings()["calendar_only"],
                metadata, 42, 1, Path(directory) / "history.csv", model_builder=build_model, patience=1)
        self.assertFalse(transformation["residual"])
        self.assertTrue(np.isfinite(predicted).all())
        with self.assertRaisesRegex(ValueError, "Residual prediction requires"):
            train_experiment(view, prepared, input_settings()["history_calendar"], metadata,
                42, 1, Path("unused.csv"), model_builder=build_model, patience=1)

    def test_report_uses_ensemble_mae_and_writes_both_plot_groups(self):
        index = pd.date_range("2026-04-01", periods=8 * 96, freq="15min", tz="UTC", name="Time")
        actual = np.arange(len(index), dtype=float) + 10000
        predictions = pd.DataFrame({"actual_MW": actual, "previous_day": actual + 20, "previous_week": actual + 30}, index=index)
        experiments = input_settings()
        for experiment in experiments:
            for seed, error in zip([42, 43, 44], [-10., 10., 0.]):
                predictions[f"{experiment}_seed{seed}"] = actual + error
        rows, metadata = add_seed_ensembles(predictions, experiments, [42, 43, 44])
        self.assertTrue(all(row["mae_MW"] == 0 for row in rows))
        self.assertTrue(all(value["weight_per_member"] == 1 / 3 for value in metadata.values()))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            save_input_comparison_reports(output, predictions)
            for group, models in [("station_comparison", 2), ("input_comparison", 3)]:
                summary = pd.read_csv(output / group / "comparison_summary.csv")
                self.assertEqual(len(summary), models + 2)
                self.assertTrue((summary.iloc[:models].mae_MW == 0).all())
                self.assertTrue((summary.observations == len(index)).all())
                for filename in ["prediction_example.png", "comparison.png", "errors_by_period.csv"]:
                    self.assertGreater((output / group / filename).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
