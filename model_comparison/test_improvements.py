#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from model_support.training import fit_target_transform, restore_consumption_output, train_experiment
from model_support.features import consumption_history, prepare_extra_features, temperature_history
import keras

# ================================================================================================
# Check temporal availability, training-only statistics, and model output restoration
# ================================================================================================

class ImprovementTests(unittest.TestCase):

    def setUp(self):
        self.time = pd.date_range("2025-01-01", periods=1600, freq="15min", tz="UTC")
        self.values = pd.Series(np.arange(len(self.time), dtype=float), index=self.time)

    def test_temperature_uses_exact_past_times_and_excludes_current_value(self):
        raw = self.values.to_frame("station_temperature")
        features = temperature_history(raw)
        self.assertEqual(features.iloc[400]["station_temperature_lag_24h"], 304)
        self.assertEqual(features.iloc[400]["station_temperature_mean_24h"], np.arange(304, 400).mean())
        changed = raw.copy()
        changed.iloc[400:] = 999999
        pd.testing.assert_frame_equal(features.iloc[:401], temperature_history(changed).iloc[:401])

    def test_consumption_windows_end_before_previous_day(self):
        features = consumption_history(self.values)
        self.assertEqual(features.iloc[1000]["consumption_lag_48h"], 808)
        self.assertEqual(features.iloc[1000]["consumption_mean_24h_before_previous_day"], np.arange(808, 904).mean())
        changed = self.values.copy()
        changed.iloc[905:] = 999999
        pd.testing.assert_series_equal(features.iloc[1000], consumption_history(changed).iloc[1000])

    def test_missing_timestamp_is_not_replaced_by_a_different_row(self):
        raw = self.values.to_frame("station_temperature").drop(index=self.time[304])
        features = temperature_history(raw)
        self.assertTrue(np.isnan(features.loc[self.time[400], "station_temperature_lag_24h"]))

    def test_feature_statistics_use_only_training_rows(self):
        values = pd.DataFrame({"feature": [1., 3., np.nan, 99999., np.nan]}, index=self.time[:5])
        train, val, metadata = prepare_extra_features(values, self.time[:3], self.time[3:5])
        self.assertEqual(metadata["training_medians"]["feature"], 2.)
        self.assertEqual(metadata["scaler"].mean_[0], 2.)
        self.assertEqual(val[1, 0], 0.)

    def test_target_scaling_uses_training_residual_statistics(self):
        transformation = fit_target_transform(np.array([100., 120.]), np.array([90., 90.]), "scaled_residual")
        self.assertEqual(transformation["mean"], 20.)
        self.assertEqual(transformation["scale"], 10.)

    def test_saved_models_restore_scaled_residual_predictions_in_mw(self):
        inputs = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        for mode in ["raw", "scaled", "residual", "scaled_residual"]:
            keras.backend.clear_session()
            core = keras.Sequential([
                keras.layers.Input(shape=(2,)),
                keras.layers.Dense(1, kernel_initializer="ones", bias_initializer="zeros")
            ])
            transformation = {
                "mode": mode, "residual": "residual" in mode,
                "mean": 5. if "scaled" in mode else 0.,
                "scale": 2. if "scaled" in mode else 1.
            }
            model = restore_consumption_output(core, transformation, 0, 100., 10.)
            expected = inputs.sum(axis=1) * transformation["scale"] + transformation["mean"]
            if transformation["residual"]:
                expected += inputs[:, 0] * 10 + 100
            np.testing.assert_allclose(model.predict(inputs, verbose=0).reshape(-1), expected)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.keras"
                model.save(path)
                restored = keras.models.load_model(path, compile=False)
                np.testing.assert_allclose(restored.predict(inputs, verbose=0).reshape(-1), expected)


class EarlyStoppingTests(unittest.TestCase):

    def run_controlled_training(self, early_stopping=None):

        class IncreasingError(keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                self.model.layers[0].set_weights([
                    np.array([[epoch + 1]], dtype=np.float32), np.zeros(1, dtype=np.float32)
                ])

        class ControlledModel(keras.Sequential):
            def fit(self, *args, **kwargs):
                kwargs["callbacks"] = [IncreasingError(), *kwargs["callbacks"]]
                return super().fit(*args, **kwargs)

        def builder(n_features, **kwargs):
            model = ControlledModel([keras.layers.Input(shape=(n_features,)), keras.layers.Dense(1)])
            model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.), loss="mse", metrics=["mae", "mse"])
            return model

        view = {"train": np.ones((4, 1), dtype=np.float32), "val": np.ones((2, 1), dtype=np.float32),
                "columns": ["consumption_lag_24h"]}
        prepared = {"y_train": np.zeros(4, dtype=np.float32), "y_val": np.zeros(2, dtype=np.float32)}
        settings = {"target": "raw", "hidden_units": [1], "learning_rate": 0.,
                    "batch_size": 2, "regularization": 0., "initializer": "glorot_uniform"}
        metadata = {"baseline_feature_mean": 0., "baseline_feature_scale": 1.}
        options = {} if early_stopping is None else {"early_stopping": early_stopping}
        with tempfile.TemporaryDirectory() as directory:
            return train_experiment(view, prepared, settings, metadata, 42, 4,
                Path(directory) / "history.csv", model_builder=builder, patience=1, **options)

    def test_default_stops_early_and_restores_best_weights(self):
        model, history, predicted, metrics, _ = self.run_controlled_training()
        self.assertEqual(len(history.history["loss"]), 2)
        self.assertEqual(metrics["saved_epoch"], 1)
        np.testing.assert_array_equal(predicted, [1., 1.])

    def test_disabled_runs_all_epochs_and_keeps_final_weights(self):
        model, history, predicted, metrics, _ = self.run_controlled_training(False)
        self.assertEqual(len(history.history["loss"]), 4)
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertEqual(metrics["saved_epoch"], 4)
        np.testing.assert_array_equal(predicted, [4., 4.])


if __name__ == "__main__":
    unittest.main()
