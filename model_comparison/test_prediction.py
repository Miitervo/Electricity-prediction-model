#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from model_support.inputs import read_electricity, read_weather, merge_frames, align_weather, timestamps, associate_forecast_stations
from model_support.features import temperature_history, consumption_history
from model_support.prediction import build_frozen_inputs, calendar_features, load_prediction_data, prepare_consumption_history, predict

# ================================================================================================
# Check frozen transformations, temporal availability, and raw export handling
# ================================================================================================

class FrozenPredictionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        time = pd.date_range("2026-01-01", periods=28 * 96, freq="15min", tz="UTC", name="Time")
        sequence = np.arange(len(time), dtype=float)
        cls.raw = pd.DataFrame({
            "electricity_MW": 10000 + sequence + 100 * np.sin(sequence / 24),
            "Station_temperature": np.sin(sequence / 96),
            "Station_wind": 3 + np.cos(sequence / 96),
            "Station_humidity": 70 + np.sin(sequence / 24)
        }, index=time)
        weather = ["Station_temperature", "Station_wind", "Station_humidity"]
        base = pd.concat([cls.raw[weather], calendar_features(time)], axis=1)
        for hours in [24, 168]:
            base[f"consumption_lag_{hours}h"] = cls.raw.electricity_MW.reindex(time - pd.Timedelta(hours=hours)).to_numpy()
        cls.frames = {"base": base, "temperature": temperature_history(cls.raw[["Station_temperature"]]),
                      "consumption": consumption_history(cls.raw.electricity_MW)}
        cls.preprocessing = {}
        for name, frame in cls.frames.items():
            train = frame.iloc[14 * 96:24 * 96]
            medians = train.median()
            cls.preprocessing[name] = {"feature_columns": list(frame), "training_medians": medians,
                                       "scaler": StandardScaler().fit(train.fillna(medians))}
        cls.preprocessing["base"]["weather_columns"] = weather
        cls.configuration = {"input_feature_columns": list(base) + list(cls.frames["temperature"]) + list(cls.frames["consumption"])}
        cls.index = time[25 * 96:26 * 96]

    def inputs(self, raw=None, index=None, forecast_start=None):
        return build_frozen_inputs(self.raw if raw is None else raw, self.index if index is None else index,
            self.configuration, self.preprocessing["base"], self.preprocessing, forecast_start=forecast_start)[0]

    def test_transform_matches_saved_training_statistics_and_order(self):
        expected = np.column_stack([
            self.preprocessing[name]["scaler"].transform(frame.reindex(self.index).fillna(self.preprocessing[name]["training_medians"])).astype(np.float32)
            for name, frame in self.frames.items()
        ])
        with patch.object(StandardScaler, "fit", side_effect=AssertionError("Prediction must not fit a scaler")):
            np.testing.assert_array_equal(self.inputs(), expected)

    def test_future_actual_consumption_is_not_used_for_24_hour_forecast(self):
        changed = self.raw.copy()
        changed.loc[changed.index >= self.index.min(), "electricity_MW"] = 999999
        np.testing.assert_array_equal(self.inputs(forecast_start=self.index.min()), self.inputs(changed, forecast_start=self.index.min()))

    def test_rolling_evaluation_accepts_new_measurements_only_for_later_days(self):
        changed = self.raw.copy()
        changed.loc[self.index, "electricity_MW"] += 1000
        np.testing.assert_array_equal(self.inputs(), self.inputs(changed))
        following_day = self.index + pd.Timedelta(days=1)
        self.assertFalse(np.array_equal(self.inputs(index=following_day), self.inputs(changed, following_day)))

    def test_gap_keeps_exact_timestamp_and_uses_past_measurement(self):
        time = self.index[0] - pd.Timedelta(hours=24)
        missing = self.raw.drop(index=time)
        diagnostics = {}
        inputs, _ = build_frozen_inputs(missing, self.index, self.configuration,
            self.preprocessing["base"], self.preprocessing, diagnostics=diagnostics)
        record = diagnostics["consumption_gap_fills"].set_index("Time").loc[time]
        self.assertEqual(record.source_time, time - pd.Timedelta(minutes=15))
        self.assertEqual(record.estimated_MW, self.raw.loc[record.source_time, "electricity_MW"])
        self.assertTrue(np.isfinite(inputs).all())
        self.assertNotIn(time, missing.index)

    def test_stale_consumption_tail_uses_measured_values_without_future_leakage(self):
        start = self.index.min()
        changed = self.raw.copy()
        changed.loc[(changed.index >= start - pd.Timedelta(hours=3)) & (changed.index < start), "electricity_MW"] = np.nan
        original = changed.copy()
        diagnostics = {}
        inputs, _ = build_frozen_inputs(changed, self.index, self.configuration,
            self.preprocessing["base"], self.preprocessing, forecast_start=start, diagnostics=diagnostics)
        fills = diagnostics["consumption_gap_fills"]
        self.assertEqual(len(fills), 12)
        self.assertEqual(fills.method.value_counts().to_dict(), {"previous_1d": 8, "recent_measurement": 4})
        self.assertTrue((fills.source_time < fills.Time).all())
        self.assertTrue(diagnostics["consumption_history"].loc[start:].isna().all())
        changed.loc[changed.index >= start, "electricity_MW"] = 999999
        np.testing.assert_array_equal(inputs, self.inputs(changed, forecast_start=start))
        pd.testing.assert_frame_equal(original.loc[original.index < start], changed.loc[changed.index < start])

    def test_estimates_are_not_chained_to_fill_long_outages(self):
        series = self.raw.electricity_MW.copy()
        series.loc[series.index >= self.index.min() - pd.Timedelta(days=16)] = np.nan
        filled, records = prepare_consumption_history(series, self.index, self.index.min())
        self.assertTrue(pd.isna(filled.iloc[-1]))
        self.assertEqual(records.iloc[-1].method, "saved_feature_medians")
        self.assertTrue(records.loc[records.source_time.notna(), "source_time"].isin(series.dropna().index).all())
        self.assertTrue(np.isfinite(self.inputs(self.raw.assign(electricity_MW=series))).all())

    def test_missing_history_uses_saved_medians_without_fitting(self):
        missing = self.raw.assign(electricity_MW=np.nan)
        with patch.object(StandardScaler, "fit", side_effect=AssertionError("Prediction must not fit a scaler")):
            inputs, imputed = build_frozen_inputs(missing, self.index, self.configuration,
                self.preprocessing["base"], self.preprocessing)
        self.assertTrue(np.isfinite(inputs).all())
        self.assertEqual(imputed["consumption_lag_24h"], len(self.index))
        self.assertTrue(missing.electricity_MW.isna().all())

    def test_short_weather_history_uses_saved_feature_medians(self):
        short = self.raw.loc[self.raw.index >= self.index.min() - pd.Timedelta(hours=48)]
        inputs, imputed = build_frozen_inputs(short, self.index, self.configuration,
            self.preprocessing["base"], self.preprocessing)
        self.assertTrue(np.isfinite(inputs).all())
        self.assertGreater(imputed["Station_temperature_mean_72h"], 0)

    def test_missing_weather_rows_use_saved_medians_but_absent_forecast_is_rejected(self):
        missing = self.raw.copy()
        columns = self.preprocessing["base"]["weather_columns"]
        missing.loc[self.index[:4], columns] = np.nan
        self.assertTrue(np.isfinite(self.inputs(missing)).all())
        missing.loc[self.index, columns] = np.nan
        with self.assertRaisesRegex(ValueError, "No prediction weather"):
            self.inputs(missing)

    def test_saved_predictions_keep_missing_actuals_and_score_available_baselines(self):
        raw = self.raw.copy()
        raw.loc[self.index[0], "electricity_MW"] = np.nan
        raw.loc[self.index[1] - pd.Timedelta(hours=24), "electricity_MW"] = np.nan
        configuration = {**self.configuration, "model_files": ["test.keras"], "file_sha256": {}}
        model = SimpleNamespace(input_shape=(None, len(configuration["input_feature_columns"])),
            predict=lambda inputs, **kwargs: np.full((len(inputs), 1), 12000.))
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(model_dir=Path(directory), data_dir=Path(directory),
                history_dir=Path(directory), results_dir=Path(directory), weather_kind="observations")
            with patch("model_support.prediction.load_bundle", return_value=(configuration, self.preprocessing["base"], self.preprocessing)), \
                 patch("model_support.prediction.load_prediction_data", return_value=(raw, [], raw)), \
                 patch("keras.models.load_model", return_value=model), patch("builtins.print"):
                output = predict(args, self.index.min(), self.index.max() + pd.Timedelta(minutes=15))
            predictions = pd.read_csv(output / "predictions.csv")
            metrics = pd.read_csv(output / "metrics.csv").set_index("prediction")
            report = json.loads((output / "prediction_config.json").read_text())
            self.assertTrue(pd.isna(predictions.actual_MW.iloc[0]))
            self.assertTrue(pd.isna(predictions.previous_day.iloc[1]))
            self.assertTrue(np.isfinite(predictions.predicted_MW).all())
            self.assertEqual(metrics.loc["predicted_MW", "observations"], 95)
            self.assertEqual(metrics.loc["previous_day", "observations"], 94)
            self.assertEqual(metrics.loc["previous_week", "observations"], 95)
            self.assertEqual(report["consumption_gap_methods"], {"recent_measurement": 1})
        self.assertTrue(pd.isna(raw.loc[self.index[0], "electricity_MW"]))

    def test_later_dates_work_with_recent_history(self):
        shifted = self.raw.copy()
        shift = pd.Timedelta(days=120)
        shifted.index += shift
        self.assertTrue(np.isfinite(self.inputs(shifted, self.index + shift)).all())

    def test_utc_calendar_handles_daylight_saving_transition(self):
        time = pd.to_datetime(["2026-10-25T00:00Z", "2026-10-25T01:00Z"])
        calendar = calendar_features(time)
        self.assertAlmostEqual(calendar.hour_sin.iloc[0], calendar.hour_sin.iloc[1])
        self.assertAlmostEqual(calendar.hour_cos.iloc[0], calendar.hour_cos.iloc[1])


class ForecastPlaceNameTests(unittest.TestCase):

    def test_place_names_match_spaces_and_hyphens_ignoring_case(self):
        source = pd.DataFrame({"helsinki_temperature": [1.], "Tampere_wind": [2.], "Jyväskylä_humidity": [70.]})
        columns = ["Helsinki-Vantaa lentoasema_temperature", "Tampere-Pirkkala lentoasema_wind", "Jyväskylä lentoasema_humidity"]
        result = associate_forecast_stations(source, columns)
        self.assertEqual(list(result), columns)
        np.testing.assert_array_equal(result.to_numpy(), source.to_numpy())
        self.assertEqual(result.attrs["station_mapping"]["helsinki"], "Helsinki-Vantaa lentoasema")

    def test_full_name_takes_precedence_over_ambiguous_place(self):
        columns = ["Helsinki-Vantaa lentoasema_temperature", "Helsinki Kaisaniemi_temperature"]
        result = associate_forecast_stations(pd.DataFrame({"Helsinki Kaisaniemi_temperature": [1.]}), columns)
        self.assertEqual(list(result), [columns[1]])
        with self.assertRaisesRegex(ValueError, "Ambiguous forecast place Helsinki"):
            associate_forecast_stations(pd.DataFrame({"Helsinki_temperature": [1.]}), columns)

    def test_unknown_place_does_not_guess_a_nearby_station(self):
        with self.assertRaisesRegex(ValueError, "Unknown forecast place/station"):
            associate_forecast_stations(pd.DataFrame({"Espoo_temperature": [1.]}), ["Helsinki-Vantaa lentoasema_temperature"])

    def test_duplicate_aliases_for_the_same_variable_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Several forecast names"):
            associate_forecast_stations(pd.DataFrame({"Helsinki_temperature": [1.], "Helsinki-Vantaa lentoasema_temperature": [2.]}), ["Helsinki-Vantaa lentoasema_temperature"])

    def test_place_name_csv_associates_using_frozen_schema_without_history_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "forecast").mkdir()
            (root / "forecast/places.csv").write_text("Time,place_name,temperature,wind,humidity\n2026-01-02T00:00Z,Helsinki,1,2,70\n", encoding="utf-8")
            start = pd.Timestamp("2026-01-02T00:00Z")
            columns = [f"Helsinki-Vantaa lentoasema_{variable}" for variable in ["temperature", "wind", "humidity"]]
            raw, _, target = load_prediction_data(root, root / "absent", start, start + pd.Timedelta(hours=1), "forecast", columns)
            self.assertEqual(raw.loc[start, columns[0]], 1)
            self.assertEqual(target.attrs["station_mapping"], {"Helsinki": "Helsinki-Vantaa lentoasema"})


class InputExportTests(unittest.TestCase):

    def test_fingrid_exports_combine_and_off_grid_rows_stay_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.csv").write_text("startTime;Sähkönkulutus Suomessa\n2026-01-01T00:00:00.000Z;9000\n2026-01-01T00:15:05.000Z;9100\n", encoding="utf-8")
            (root / "b.csv").write_text("Time,electricity_MW\n2026-01-01T00:00Z,9200\n2026-01-01T00:30Z,9300\n", encoding="utf-8")
            with self.assertWarns(UserWarning):
                result, _ = read_electricity(root)
            self.assertEqual(result.iloc[0, 0], 9200)
            self.assertNotIn(pd.Timestamp("2026-01-01T00:15Z"), result.index)

    def test_fmi_station_name_and_hourly_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "export.csv").write_text("Havaintoasema,Vuosi,Kuukausi,Päivä,Aika [UTC],Lämpötilan keskiarvo [°C],Keskituulen nopeus [m/s],Suhteellisen kosteuden keskiarvo [%]\nStation,2026,1,1,00:00,1,2,70\n", encoding="utf-8")
            weather, _ = read_weather(root)
            index = pd.date_range("2026-01-01", periods=5, freq="15min", tz="UTC")
            aligned = align_weather(weather, index)
            np.testing.assert_array_equal(aligned.Station_temperature.iloc[:4], [1,1,1,1])
            self.assertTrue(pd.isna(aligned.Station_temperature.iloc[4]))

    def test_forecast_uses_only_issues_available_at_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "forecast.csv").write_text("Time,station_name,temperature,wind,humidity,forecast_issued_at\n2026-01-02T00:00Z,Station,1,2,70,2026-01-01T12:00Z\n2026-01-02T00:00Z,Station,99,2,70,2026-01-02T01:00Z\n", encoding="utf-8")
            result, _ = read_weather(root, issued_at=pd.Timestamp("2026-01-02T00:00Z"))
            self.assertEqual(result.Station_temperature.iloc[0], 1)

    def test_new_data_overrides_history_only_where_present(self):
        time = pd.date_range("2026-01-01", periods=2, freq="15min", tz="UTC")
        older = pd.DataFrame({"value": [1., 2.]}, index=time)
        newer = pd.DataFrame({"value": [3., np.nan]}, index=time)
        np.testing.assert_array_equal(merge_frames([older, newer]).value, [3,2])

    def test_timestamps_are_utc_and_not_rounded(self):
        self.assertEqual(timestamps(["2026-01-01T02:00:00+02:00"])[0], pd.Timestamp("2026-01-01T00:00Z"))
        with self.assertRaises(ValueError):
            timestamps(["2026-01-01T00:00:05Z"])

    def test_forecast_rejects_long_horizon(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            start = pd.Timestamp("2026-01-02T00:00Z")
            with self.assertRaisesRegex(ValueError, "up to 24 hours"):
                load_prediction_data(root, root / "absent", start, start + pd.Timedelta(hours=48), "forecast")

    def test_forecast_folder_cannot_replace_observations_and_vice_versa(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weather").mkdir()
            (root / "forecast").mkdir()
            header = "Time,Station_temperature,Station_wind,Station_humidity\n"
            (root / "weather/Station.csv").write_text(header + "2026-01-01T23:00Z,10,2,70\n2026-01-02T00:00Z,999,2,70\n", encoding="utf-8")
            (root / "forecast/Station.csv").write_text(header + "2026-01-01T23:00Z,500,2,70\n2026-01-02T00:00Z,20,2,70\n", encoding="utf-8")
            start = pd.Timestamp("2026-01-02T00:00Z")
            raw, sources, target = load_prediction_data(root, root / "absent", start, start + pd.Timedelta(hours=1), "forecast")
            self.assertEqual(raw.loc[start - pd.Timedelta(minutes=15), "Station_temperature"], 10)
            self.assertEqual(raw.loc[start, "Station_temperature"], 20)
            self.assertEqual(target.loc[start, "Station_temperature"], 20)
            self.assertIn(root / "forecast/Station.csv", sources)

    def test_forecast_mode_requires_forecast_folder_even_with_future_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weather").mkdir()
            (root / "weather/Station.csv").write_text("Time,Station_temperature\n2026-01-02T00:00Z,99\n", encoding="utf-8")
            start = pd.Timestamp("2026-01-02T00:00Z")
            with self.assertRaisesRegex(ValueError, "data/forecast/"):
                load_prediction_data(root, root / "absent", start, start + pd.Timedelta(hours=1), "forecast")

    def test_observation_mode_ignores_forecast_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weather").mkdir()
            (root / "forecast").mkdir()
            (root / "weather/Station.csv").write_text("Time,Station_temperature\n2026-01-02T00:00Z,10\n", encoding="utf-8")
            (root / "forecast/invalid.csv").write_text("This is not a weather export", encoding="utf-8")
            start = pd.Timestamp("2026-01-02T00:00Z")
            raw, sources, _ = load_prediction_data(root, root / "absent", start, start + pd.Timedelta(hours=1), "observations")
            self.assertEqual(raw.loc[start, "Station_temperature"], 10)
            self.assertNotIn(root / "forecast/invalid.csv", sources)

    def test_missing_forecast_values_do_not_fall_back_to_future_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weather").mkdir()
            (root / "forecast").mkdir()
            (root / "weather/Station.csv").write_text("Time,Station_temperature\n2026-01-02T00:00Z,99\n", encoding="utf-8")
            (root / "forecast/Station.csv").write_text("Time,Station_temperature\n2026-01-02T00:00Z,\n", encoding="utf-8")
            start = pd.Timestamp("2026-01-02T00:00Z")
            raw, _, _ = load_prediction_data(root, root / "absent", start, start + pd.Timedelta(hours=1), "forecast")
            self.assertTrue(pd.isna(raw.loc[start, "Station_temperature"]))


if __name__ == "__main__":
    unittest.main()
