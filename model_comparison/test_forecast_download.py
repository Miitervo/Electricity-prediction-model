#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fetch_forecasts import places_from_processed_data, parse_fmi_forecast, select_next_day, fetch_forecasts, main
from main import main as run_model
from model_support.prediction import load_prediction_data

# ================================================================================================
# Check provider selection, hourly coverage, and Finnish local-to-UTC conversion
# ================================================================================================

def forecast_html(times, values=None):

    values = values or [("1.2", "80", "3.4")] * len(times)
    header = "<tr><th>Ajankohta</th><th>Olosuhde</th><th>L&auml;mp&ouml;tila &deg;C</th><th>Kosteus %</th><th>Tuulen nopeus m/s</th><th>Puuska m/s</th></tr>"
    rows = "".join(f"<tr><td>{time}</td><td><img></td><td><b>{temperature}</b></td><td>{humidity}</td><td>{wind}</td><td>99</td></tr>"
                   for time, (temperature, humidity, wind) in zip(times, values))
    return "<h1>Suomen Ilmatieteen laitoksen lyhyt s&auml;&auml;ennuste</h1><table>" + header + rows + "</table>"


class ForecastDownloadTests(unittest.TestCase):

    def test_processed_station_columns_produce_unique_municipalities(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "processed.csv"
            path.write_text("Time,electricity_MW,Helsinki-Vantaa lentoasema_temperature,Helsinki-Vantaa lentoasema_wind,Jyväskylä lentoasema_humidity,Tampere-Pirkkala lentoasema_temperature\n", encoding="utf-8")
            self.assertEqual(places_from_processed_data(path), ["Helsinki", "Jyväskylä", "Tampere"])

    def test_empty_processed_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "weather station columns"):
                places_from_processed_data(path)

    def test_winter_conversion_and_mean_wind_not_gust(self):
        result = parse_fmi_forecast(forecast_html(["01.12.2026 18:00"]))
        self.assertEqual(result.index[0], pd.Timestamp("2026-12-01T16:00Z"))
        self.assertEqual(result.wind.iloc[0], 3.4)

    def test_summer_conversion_uses_daylight_saving_offset(self):
        result = parse_fmi_forecast(forecast_html(["01.07.2026 18:00"]))
        self.assertEqual(result.index[0], pd.Timestamp("2026-07-01T15:00Z"))

    def test_spring_transition_skips_nonexistent_local_hour(self):
        result = parse_fmi_forecast(forecast_html(["29.03.2026 02:00", "29.03.2026 04:00"]))
        self.assertEqual(result.index[1] - result.index[0], pd.Timedelta(hours=1))

    def test_autumn_repeated_hour_maps_to_distinct_utc_hours(self):
        result = parse_fmi_forecast(forecast_html(["25.10.2026 02:00", "25.10.2026 03:00", "25.10.2026 03:00", "25.10.2026 04:00"]))
        expected = pd.date_range("2026-10-24T23:00Z", periods=4, freq="h", name="Time")
        pd.testing.assert_index_equal(result.index, expected)

    def test_ambiguous_time_is_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "unambiguously convert"):
            parse_fmi_forecast(forecast_html(["25.10.2026 03:00"]))

    def test_met_norway_table_does_not_replace_fmi_values(self):
        html = forecast_html(["01.12.2026 18:00"])
        html += forecast_html(["01.12.2026 18:00"], [("99", "90", "9")]).replace("Suomen Ilmatieteen", "Norjan Ilmatieteen")
        self.assertEqual(parse_fmi_forecast(html).temperature.iloc[0], 1.2)

    def test_local_midnight_converts_to_previous_utc_date(self):
        result = parse_fmi_forecast(forecast_html(["01.01.2027 00:00"]))
        self.assertEqual(result.index[0], pd.Timestamp("2026-12-31T22:00Z"))

    def test_decimal_comma_and_unicode_minus(self):
        result = parse_fmi_forecast(forecast_html(["01.12.2026 18:00"], [("−1,2", "80,5", "3,4")]))
        np.testing.assert_allclose(result.iloc[0].to_numpy(), [-1.2, 80.5, 3.4])

    def test_requested_hourly_window_has_exactly_24_rows(self):
        time = pd.date_range("2026-12-01T00:00Z", periods=40, freq="h", name="Time")
        data = pd.DataFrame({"temperature": 1., "humidity": 80., "wind": 3.}, index=time)
        start = pd.Timestamp("2026-12-01T12:00Z")
        result = select_next_day(data, start)
        self.assertEqual(len(result), 24)
        self.assertEqual(result.index[-1], start + pd.Timedelta(hours=23))
        with self.assertRaisesRegex(ValueError, "complete hourly"):
            select_next_day(data.drop(index=start), start)

    def test_wrong_table_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "FMI forecast table"):
            parse_fmi_forecast("<h1>Other table</h1><table><tr><td>1</td></tr></table>")

    def test_failed_municipality_does_not_write_partial_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            existing = output / "existing.csv"
            existing.write_text("previous snapshot")
            html = forecast_html(["01.12.2026 18:00"])
            with patch("fetch_forecasts.download_page", side_effect=[(html, {}), ValueError("Download failed")]), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    main(["--places", "Kuopio", "Vaasa", "--output-dir", str(output), "--delay", "0"])
            self.assertEqual(stopped.exception.code, 2)
            self.assertEqual(list(output.glob("*.csv")), [existing])
            self.assertEqual(existing.read_text(), "previous snapshot")

    def test_callable_downloader_writes_complete_snapshot_and_window(self):
        with tempfile.TemporaryDirectory() as directory:
            fixed_now = pd.Timestamp("2026-12-01T16:15Z")
            times = pd.date_range("2026-12-01T16:00Z", periods=48, freq="h").tz_convert("Europe/Helsinki").strftime("%d.%m.%Y %H:%M").tolist()
            html = forecast_html(times)
            with patch("fetch_forecasts.utc_now", return_value=fixed_now), patch("fetch_forecasts.download_page", return_value=(html, {})), redirect_stdout(io.StringIO()):
                path = fetch_forecasts(["Kuopio", "Vaasa"], output_dir=directory, delay=0)
            data = pd.read_csv(path)
            metadata = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(len(data), 48)
            self.assertEqual(metadata["start_utc"], "2026-12-01T17:00:00+00:00")
            self.assertEqual(pd.to_datetime(data.forecast_issued_at, utc=True).iloc[0], fixed_now)
            self.assertEqual(data.groupby("place_name").size().to_dict(), {"Kuopio": 24, "Vaasa": 24})

    def test_historical_fetch_is_rejected_before_network_requests(self):
        with patch("fetch_forecasts.utc_now", return_value=pd.Timestamp("2026-12-01T16:15Z")), patch("fetch_forecasts.download_page") as download:
            with self.assertRaisesRegex(ValueError, "future whole UTC hour"):
                fetch_forecasts(["Kuopio"], start="2026-11-01")
            download.assert_not_called()


class MainForecastFetchTests(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.snapshot = self.root / "forecast/fresh.csv"
        self.snapshot.parent.mkdir()
        self.snapshot.write_text("Time,place_name,temperature,wind,humidity\n2026-12-01T17:00Z,Helsinki,1,2,70\n", encoding="utf-8")
        self.snapshot.with_suffix(".json").write_text(json.dumps({"start_utc": "2026-12-01T17:00:00+00:00"}))
        self.arguments = ["--predict", "--weather-kind", "forecast", "--fetch-forecast", "--data-dir", str(self.root), "--model-dir", str(self.root / "model")]

    def test_main_fetches_for_selected_model_and_uses_inferred_start(self):
        bundle = ({}, {"weather_columns": ["Helsinki-Vantaa lentoasema_temperature"]}, {})
        with patch("main.load_bundle", return_value=bundle) as load, patch("fetch_forecasts.fetch_forecasts", return_value=self.snapshot) as fetch, patch("model_support.prediction.predict", return_value="done") as predict:
            self.assertEqual(run_model(self.arguments), "done")
            load.assert_called_once_with(self.root / "model")
            fetch.assert_called_once_with(["Helsinki"], output_dir=self.root / "forecast", start=None)
            args, start, end = predict.call_args.args
            self.assertEqual(start, pd.Timestamp("2026-12-01T17:00Z"))
            self.assertEqual(end - start, pd.Timedelta(hours=24))
            self.assertEqual(args.fetched_forecast_file, self.snapshot)

    def test_explicit_start_and_shorter_duration_are_preserved(self):
        bundle = ({}, {"weather_columns": ["Helsinki-Vantaa lentoasema_temperature"]}, {})
        with patch("main.load_bundle", return_value=bundle), patch("fetch_forecasts.fetch_forecasts", return_value=self.snapshot) as fetch, patch("model_support.prediction.predict") as predict:
            run_model([*self.arguments, "--start", "2026-12-01T19:00+02:00", "--hours", "6"])
            self.assertEqual(fetch.call_args.kwargs["start"], pd.Timestamp("2026-12-01T17:00Z"))
            self.assertEqual(predict.call_args.args[2] - predict.call_args.args[1], pd.Timedelta(hours=6))

    def test_normal_prediction_does_not_fetch(self):
        with patch("fetch_forecasts.fetch_forecasts") as fetch, patch("model_support.prediction.predict"):
            run_model(["--predict", "--weather-kind", "forecast", "--start", "2026-12-01T17:00Z"])
            fetch.assert_not_called()

    def test_fetch_requires_forecast_prediction_mode(self):
        for arguments in [["--train", "--fetch-forecast"], ["--predict", "--fetch-forecast"]]:
            with self.subTest(arguments=arguments), patch("fetch_forecasts.fetch_forecasts") as fetch, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    run_model(arguments)
                self.assertEqual(stopped.exception.code, 2)
                fetch.assert_not_called()

    def test_invalid_fetch_periods_do_not_download(self):
        for suffix in [["--hours", "48"], ["--hours", "0"], ["--end", "2026-12-02"]]:
            with self.subTest(suffix=suffix), patch("fetch_forecasts.fetch_forecasts") as fetch, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    run_model([*self.arguments, *suffix])
                fetch.assert_not_called()

    def test_fetch_failure_stops_prediction(self):
        bundle = ({}, {"weather_columns": ["Helsinki-Vantaa lentoasema_temperature"]}, {})
        with patch("main.load_bundle", return_value=bundle), patch("fetch_forecasts.fetch_forecasts", side_effect=ValueError("Download failed")), patch("model_support.prediction.predict") as predict, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_model(self.arguments)
            predict.assert_not_called()

    def test_selected_snapshot_ignores_other_forecast_files(self):
        (self.snapshot.parent / "z_other.csv").write_text("Invalid old export", encoding="utf-8")
        start = pd.Timestamp("2026-12-01T17:00Z")
        raw, sources, target = load_prediction_data(self.root, self.root / "absent", start, start + pd.Timedelta(hours=1), "forecast",
            ["Helsinki-Vantaa lentoasema_temperature", "Helsinki-Vantaa lentoasema_wind", "Helsinki-Vantaa lentoasema_humidity"], forecast_file=self.snapshot)
        self.assertEqual(raw.loc[start, "Helsinki-Vantaa lentoasema_temperature"], 1)
        self.assertEqual(sources, [self.snapshot])


if __name__ == "__main__":
    unittest.main()
