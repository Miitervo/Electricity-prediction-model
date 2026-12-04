# Prediction inputs

Use separate folders for consumption, weather observations, and weather forecasts:

```text
data/
  electricity/  # measured consumption
  weather/      # observed weather, with one or more files per station
  forecast/     # weather forecasts, with one or more files per station
```

Run `main.py --predict` from the project root; no manual preprocessing is needed.
All timestamps are interpreted as UTC
unless they contain an explicit offset. Calendar features use Finnish local time.

For prediction starting at time **T**, the recommended coverage is:

| Folder | Data | Required period |
| --- | --- | --- |
| `electricity/` | Measured consumption, 15-minute intervals, MW | T − 14 days through T (excluding T) |
| `weather/` | Observed station weather | T − 72 hours through T (excluding T) |
| `forecast/` | Weather forecasts | T through the prediction end (excluded) |

The loader also reads existing `training_data/electricity/` and
`training_data/weather/`, so October history need not be copied for November.
For a later date, add the recent measurements here. `--history-dir` selects
another archive. Incomplete or delayed measurements no longer stop prediction.

The model uses consumption lags at 24/48/72/168/336 hours and consumption averages
ending 24 hours before each target. It uses temperature lags/averages up to
72 hours. Missing consumption inputs first use the last measurement within one
hour, then the same UTC quarter-hour 1, 2, 7, or 14 days earlier, then the last
measurement within 24 hours. Only earlier measured values are used; estimates
are never chained. Remaining missing consumption/weather features use the
saved training medians, without retraining. Temperature averages still require
75% coverage; otherwise that feature uses its saved median.

This also handles a delayed live consumption feed. Missing actual consumption
stays missing for scoring and plotting. Each run saves input estimates and their
sources in `processed_data/consumption_gap_fills.csv`, the resulting history in
`processed_data/consumption_history.csv`, and feature-imputation counts in
`prediction_config.json`. Long gaps or missing whole history periods can run
using median features, but predictions become less reliable. Empty weather
periods, missing station columns, and invalid formats still need correcting.

Standard Fingrid consumption exports and FMI observation downloads are read
directly. Hourly weather values are held for at most 45 minutes to match the
15-minute prediction grid. Multiple files can cover different periods; new
nonmissing values override the training archive. Within a folder, files are read
alphabetically and later files override overlaps.

Normalized consumption CSVs are also supported:

```csv
Time,electricity_MW
2027-02-28T23:45:00Z,10000
```

For forecasts, put files in `forecast/` and use `--weather-kind forecast`.
To fetch current FMI forecasts from [Kilotavu](https://kilotavu.com/ennuste.php?paikka=Kuopio)
and predict in one command:

```powershell
python main.py --predict --weather-kind forecast --fetch-forecast
```

Main uses municipality names from the selected frozen model, saves a combined
UTC CSV and source metadata in `forecast/`, then predicts using that exact
snapshot. Older files remain available but do not override the new snapshot.
Without `--start`, the prediction window starts at the next whole UTC hour after
downloading. An explicit `--start` must be a future whole hour. Use `--hours` for
a shorter horizon; `--end` requires an explicit `--start`. Supply recent measured
consumption and observed weather when available; gaps use the fallbacks above.

For download only, run `python fetch_forecasts.py`. The standalone script derives
municipalities from `training_data/processed_data/electricity_and_weather.csv`;
`--places Kuopio` limits locations and `--processed-data` selects another CSV.
Finnish local times are converted to UTC with daylight-saving handling. No
additional Python packages are needed.

The downloader uses the FMI table, not the separate MET Norway table. The
`forecast_issued_at` field conservatively records retrieval time because the
table does not expose the underlying model's issuance time. Keep these snapshots
to build a forecast archive; the script cannot retrieve past forecasts. The
existing prediction pipeline holds hourly forecasts for the 15-minute grid.

Names can be full station names or the first part before a space or dash:
`Helsinki` matches `Helsinki-Vantaa lentoasema`, and `Tampere` matches
`Tampere-Pirkkala lentoasema`. Matching ignores case. If several model stations
share a short name, use the full station name. Associations are saved in the
prediction report.

A normalized forecast CSV can contain many places:

```csv
Time,place_name,temperature,wind,humidity,forecast_issued_at
2027-03-01T00:00:00Z,Helsinki,-1.2,3.4,81,2027-02-28T18:00:00Z
```

Temperature is °C, wind m/s, and humidity %. Include every model station/variable;
the row above is only a format example. Alternatively, use wide columns such as
`Helsinki_temperature`, `_wind`, and `_humidity`, alongside `Time`.
Keep historical observations in `weather/` and forecasts in `forecast/`.
In forecast mode, observations are used only before T; target-period weather
comes exclusively from `forecast/`, regardless of overlaps or filenames.
Forecast API-specific exports may need conversion to this format.

Supply forecasts available when the prediction starts, not later revisions.
The optional `forecast_issued_at` column filters out issues after the start.
Forecast mode accepts a single horizon of up to 24 hours and excludes future
consumption from its inputs. Actual consumption during that horizon is optional
and is used only for scoring.

For November evaluation, put observation exports for the whole month in
`weather/` and actual November consumption in `electricity/`; `forecast/` is
unused in observation mode. Consumption supplies scores and measured history for
later daily predictions. Model predictions are never fed back as consumption
history. Baseline metrics use only available measured lag values; check their
observation counts when comparing scores. Prepared inputs and reports are saved under `predictions/`, leaving the
frozen model and its preprocessing files unchanged.

For source credits and reuse notices, see [data attribution and licences](../DATA_SOURCES.md).
