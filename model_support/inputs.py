#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

WEATHER_NAMES = {
    "Lämpötilan keskiarvo [°C]": "temperature",
    "Keskituulen nopeus [m/s]": "wind",
    "Suhteellisen kosteuden keskiarvo [%]": "humidity"
}
INTERVAL = pd.Timedelta(minutes=15)

# ================================================================================================
# Read Fingrid/FMI exports or normalized forecast CSVs, retaining their UTC timestamps
# ================================================================================================

def numeric(values):

    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce")
    return pd.to_numeric(values.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def read_csv(path):

    frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    return frame


def timestamps(values, require_grid=True):

    result = pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="raise", format="mixed")).as_unit("ns")
    if result.hasnans or (require_grid and (result.asi8 % INTERVAL.value != 0).any()):
        raise ValueError("Timestamps must be valid UTC times on the 15-minute grid.")
    return result


def time_column(frame, require_grid=True):

    for column in ["Time", "timestamp", "startTime"]:
        if column in frame:
            return timestamps(frame[column], require_grid)
    raise ValueError("Expected a Time, timestamp, or startTime column.")


def clean(frame):

    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.apply(numeric)
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Input measurements must be finite or missing.")
    frame.index.name = "Time"
    return frame


def merge_frames(frames):

    result = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="Time"))
    for frame in frames:
        # Later files/folders override overlaps with their nonmissing measurements.
        result = frame.combine_first(result)
    return result.sort_index()


def read_electricity(directory, warn_off_grid=True):

    frames, files = [], sorted(Path(directory).glob("*.csv"))
    for path in files:
        frame = read_csv(path)
        target = next((name for name in ["electricity_MW", "Sähkönkulutus Suomessa"] if name in frame), None)
        if target is None:
            raise ValueError(f"Missing electricity_MW or Fingrid consumption column: {path.name}")
        values = pd.DataFrame({"electricity_MW": numeric(frame[target]).to_numpy()}, index=time_column(frame, require_grid=False))
        on_grid = values.index.asi8 % INTERVAL.value == 0
        if not on_grid.all():
            if warn_off_grid:
                warnings.warn(f"Ignoring {int((~on_grid).sum())} off-grid consumption timestamps in {path.name}; missing intervals remain unmeasured.", stacklevel=2)
            values = values.loc[on_grid]
        if values.index.has_duplicates:
            raise ValueError(f"Duplicate consumption timestamps in {path.name}")
        frames.append(clean(values))
    return merge_frames(frames), files


def read_weather(directory, issued_at=None):

    directory = Path(directory)
    frames, files = [], [directory] if directory.is_file() else sorted(directory.glob("*.csv"))
    for path in files:
        frame = read_csv(path)
        if "forecast_issued_at" in frame:
            if issued_at is None:
                raise ValueError("Forecast exports require forecast mode and an issue time.")
            issue = pd.to_datetime(frame.forecast_issued_at, utc=True, errors="raise", format="mixed")
            if issue.isna().any():
                raise ValueError(f"Invalid forecast issue timestamps: {path.name}")
            frame["forecast_issued_at"] = issue
            frame = frame.loc[issue <= issued_at].copy()
            frame = frame.sort_values("forecast_issued_at")
        if frame.empty:
            continue
        if {"Vuosi", "Kuukausi", "Päivä", "Aika [UTC]"}.issubset(frame):
            time = timestamps(frame.Vuosi.astype(str) + "-" + frame.Kuukausi.astype(str) + "-" +
                              frame["Päivä"].astype(str) + " " + frame["Aika [UTC]"])
            if not set(WEATHER_NAMES).issubset(frame):
                raise ValueError(f"Missing FMI temperature, wind, or humidity columns: {path.name}")
            names = frame["Havaintoasema"].astype(str).str.strip() if "Havaintoasema" in frame else pd.Series(path.stem.split("_")[0], index=frame.index)
            values = frame[list(WEATHER_NAMES)].rename(columns=WEATHER_NAMES)
        else:
            time = time_column(frame)
            names = next((frame[column].astype(str).str.strip() for column in ["station_name", "station", "place_name", "place", "location"] if column in frame), None)
            if names is None and not any(column.endswith(("_temperature", "_wind", "_humidity")) for column in frame):
                names = pd.Series(path.stem.split("_")[0], index=frame.index)
            values = frame[[c for c in frame if c in ["temperature", "wind", "humidity"] or c.endswith(("_temperature", "_wind", "_humidity"))]]
        if names is None:
            values = values.copy()
            values.index = time
            frames.append(clean(values))
        else:
            for name in names.unique():
                selected = names.eq(name).to_numpy()
                station = values.loc[selected].copy()
                station.index = time[selected]
                station.columns = [f"{name}_{column}" for column in station]
                frames.append(clean(station))
    return merge_frames(frames), files


def align_weather(weather, index):

    if weather.empty:
        return pd.DataFrame(index=index)
    return weather.reindex(index, method="ffill", tolerance=pd.Timedelta(minutes=45))

# ================================================================================================
# Associate forecast place names with the station names stored in the frozen input schema
# ================================================================================================

def associate_forecast_stations(forecast, weather_columns):

    def place_name(value):
        return re.split(r"[\s\-–—]", value.strip(), maxsplit=1)[0].casefold()

    stations = sorted({column.rsplit("_", 1)[0] for column in weather_columns})
    exact, places = {}, {}
    for station in stations:
        exact.setdefault(station.casefold(), []).append(station)
        places.setdefault(place_name(station), []).append(station)
    mapping = {}
    for name in dict.fromkeys(column.rsplit("_", 1)[0] for column in forecast):
        candidates = exact.get(name.strip().casefold(), places.get(place_name(name), []))
        if not candidates:
            raise ValueError(f"Unknown forecast place/station: {name}. Use a trained station name or its first word/hyphen prefix.")
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous forecast place {name}: {', '.join(candidates)}. Use a full station name.")
        mapping[name] = candidates[0]
    renamed = [f"{mapping[column.rsplit('_', 1)[0]]}_{column.rsplit('_', 1)[1]}" for column in forecast]
    if len(renamed) != len(set(renamed)):
        raise ValueError("Several forecast names map to the same station/variable. Use one name per station.")
    result = forecast.copy()
    result.columns = renamed
    result.attrs["station_mapping"] = mapping
    return result
