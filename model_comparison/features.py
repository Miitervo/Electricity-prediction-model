#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Feature engineering is shared with the normal training path.
# Keep these imports for existing comparison scripts and notebooks.
from model_support.features import (
    consumption_history, prepare_extra_features, prepare_feature_views, temperature_history
)
from model_support.inputs import associate_forecast_stations

import pandas as pd

# ================================================================================================
# Compare calendar/history inputs and three selected stations on identical prepared rows
# ================================================================================================

def prepare_input_comparison(prepared, views, stations):

    if len(stations) != 3:
        raise ValueError("Select exactly three weather stations.")
    weather = prepared["weather_columns"].tolist()
    aliases = pd.DataFrame(columns=[f"{name}_temperature" for name in stations])
    mapping = associate_forecast_stations(aliases, weather).attrs["station_mapping"]
    selected_stations = list(mapping.values())
    if len(set(selected_stations)) != 3:
        raise ValueError("Select three different weather stations.")

    full = views["temperature_and_consumption_history"]
    calendar = prepared["calendar_columns"].tolist()
    history = [column for column in full["columns"] if column.startswith("consumption_")]
    selected_weather = [column for column in full["columns"] if any(
        column in [f"{station}_{variable}" for variable in ["temperature", "wind", "humidity"]]
        or column.startswith(f"{station}_temperature_") for station in selected_stations
    )]
    selections = {
        "calendar_only": calendar,
        "history_calendar": history + calendar,
        "history_weather_calendar": full["columns"],
        "three_station_history_weather_calendar": history + calendar + selected_weather
    }
    for name, columns in selections.items():
        # Preserve the full model's feature order and its training-only preprocessing.
        columns = [column for column in full["columns"] if column in columns]
        indices = [full["columns"].index(column) for column in columns]
        views[name] = {"columns": columns, "train": full["train"][:, indices], "val": full["val"][:, indices]}
    return mapping
