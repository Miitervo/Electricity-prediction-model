#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

import pandas as pd

from model_support.data import TRAINING_DATA_DIRECTORY, PROCESSED_DATA_DIRECTORY
from model_support.inputs import read_electricity, read_weather, align_weather

START = "2023-10-01 00:00"
END = "2026-11-01 00:00"

# ================================================================================================
# Combine training exports on the original 15-minute timeline
# ================================================================================================

def build_dataset(start=START, end=END):

    def boundary(value):
        value = pd.Timestamp(value)
        return value.tz_localize("Europe/Helsinki").tz_convert("UTC") if value.tzinfo is None else value.tz_convert("UTC")

    start, end = boundary(start), boundary(end)
    if end <= start:
        raise ValueError("Training end must be after its start.")
    electricity, _ = read_electricity(TRAINING_DATA_DIRECTORY / "electricity")
    weather, _ = read_weather(TRAINING_DATA_DIRECTORY / "weather")
    if electricity.empty or weather.empty:
        raise ValueError("Add training CSVs to training_data/electricity/ and training_data/weather/.")
    index = pd.date_range(start, end, freq="15min", inclusive="left", name="Time")
    stations = sorted({column.rsplit("_", 1)[0] for column in weather})
    columns = [f"{station}_{variable}" for station in stations for variable in ["temperature", "wind", "humidity"]]
    data = electricity.reindex(index).join(align_weather(weather, index).reindex(columns=columns))
    PROCESSED_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv")
    print("Combined training data:", data.shape, "saved to", PROCESSED_DATA_DIRECTORY)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine training CSV exports.")
    parser.add_argument("--start", default=START, help="Finnish local time unless a timezone is supplied.")
    parser.add_argument("--end", default=END)
    args = parser.parse_args()
    build_dataset(args.start, args.end)
