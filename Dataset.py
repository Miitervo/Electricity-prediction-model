#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

from model_support.data import PROJECT_DIRECTORY, PROCESSED_DATA_DIRECTORY

TESTMODE = True
PRINT_DETAILED_WEATHER_REPORT = True

SAVE_DATA = True

# ================================================================================================
# Load electricity consumption
# ================================================================================================

# Expected time interval in Finnish local time
start_local = pd.Timestamp(
    "2023-10-01 00:00",
    tz="Europe/Helsinki"
)

end_local = pd.Timestamp(
    "2026-11-01 00:00",
    tz="Europe/Helsinki"
)

# Convert to UTC
start_utc = start_local.tz_convert("UTC")
end_utc = end_local.tz_convert("UTC")

# Expected 15-minute timestamps
expected_index = pd.date_range(
    start=start_utc,
    end=end_utc,
    freq="15min",
    inclusive="left"
)

# Load the data
electricity_file = PROJECT_DIRECTORY / "Data/electricity/124_2023-10-01T0000_2026-11-01T0000.csv"

electricity = pd.read_csv(electricity_file, sep=";")

electricity["startTime"] = pd.to_datetime(
    electricity["startTime"], utc=True
)

electricity["endTime"] = pd.to_datetime(
    electricity["endTime"], utc=True
)

electricity = electricity.rename(columns={
    "Sähkönkulutus Suomessa": "electricity_MW"
})

# Set beginning of each 15-minute interval as index
electricity = electricity.set_index("startTime")

electricity = electricity.sort_index()

# Check duplicate timestamps before reindexing
if electricity.index.has_duplicates:
    raise ValueError("Duplicate electricity timestamps detected!")

# Check unexpected timestamps before reindexing
unexpected = electricity.index.difference(expected_index)

if len(unexpected) > 0:
    print("WARNING: Unexpected electricity timestamps:")
    print(unexpected)

# Keep only the electricity consumption column
electricity = electricity[["electricity_MW"]]

# Align electricity data with the expected timeline
# First check for missing timestamps
missing_timestamps = expected_index.difference(electricity.index)
# Missing timestamps will automatically become NaN
electricity = electricity.reindex(expected_index)

print(electricity.head())
print("Electricity dataset shape:", electricity.shape)

# ================================================================================================
# Load wheather data
# ================================================================================================

weather_files = sorted((PROJECT_DIRECTORY / "Data/weather").glob("*.csv"))

# Common timeline based on electricity measurements
common_index = electricity.index

weather_stations = []

for file in weather_files:

    print("\n Processing:", file)

    weather = pd.read_csv(file)

    # Construct UTC timestamp
    weather["Time"] = pd.to_datetime(
        weather["Vuosi"].astype(str) + "-" +
        weather["Kuukausi"].astype(str) + "-" +
        weather["Päivä"].astype(str) + " " +
        weather["Aika [UTC]"].astype(str),
        utc=True
    )

    # Select relevant weather variables
    weather = weather[[
        "Time",
        "Lämpötilan keskiarvo [°C]",
        "Keskituulen nopeus [m/s]",
        "Suhteellisen kosteuden keskiarvo [%]"
    ]]

    # Rename columns
    # Extract station name from file name
    station_name = os.path.basename(file).split("_")[0]

    weather = weather.rename(columns={
        "Lämpötilan keskiarvo [°C]":
            station_name + "_temperature",

        "Keskituulen nopeus [m/s]":
            station_name + "_wind",

        "Suhteellisen kosteuden keskiarvo [%]":
            station_name + "_humidity"
    })

    # Set timestamp as index
    weather = weather.set_index("Time").sort_index()

    # Remove duplicate timestamps, if any
    weather = weather[~weather.index.duplicated(keep="last")]
    
    # Check missing weather measurements
    missing_values = weather.isna().sum()

    if missing_values.sum() > 0:
        print(f"\nMissing weather measurements in {station_name}:")
        print(missing_values[missing_values > 0])
    
    # Align to electricity timestamps
    # Forward fill at most 45 minutes, otherwise set as NaN
    weather = weather.reindex(common_index, method="ffill", tolerance=pd.Timedelta("45min"))
    weather_stations.append(weather)

# Combine all weather stations
weather_all = pd.concat(weather_stations, axis=1)

# Check that each weather station is included only once
if not weather_all.columns.is_unique:
    raise ValueError("Duplicate weather stations detected!")

print(weather_all.head())
print(weather_all.shape)

# ================================================================================================
# Combining the data
# ================================================================================================

data = electricity.join(weather_all, how="left")

print(data.head())

print("Dataset shape:", data.shape)

# ================================================================================================
# Optionally verify the data
# ================================================================================================

if TESTMODE:
    print("---------------------------------------------------------------")
    print("Test mode: verifying the dataset")
    print("---------------------------------------------------------------")
    
    # Verify electricity data:
    print("\n------------------Electricity data------------------")
    
    # Check for duplicate timestamps
    duplicates = electricity.index[electricity.index.duplicated()]
    print("\nDuplicate timestamps:", len(duplicates))
    
    # Check missing timestamps by comparing to the expected timestamps
    print("Expected timestamps:", len(expected_index))
    print("Actual timestamps:", electricity.count())
    print("Missing timestamps:", len(missing_timestamps))

    # Find consecutive missing electricity observations

    missing = electricity["electricity_MW"].isna()

    groups = missing.ne(missing.shift()).cumsum()

    missing_periods = (
        electricity[missing]
        .groupby(groups[missing])
        .agg(
            start=("electricity_MW", lambda x: x.index[0]),
            end=("electricity_MW", lambda x: x.index[-1]),
            observations=("electricity_MW", "size")
            )
        )
    
    missing_periods["duration_minutes"] = (
        missing_periods["observations"] * 15
        )
    
    missing_periods = missing_periods.sort_values(
        "observations",
        ascending=False
        )
    
    print("\nLongest missing electricity periods:")
    print(missing_periods.head(10))
        
     
    # Verify the weather data
    print("\n------------------Weather data------------------")
    
    print("\n------------------Missing weather data by station------------------")

    for station in weather_stations:

        station_name = station.columns[0].rsplit("_", 1)[0]
        
        print(f"\nStation: {station_name}")
        print("---------------------------------------------")
        
        for column in station.columns:
            
            missing_count = station[column].isna().sum()
            total_count = len(station)
            missing_percentage = missing_count / total_count * 100
            
            print(
                f"{column}: "
                f"{missing_count} missing observations "
                f"({missing_percentage:.2f} %)"
                )
            
            # Expected hourly timestamps
            expected_weather_index = pd.date_range(
                start=start_utc,
                end=end_utc,
                freq="1h",
                inclusive="left"
                )
        # Check whether all weather variables are missing simultaneously
        all_missing = station.isna().all(axis=1)

        # Check whether only some variables are missing
        partially_missing = station.isna().any(axis=1) & ~all_missing
    
        print("Timestamps where all variables are missing:", all_missing.sum())
        print("Timestamps where only some variables are missing:", partially_missing.sum())
        
        
        # Read original weather file for timestamp verification
        file = next(
            f for f in weather_files
            if os.path.basename(f).split("_")[0] == station_name
        )

        w = pd.read_csv(file)

        w["Time"] = pd.to_datetime(
            w["Vuosi"].astype(str) + "-" +
            w["Kuukausi"].astype(str) + "-" +
            w["Päivä"].astype(str) + " " +
            w["Aika [UTC]"].astype(str),
            utc=True
        )

        timestamps = pd.DatetimeIndex(w["Time"])

        # Check missing timestamps in original weather file
        missing_original = expected_weather_index.difference(timestamps)

        # Check missing timestamps after alignment
        missing_aligned = station.index[all_missing]

        # Expand missing hourly timestamps into 15-minute timestamps
        expected_missing_15min = pd.DatetimeIndex([
            t + pd.Timedelta(minutes=m)
            for t in missing_original
            for m in [0, 15, 30, 45]
        ])

        explained_missing = missing_aligned.intersection(
            expected_missing_15min
        )

        print("Missing original hourly timestamps:", len(missing_original))
        print("Missing aligned 15-minute observations:", len(missing_aligned))
        print("Missing aligned observations explained by original gaps:", len(explained_missing))
        print("Unexplained missing aligned observations:", len(missing_aligned)
              - len(explained_missing))
             
                    
    # Check missing weather values after combining
    print("\n------------------Combined weather data------------------")
    
    # Check timestamps where all stations are missing
    all_stations_missing = weather_all.isna().all(axis=1)

    print("\nTimestamps where all weather stations are missing:", all_stations_missing.sum())
                    
    # Missing data percentages for each variable
    missing_percent = weather_all.isna().mean() * 100
                    
    print("\nMissing data percentages:")
    print(missing_percent.sort_values(ascending=False))
    
    print("\nTotal missing weather values:", weather_all.isna().sum().sum())
    
    # Check weather dataset dimensions
    print("\nNumber of rows:", len(weather_all))
    print("Number of columns:", len(weather_all.columns))

    # Check time range
    print("Start:", weather_all.index.min())
    print("End:", weather_all.index.max())
    
    #
    print("Weather columns:", len(weather_all.columns))
    print("Electricity columns:", len(electricity.columns))
    print("Total columns:", len(data.columns))

    print("\nWeather stations:")
    print(weather_all.columns.tolist())
    

    
    # Visualization of one week of electricity consumption
    plt.figure(figsize=(14, 5))

    week_start = data.index[0]
    week_end = week_start + pd.Timedelta(days=7)

    week_data = data.loc[week_start:week_end]

    plt.plot(
        week_data.index,
        week_data["electricity_MW"],
        linewidth=1
        )
    
    plt.ylabel("Electricity consumption (MW)")
    plt.xlabel("Time (UTC)")
    plt.title("Electricity consumption during first week")
    plt.grid()
    plt.show()
    
# ================================================================================================
# Save the data as csv
# ================================================================================================
    
if SAVE_DATA:
    PROCESSED_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv")
