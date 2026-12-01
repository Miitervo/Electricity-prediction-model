#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from model_support.data import PREDICTION_DATA_DIRECTORY, PROCESSED_DATA_DIRECTORY, LOCAL_TIMEZONE

SOURCE_URL = "https://kilotavu.com/ennuste.php"
USER_AGENT = "ElectricityPredictionResearch/1.0"

def utc_now():
    return pd.Timestamp.now(tz="UTC")

# ================================================================================================
# Discover municipality names from the station columns in the processed training dataset
# ================================================================================================

def places_from_processed_data(path):

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        columns = next(csv.reader(handle), [])
    return places_from_columns(columns)


def places_from_columns(columns):

    places = {
        re.split(r"[\s\-–—]", column.rsplit("_", 1)[0].strip(), maxsplit=1)[0]
        for column in columns if column.endswith(("_temperature", "_wind", "_humidity"))
    }
    if not places or "" in places:
        raise ValueError("Processed data has no recognizable weather station columns.")
    return sorted(places)

# ================================================================================================
# Parse the FMI table; the separate MET Norway table must not be mixed into these values
# ================================================================================================

class ForecastTables(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.heading = ""
        self.heading_parts = None
        self.rows = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "h1":
            self.heading_parts = []
        elif tag == "table":
            if self.rows is not None:
                raise ValueError("Unexpected nested forecast table.")
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in ["td", "th"] and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.heading_parts is not None:
            self.heading_parts.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "h1" and self.heading_parts is not None:
            self.heading = " ".join("".join(self.heading_parts).split())
            self.heading_parts = None
        elif tag in ["td", "th"] and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.rows is not None:
            self.tables.append((self.heading, self.rows))
            self.rows = None


def parse_fmi_forecast(html):

    parser = ForecastTables()
    parser.feed(html)
    tables = [rows for heading, rows in parser.tables if "suomen ilmatieteen laitoksen" in heading.casefold()]
    if len(tables) != 1 or len(tables[0]) < 2:
        raise ValueError("FMI forecast table was not found; the website layout may have changed.")
    rows = tables[0]
    headers = [header.casefold() for header in rows[0]]
    positions = {}
    for name, prefix in [("Time", "ajankohta"), ("temperature", "lämpötila"), ("humidity", "kosteus"), ("wind", "tuulen nopeus")]:
        found = [i for i, header in enumerate(headers) if header.startswith(prefix)]
        if len(found) != 1:
            raise ValueError(f"Missing or ambiguous {name} column in the FMI forecast table.")
        positions[name] = found[0]
    records = []
    for row in rows[1:]:
        if len(row) <= max(positions.values()):
            raise ValueError("Incomplete row in the FMI forecast table.")
        records.append({name: row[position] for name, position in positions.items()})
    frame = pd.DataFrame(records)
    local_times = pd.DatetimeIndex(pd.to_datetime(frame.pop("Time"), format="%d.%m.%Y %H:%M", errors="raise"))
    # Infer the repeated autumn hour only when both occurrences are present; never guess a fold.
    try:
        frame.index = local_times.tz_localize(LOCAL_TIMEZONE, ambiguous="infer", nonexistent="raise").tz_convert("UTC")
    except Exception as error:
        raise ValueError(f"Cannot unambiguously convert Finnish forecast times to UTC: {error}") from error
    frame.index.name = "Time"
    for column in frame:
        frame[column] = pd.to_numeric(frame[column].str.replace("−", "-", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Forecast timestamps must be chronological and unique after UTC conversion.")
    return frame


def select_next_day(frame, start):

    expected = pd.date_range(start, periods=24, freq="h", name="Time")
    selected = frame.reindex(expected)
    if not np.isfinite(selected.to_numpy(dtype=float)).all():
        raise ValueError("The page does not provide complete hourly temperature, humidity, and wind for the requested 24 hours.")
    if not selected.humidity.between(0, 100).all() or (selected.wind < 0).any():
        raise ValueError("Forecast humidity or mean wind speed is outside its expected range.")
    return selected

# ================================================================================================
# Fetch one page per municipality, then write a complete snapshot for frozen-model prediction
# ================================================================================================

def download_page(place, timeout):

    url = SOURCE_URL + "?" + urlencode({"paikka": place})
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=timeout) as response:
                raw = response.read()
                html = raw.decode(response.headers.get_content_charset() or "utf-8")
            returned_place = re.search(r"Ennuste paikkaan:\s*([^<\r\n]+)", html)
            if returned_place is None or unescape(returned_place[1]).strip().casefold() != place.strip().casefold():
                raise ValueError(f"The website did not confirm the requested municipality: {place}")
            return html, {"url": url, "html_sha256": hashlib.sha256(raw).hexdigest()}
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == 1 or isinstance(error, HTTPError) and error.code not in [429, 500, 502, 503, 504]:
                raise ValueError(f"Could not download forecast for {place}: {error}") from error
            time.sleep(1)


def fetch_forecasts(places, output_dir=PREDICTION_DATA_DIRECTORY / "forecast", start=None,
                    timeout=25., delay=.5):

    if not np.isfinite(timeout) or timeout <= 0 or not np.isfinite(delay) or delay < 0:
        raise ValueError("Timeout must be positive and delay must be nonnegative and finite.")
    places = list(dict.fromkeys(place.strip() for place in places))
    if not places or any(not place for place in places):
        raise ValueError("At least one nonempty municipality name is required.")
    output_dir = Path(output_dir)
    requested_start = pd.Timestamp(start) if start is not None else None
    if requested_start is not None:
        requested_start = requested_start.tz_localize("UTC") if requested_start.tzinfo is None else requested_start.tz_convert("UTC")
        if pd.isna(requested_start) or requested_start.value % pd.Timedelta(hours=1).value or requested_start < utc_now():
            raise ValueError("Start must be a future whole UTC hour; current pages cannot be used as historical forecasts.")
    frames, sources = {}, {}
    for i, place in enumerate(places):
        if i:
            time.sleep(delay)
        html, source = download_page(place, timeout)
        frames[place] = parse_fmi_forecast(html)
        sources[place] = source
        print(f"[{i + 1}/{len(places)}] {place}: {len(frames[place])} FMI forecast hours", flush=True)
    available_at = utc_now()
    start = requested_start if requested_start is not None else available_at.ceil("h")
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    if pd.isna(start) or start.value % pd.Timedelta(hours=1).value or start < available_at:
        raise ValueError("Start must be a whole UTC hour after downloading; current pages cannot be used as historical forecasts.")
    records = []
    for place, frame in frames.items():
        try:
            selected = select_next_day(frame, start).reset_index()
        except ValueError as error:
            raise ValueError(f"{place}: {error}") from error
        selected["Time"] = selected.Time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        selected.insert(1, "place_name", place)
        selected["forecast_issued_at"] = available_at.isoformat().replace("+00:00", "Z")
        records.append(selected)
    combined = pd.concat(records, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"kilotavu_{available_at.strftime('%Y%m%dT%H%M%S_%fZ')}.csv"
    temporary = path.with_suffix(".csv.tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(path)
    metadata = {
        "provider": "FMI forecast table on Kilotavu", "display_timezone": LOCAL_TIMEZONE,
        "available_at_utc": available_at.isoformat(), "start_utc": start.isoformat(),
        "end_utc_exclusive": (start + pd.Timedelta(hours=24)).isoformat(),
        "forecast_issued_at_meaning": "Conservative availability time: all pages downloaded. Underlying model issuance time is not exposed by the table.",
        "municipalities": places, "observations": len(combined), "sources": sources
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=4, ensure_ascii=False), encoding="utf-8")
    print("Saved:", path)
    print("24-hour UTC window:", start.isoformat(), "to", (start + pd.Timedelta(hours=24)).isoformat(), "(end excluded)")
    print(f"Prediction command: python main.py --predict --start {start.isoformat()} --hours 24 --weather-kind forecast")
    return path


def main(argv=None):

    parser = argparse.ArgumentParser(description="Download Kilotavu's FMI forecasts for all processed-data municipalities as a UTC CSV.")
    parser.add_argument("--processed-data", type=Path, default=PROCESSED_DATA_DIRECTORY / "electricity_and_weather.csv")
    parser.add_argument("--output-dir", type=Path, default=PREDICTION_DATA_DIRECTORY / "forecast")
    parser.add_argument("--places", nargs="+", help="Download only these municipalities instead of discovering all from processed data.")
    parser.add_argument("--start", help="Future whole-hour start, UTC unless an offset is supplied; default is the next whole hour after downloading.")
    parser.add_argument("--timeout", type=float, default=25.)
    parser.add_argument("--delay", type=float, default=.5, help="Seconds between municipality requests.")
    args = parser.parse_args(argv)
    try:
        places = list(dict.fromkeys(args.places)) if args.places else places_from_processed_data(args.processed_data)
        return fetch_forecasts(places, output_dir=args.output_dir, start=args.start,
                               timeout=args.timeout, delay=args.delay)
    except (ValueError, FileNotFoundError, UnicodeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
