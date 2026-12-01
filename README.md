# Electricity consumption prediction

Python 3.11+, Keras 3, and the PyTorch backend. Run commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Historical training CSVs live in `training_data/electricity/` and
`training_data/weather/`. Put new consumption CSVs in `data/electricity/`, weather
observations in `data/weather/`, and weather forecasts in `data/forecast/`.
Each folder can contain multiple station/period files; standard Fingrid/FMI
exports do not require specific filenames.

Train a three-seed ensemble, automatically combining and preprocessing training data:

```powershell
python main.py --train
```

New models and frozen preprocessing bundles are saved under `models/<UTC timestamp>/`.
To run every requested epoch and save the final weights:

```powershell
python main.py --train --epochs 50 --no-early-stopping
```

The previously selected frozen ensemble is ready at `models/frozen_combined/`.
Drop November exports into `data/`, then run:

```powershell
python main.py --predict --start 2026-11-01 --end 2026-12-01
```

Prediction boundaries are UTC, with the end excluded. Processing is automatic;
the frozen models/scalers are loaded without retraining. Available October
history is read from `training_data/`. November evaluation uses observed weather
and actual consumption history updated for each daily 24-hour prediction.

For a future 24-hour prediction from weather forecasts:

```powershell
python main.py --predict --start 2027-03-01 --hours 24 --weather-kind forecast
```

Supply **14 preceding days of measured consumption**, **72 preceding hours of
observed weather** in `data/weather/`, and forecasts for the requested 24 hours
in `data/forecast/`. Existing history can also come from `training_data/`;
new measurements override overlaps. Gaps in essential consumption inputs cause an error.
Forecast place names such as `Helsinki` are matched to the model's station names automatically.
See [input formats and history requirements](data/README.md).

Outputs, processed inputs, predictions, optional accuracy metrics, and graphs go
in `predictions/<UTC timestamp>/`.

| Flag | Type / possible values | Default | Explanation |
| --- | --- | --- | --- |
| `--train` | Logical switch | Off | Prepare training data and train models. |
| `--predict` | Logical switch | Off | Load a frozen bundle and process prediction inputs. |
| `--epochs` | Positive integer | `50` | Maximum training epochs; exact count with early stopping disabled. |
| `--no-early-stopping` | Logical switch | Off | Train all epochs and save final-epoch weights. Otherwise, stop after 10 epochs without validation-MSE improvement and restore the best weights. |
| `--batch-size` | Positive integer | `128` | Training samples per batch. |
| `--seeds` | One or more unique integers, `0`–`4294967295` | `42 43 44` | Train models whose predictions are averaged. |
| `--seed` | Integer, `0`–`4294967295` | Unset | Train one model instead of the default ensemble. |
| `--reuse-prepared` | Logical switch | Off | Train from existing prepared arrays instead of rebuilding them. |
| `--train-start` | Finnish local date/time | `2023-10-01 00:00` | Start of the training/validation data period. |
| `--train-end` | Finnish local date/time | `2026-11-01 00:00` | End of that data period, excluded. |
| `--train-cutoff` | Finnish local date/time | `2026-04-01 00:00` | Split between training and validation. |
| `--start` | UTC date/time or explicit timezone offset | Required for prediction | First prediction timestamp, on a 15-minute boundary. |
| `--end` | UTC date/time or explicit timezone offset | Start + duration | Prediction end, excluded; alternative to `--hours`. |
| `--hours` | Positive integer | `24` | Prediction duration; forecast mode allows up to 24 hours. |
| `--weather-kind` | `observations` or `forecast` | `observations` | Use `weather/` or `forecast/` for the predicted period. |
| `--model-dir` | Folder path | `models/frozen_combined/` | Frozen bundle used for prediction. |
| `--data-dir` | Folder path | `data/` | Root of the electricity, weather, and forecast input folders. |
| `--history-dir` | Folder path | `training_data/` | Archive supplying available earlier measurements. |
| `--results-dir` | Folder path | `models/` for training; `predictions/` for prediction | Parent folder for timestamped output runs. |
| `--verbose` | `0`, `1`, or `2` | `2` | Training output: silent, progress bar, or one line per epoch. |
| `--help` / `-h` | Logical switch | Off | Show command-line help. |

Logical switches take no value: include the flag to enable it. Choose exactly
one of `--train` and `--predict`; `--seed`/`--seeds` and `--end`/`--hours` are also
mutually exclusive. Training date flags apply when rebuilding data;
`--reuse-prepared` keeps the dates already stored in the prepared arrays.

The model learns a standardized correction to yesterday's consumption from
individual-station weather, calendar, and temperature/consumption history.
The selected ensemble achieved about **255 MW MAE** on observed-weather development
validation; November is reserved for testing it. See [comparisons and checks](model_comparison/TESTING.md).
Generated data, models, prediction inputs, and results are ignored by Git.
