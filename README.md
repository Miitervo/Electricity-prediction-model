# Electricity consumption prediction

Python 3.11+, Keras 3, and the PyTorch backend. Run commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, Conda (available, for example, through Miniconda) can be used to create and manage the Python environment. Replace env_name with your your chosen environment name.

```bash
conda create -n env_name python=3.12 pip
conda activate env_name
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

Fetch forecasts and predict the next 24 hours in one command:

```powershell
python main.py --predict --weather-kind forecast --fetch-forecast
```

`--fetch-forecast` downloads fresh FMI forecasts from Kilotavu for the selected
model's municipalities and uses the new snapshot for prediction. Without
`--start`, it selects the next whole UTC hour after downloading. Recent measured
history improves prediction accuracy. To download only, run
`python fetch_forecasts.py`; `--places Kuopio` checks a single municipality.

Supply **14 preceding days of measured consumption** in `data/electricity`, **72 preceding hours of observed weather data** in `data/weather/`, and forecasts for the requested 24 hours
in `data/forecast/`. Existing history can also come from `training_data/`;
new measurements override overlaps. Missing or delayed consumption is estimated
from past measurements; remaining missing inputs use frozen training medians.
Estimates are logged separately and never used as actual values for scoring.
Forecast place names such as `Helsinki` are matched to the model's station names automatically.
See [input formats and history requirements](data/README.md).

Outputs, processed inputs, predictions, optional accuracy metrics, and graphs go
in `predictions/<UTC timestamp>/`.

| Flag | Values / default | Purpose |
| --- | --- | --- |
| `--train` / `--predict` | Logical switches; choose one | Train models or run frozen prediction. |
| `--start` | UTC date/time; inferred when fetching | First prediction timestamp; required without `--fetch-forecast`. |
| `--end` | UTC date/time | Prediction end, excluded; alternative to `--hours`. |
| `--hours` | Positive integer; `24` | Prediction duration; forecasts allow up to 24 hours. |
| `--weather-kind` | `observations` (default) or `forecast` | Select observed weather or forecast inputs. |
| `--fetch-forecast` | Logical switch; off | Download before prediction; requires `--predict --weather-kind forecast`. |
| `--model-dir` | Folder; `models/frozen_combined/` | Select the frozen model bundle. |
| `--epochs` | Positive integer; `50` | Maximum training epochs. |
| `--no-early-stopping` | Logical switch; off | Run all epochs and save final weights. |
| `--seed` / `--seeds` | Integer(s); default `42 43 44` | Train one model or an ensemble. |

Logical switches take no value. See the [full flag reference](model_comparison/TESTING.md#command-line-flags)
for defaults, training dates, paths, and other options.

The model learns a standardized correction to yesterday's consumption from
individual-station weather, calendar, and temperature/consumption history.
The selected ensemble achieved about **255 MW MAE** on observed-weather development
validation; November is reserved for testing it. See [comparisons and checks](model_comparison/TESTING.md).
Generated data, models, prediction inputs, and results are ignored by Git.

Data credits, licences, and a reusable attribution statement: [DATA_SOURCES.md](DATA_SOURCES.md).
