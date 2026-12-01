# AI Technical physics project work

Electricity consumption prediction from weather data using Keras 3 with the PyTorch backend.

Requires Python 3.11 or newer. Run commands from the project root.

Create the environment and install dependencies (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the consumption CSV in `Data/electricity/` and weather CSVs in
`Data/weather/`. The electricity filename and date range are configured in
`Dataset.py`.

Generated data stays in `Data/processed_data/`: the combined
`electricity_and_weather.csv`, `prepared_data.npz`, and `preprocessing_objects.pkl`.
The preprocessing script itself remains at the project root.

Run the scripts in order:

```powershell
.\.venv\Scripts\python.exe Dataset.py
.\.venv\Scripts\python.exe data_preprocessing.py
.\.venv\Scripts\python.exe neural_network_prototype.py
```

`Dataset.py` displays a diagnostic plot by default; close it to let the script
finish saving the combined dataset. The training script selects the PyTorch
backend automatically.

`neural_network_prototype.py` trains only the combined history, weather, and
calendar model. Each run saves its model, metrics, history, validation predictions,
plots, and preprocessing snapshot in `models/<UTC timestamp>/`. Use `--seed` to
choose a random seed and `--epochs` to change the maximum number of epochs.

The network definition and training function are shared with the optional
comparison runner. Importing the network module does not start training.
Shared data-loading and output helpers are in `model_support/`.

In VS Code, select `.venv\Scripts\python.exe` as the Python interpreter.
You can optionally activate the environment with `.\.venv\Scripts\Activate.ps1`
and then use `python` directly.

The preprocessing script now adds consumption measurements exactly 24 and 168
elapsed UTC hours before each target timestamp. Rows without either historical
measurement are excluded from every experiment, so all methods use the same
training and validation observations. Weather imputation and scaling are fitted
only on the training period. The current chronological split is retained.

The optional `model_comparison/` package compares three baselines (training mean,
previous day, and previous week) with three networks:

- Weather and calendar features.
- Consumption history and calendar features.
- Consumption history, weather, and calendar features.

All networks use the same 128/64 hidden-layer architecture, learning rate, and
early stopping settings. The default comparison uses seed 42 and up to 50 epochs
per network. To compare several random seeds:

```powershell
.\.venv\Scripts\python.exe -m model_comparison --seeds 42 43 44
```

For a quick check of the complete workflow:

```powershell
.\.venv\Scripts\python.exe -m model_comparison --epochs 3 --verbose 0
```

Each comparison creates a separate `model_comparison/results/<UTC timestamp>/`
directory with:

- `comparison_summary.csv`: mean validation MAE/RMSE and variation across seeds.
- `metrics.csv`: per-run metrics, selected epoch, and training time.
- `validation_predictions.csv`: actual consumption and every method's predictions
  at identical UTC timestamps.
- `errors_by_period.csv`: errors by Finnish local month, weekday (Monday = 0),
  and hour; positive bias means overprediction.
- A `.keras` model, training history CSV, and loss plot for each network and seed.
- `comparison.png` and `prediction_example.png` for visual inspection.
- `run_config.json` and a copy of `preprocessing_objects.pkl` to preserve input
  feature order, preprocessing, seeds, package versions, and input file hashes.

Plots are saved automatically. Positive improvement percentages in the summary
mean lower MAE than the previous-day baseline. Standard deviation is undefined
for a single run. Short workflow checks are not meaningful accuracy benchmarks.

The main folders are:

```text
Data/
    electricity/             Downloaded consumption CSVs
    weather/                 Downloaded weather CSVs
    processed_data/          Generated datasets and preprocessing objects (ignored)
model_support/               Shared data loading and output helpers
model_comparison/            Comparison code
    results/                 Comparison outputs (ignored)
models/                      Combined-model training outputs (ignored)
```

Existing comparison results have been moved from `results/` into
`model_comparison/results/` without changing their contents. Paths to processed
data and default output folders are resolved relative to the project, rather
than the current working directory. Run the module command from the project root.

These experiments use observed weather at the target timestamp and historical
consumption. They are retrospective comparisons, not operational 24-hour-ahead
forecasts. A real forecast must use weather forecasts available at its issue
time, and consumption intervals that have already ended and been published.
The current validation period is development data; a separate, unused later
period is still needed for final testing.
