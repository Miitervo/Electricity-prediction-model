# Model comparisons

Run from the project root with `.venv` active. Comparisons reuse the shared
network and training code.

```powershell
# Original input-feature comparisons (raw consumption target)
python -m model_comparison --seeds 42 43 44

# Target scaling, residual prediction, and temperature history
python -m model_comparison.improvements --seeds 42 43 44

# Network settings, consumption history, and station averaging
python -m model_comparison.improvements --stage tuning --base scaled_residual_temperature_history --seeds 42 43 44

# Station and input comparisons, each using three-seed ensembles
python -m model_comparison.improvements --stage inputs
```

The `inputs` stage trains four variants with seeds **42, 43, 44**, using the same
prepared training/validation rows and the selected network settings. The default
three stations are **Helsinki-Vantaa, Kuopio and Rovaniemi**. Change them with
`--stations "Helsinki-Vantaa" "Kuopio" "Rovaniemi"`; full station names also work.
Exactly three different stations and three seeds are required.

Each run saves two graph sets:

| Folder within the run | Compared ensembles |
| --- | --- |
| `station_comparison/` | All stations versus the three selected stations; both keep calendar and full consumption history. |
| `input_comparison/` | Calendar only; calendar + consumption history; calendar + consumption history + weather. |

Each folder contains `prediction_example.png` for the first validation week,
`comparison.png` with MAE bars over the **entire validation period**, and a
`comparison_summary.csv`. Actual consumption is blue; the following colors match
the model lines and MAE bars. Previous-day and previous-week baselines remain in
the CSV reports but are omitted from these graphs. The bar values
are errors of the averaged predictions, rather than averages of individual seed
errors. Seed predictions, ensemble membership, station mapping, and feature
lists are saved in the run's CSV/JSON files.

Calendar-only predicts scaled consumption directly, without access to any
consumption baseline. The other variants use scaled residuals and all selected
consumption lags/averages. Weather variants also include temperature history;
the three-station variant excludes weather and temperature history from every
other station. These runs use the existing development validation period, not
the November frozen prediction files. Add `--epochs 1` for a workflow check;
use the default epoch budget for model comparisons.

Improvement runs accept `--variants` to limit experiments and `--reference-run`
to reuse a verified reference in the `core` and `tuning` stages.
Add `--epochs 1 --seeds 42` for a quick workflow check of those stages.

Run the temporal-feature, training-statistics, and saved-model checks:

```powershell
python -m unittest model_comparison.test_improvements model_comparison.test_prediction model_comparison.test_forecast_download model_comparison.test_input_comparison
```

Outputs are saved under `results/`, with improvement runs in `results/improvements/`.
MAE/RMSE use MW; MSE plots use MW². For scaled targets, raw history columns
`loss`/`mse`/`mae` use scaled units. Evaluation uses observed-weather development
validation, not an independent final test.

Frozen prediction checks cover consumption gaps, delayed feeds, missing weather,
saved-median fallbacks, and exclusion of future consumption. Input estimates are
saved separately from actual targets; baseline metrics can have fewer scored
observations when their measured lag values are missing. See
[input fallback rules](../data/README.md).

## Command-line flags

Full reference for `main.py` (comparison commands above have their own `--help`).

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
| `--start` | UTC date/time or explicit timezone offset | Required unless fetching | First prediction timestamp, on a 15-minute boundary; fetching requires a future whole hour. |
| `--end` | UTC date/time or explicit timezone offset | Start + duration | Prediction end, excluded; alternative to `--hours`. |
| `--hours` | Positive integer | `24` | Prediction duration; forecast mode allows up to 24 hours. |
| `--weather-kind` | `observations` or `forecast` | `observations` | Use `weather/` or `forecast/` for the predicted period. |
| `--fetch-forecast` | Logical switch | Off | Download fresh Kilotavu forecasts before prediction; requires `--predict --weather-kind forecast`. Without `--start`, use the downloaded window's next whole UTC hour. |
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
When fetching, `--end` requires `--start`; otherwise use `--hours` (default 24).
