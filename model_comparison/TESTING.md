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
```

Improvement runs accept `--variants` to limit experiments and `--reference-run`
to reuse a verified reference. Add `--epochs 1 --seeds 42` for a quick workflow check.

Run the temporal-feature, training-statistics, and saved-model checks:

```powershell
python -m unittest model_comparison.test_improvements model_comparison.test_prediction
```

Outputs are saved under `results/`, with improvement runs in `results/improvements/`.
MAE/RMSE use MW; MSE plots use MW². For scaled targets, raw history columns
`loss`/`mse`/`mae` use scaled units. Evaluation uses observed-weather development
validation, not an independent final test.

The individual-station ensemble remains best. Population/density averaging did
not improve it. Saved results:

- [Model improvements](results/improvements/20261201T121700_027866Z/all_experiments_summary.csv)
- [Station-weighting scores](results/station_weighting/20261201T132212_744511Z/comparison_summary.csv)
- [Comparison chart](results/station_weighting/20261201T132212_744511Z/comparison.png)
- [First-week consumption](results/station_weighting/20261201T132212_744511Z/consumption.png)
- [All-method predictions](results/station_weighting/20261201T132212_744511Z/prediction_example.png)
