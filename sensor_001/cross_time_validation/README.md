# Cross-time validation

This folder evaluates saved BAOO sensor layouts at three hydraulic snapshots: 06:00, 12:00, and 18:00. The layouts stay fixed; the response data and fingerprint library are taken from each evaluation time. The experiment covers all three networks, nine sensor-budget settings, and 20 saved layouts per setting.

## Files

- `cross_time_config.m`: defines the source results, evaluation times, and network-specific detection thresholds.
- `run_cross_time_validation.m`: evaluates the saved layouts and writes results for each seed and leak intensity.
- `summarize_cross_time.py`: summarizes the results and creates a LaTeX table.
- `result/`: validation outputs.

## Run

If saved BAOO results are not available, generate the datasets and run `main.m` as described in the parent README. By default, the validation reads layouts from `../result/mat/` if present, or from the newest `../result/run_*/merged/mat/`.

From `sensor_001` in MATLAB:

```matlab
addpath('cross_time_validation');
cfg = cross_time_config();
outRoot = run_cross_time_validation(cfg, 'cross_time_validation/result/new_run');
```

If the layouts are in another directory, specify it:

```matlab
cfg = cross_time_config('PATH_TO_MAT_RESULTS');
outRoot = run_cross_time_validation(cfg, 'PATH_TO_NEW_OUTPUT_DIRECTORY');
```

The MATLAB step writes `per_seed.csv` and `per_level.csv`. Choose a new output directory for each run. To generate the summary from `sensor_001`:

```powershell
python cross_time_validation/summarize_cross_time.py "PATH_TO_OUTPUT_DIRECTORY"
```

This writes `cross_time_summary.csv`, `per_level_summary.csv`, and `cross_time_table.tex` alongside the input files. The Python step requires `numpy` and `pandas`.
