# BAOO ablation experiment

This folder compares the full BAOO algorithm with four variants that each remove one search mechanism. The experiment uses the datasets and settings in the parent `sensor_001` folder. Generate the datasets as described in the main README before running it.

## Files

- `ablation_config.m`: selects the network, two sensor budgets, five variants, and shared experiment settings.
- `run_ablation.m`: runs the variants and saves the results.
- `BAOO_ablation.m` and `BAOO_wo_*.m`: implement the four modified variants. The full variant uses `../algs/my_BAOO.m`.
- `summarize_ablation.py`: produces the summary table and paired statistical comparisons from saved results.
- `result/`: experiment outputs.

## Run

From `sensor_001` in MATLAB, run Net3 with its default budgets of 5 and 15 sensors:

```matlab
addpath('ablation');
outRoot = run_ablation();
```

To run another network, pass its configuration:

```matlab
cfg = ablation_config('CY_DMA'); % Or 'Hanoi_temp'
outRoot = run_ablation(cfg);
```

Hanoi uses budgets 3 and 8; CY-DMA uses 5 and 15. Each variant uses the same 20 seeds. Results are saved under `ablation/result/run_YYYYMMDD_HHMMSS/`.

After the MATLAB run, create the summary from `sensor_001`:

```powershell
python ablation/summarize_ablation.py "PATH_TO_RUN"
```

Add `--network CY_DMA` or `--network Hanoi_temp` when summarizing those networks. The script writes `comparison/ablation_summary.csv` and `comparison/ablation_table.tex` in the run directory. It requires Python packages `numpy`, `pandas`, and `scipy`.
