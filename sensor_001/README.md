# BAOO sensor placement experiments

This folder contains the code and network models for the sensor placement experiments on Net3, Hanoi, and CY-DMA. The main experiment compares 11 algorithms using the same 20 random seeds. Generated datasets and results may be absent from a source-only copy.

## Files and folders

- `networks/`: EPANET network models (`.inp`).
- `third_party/epanet_matlab_toolkit/`: EPANET-MATLAB Toolkit used to generate the datasets. See `THIRD_PARTY_NOTICE.md`.
- `utils/`: hydraulic response generation and network adjacency functions.
- `data/`: generated pressure signature and leak response datasets (`.mat`).
- `algs/`: placement algorithms and their helper functions.
- `fitness/`: objective and evaluation functions.
- `experiment_config.m`: networks, budgets, algorithms, random seeds, and shared parameters.
- `generate_datasets.m`: builds the `.mat` datasets from the network models.
- `main.m`: runs the configured experiment and saves the results.
- `analyze_results.m` and `make_s_t_report.m`: summarize results and create comparison outputs.
- `export_paper_tables.py`: exports the paper tables from a completed run.
- `ablation/` and `cross_time_validation/`: additional experiments with their own README files.
- `result/`: saved experiment runs.

## Run

In MATLAB, change to this folder. If `data/` does not contain the three network datasets, generate them first:

```matlab
generate_datasets(fullfile(pwd, 'data'));
```

Run the main experiment:

```matlab
outRoot = main();
```

The default settings are defined in `experiment_config.m`. Results are saved in a new `result/run_YYYYMMDD_HHMMSS/` directory, including individual algorithm results, comparison files, and figures. MATLAB's Statistics and Machine Learning Toolbox is required for the statistical comparisons.

To export the manuscript tables, run this command from `sensor_001` after MATLAB finishes:

```powershell
python export_paper_tables.py "PATH_TO_RUN"
```

The exporter writes LaTeX tables to `tables/` and supporting CSV files to `csv/` in that run directory. It requires Python packages `numpy`, `pandas`, and `scipy`.
