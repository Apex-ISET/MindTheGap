# Drop-NaN preprocessing and 35-experiment orchestration

This folder contains helper scripts to (1) generate drop-NaN datasets and (2) produce a shell script to run all 35 experiments.

1) Generate drop-NaN datasets for all faults/modalities:

```
python scripts/preprocess_all_drop.py --output-root data/new_GAIA_by_fault_drop
```

2) Generate the shell script that runs all 35 experiments (commands only, not executed):

```
python scripts/run_all_35_experiments.py --data-root data --dataset-dir new_GAIA_by_fault_drop --out run_35_experiments.sh
```

3) Review or run the generated `run_35_experiments.sh` manually if desired.

Notes:
- `regenerate_data_with_cleaning.py` already supports `--nan-policy drop` and is invoked by `preprocess_all_drop.py`.
- `run_all_35_experiments.py` writes commands that call `run_experiment_integrated.py` with placeholders; adjust flags if your `run_experiment_integrated.py` requires different CLI args.
