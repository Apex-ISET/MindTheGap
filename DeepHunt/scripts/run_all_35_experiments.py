#!/usr/bin/env python3
"""
Generate a shell script that runs the 35 experiments (all fault types × modality combos).
This script only writes the commands to `run_35_experiments.sh` and does not execute them.

Usage:
  python scripts/run_all_35_experiments.py --data-root data --out run_35_experiments.sh
"""
import json
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODALITY_COMBINATIONS = [
    'TML_all_modalities', 'TL_trace_log', 'ML_metric_log',
    'TM_trace_metric', 'T_trace_only', 'M_metric_only', 'L_log_only'
]

def get_fault_types(cases_file):
    import pandas as pd
    df = pd.read_csv(cases_file)
    fault_types = df['failure_type'].unique()
    return sorted([ft.strip('[]') for ft in fault_types])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default=os.path.join(ROOT, 'data'), help='Data root directory')
    parser.add_argument('--dataset-dir', default='new_GAIA_by_fault_drop', help='Dataset subdir (use drop version)')
    parser.add_argument('--out', default=os.path.join(ROOT, 'run_35_experiments.sh'), help='Output shell script')
    args = parser.parse_args()

    cases_file = os.path.join(args.data_root, 'new_GAIA', 'cases.csv')
    fault_types = get_fault_types(cases_file)

    lines = ["#!/bin/bash", "# Auto-generated: run 35 experiments (do not run automatically)", "set -euo pipefail", ""]

    for fault in fault_types:
        for mod in MODALITY_COMBINATIONS:
            cmd = (
                f"python src/run_experiment_integrated.py --fault-type '{fault}' "
                f"--modality {mod} --output-dir results/{fault}/{mod}"
            )
            lines.append(cmd)

    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    os.chmod(args.out, 0o755)
    print('Wrote', args.out)

if __name__ == '__main__':
    main()
