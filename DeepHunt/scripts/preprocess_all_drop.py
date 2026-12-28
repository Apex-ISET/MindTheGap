#!/usr/bin/env python3
"""
Wrapper to generate drop-NaN datasets for all fault types and modality combinations.
This calls regenerate_data_with_cleaning.py with the drop policy and outputs to
data/new_GAIA_by_fault_drop by default.

Usage:
  python scripts/preprocess_all_drop.py --output-root /path/to/output
"""
import argparse
import subprocess
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGEN_SCRIPT = os.path.join(ROOT, 'src', 'regenerate_data_with_cleaning.py')

def main():
    parser = argparse.ArgumentParser(description='Generate drop-NaN datasets for all experiments')
    parser.add_argument('--output-root', default=os.path.join(ROOT, 'data', 'new_GAIA_by_fault_drop'), help='Output root for drop datasets')
    parser.add_argument('--fault-type', default=None, help='Optional single fault type to process')
    parser.add_argument('--modality', default=None, help='Optional single modality combo to process')
    args = parser.parse_args()

    cmd = [sys.executable, REGEN_SCRIPT, '--nan-policy', 'drop', '--output-root', args.output_root]
    if args.fault_type:
        cmd += ['--fault-type', args.fault_type]
    if args.modality:
        cmd += ['--modality', args.modality]

    print('Running:', ' '.join(cmd))
    subprocess.check_call(cmd)

if __name__ == '__main__':
    main()