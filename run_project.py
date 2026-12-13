"""Run training, evaluation and reporting in order."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results/reproduce')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    project_folder = Path(__file__).resolve().parent

    # Stop the next step if a command fails.
    command = [sys.executable, '-u', '-m', 'src.project', '--out', args.out, '--device', args.device]
    if args.evaluate_only:
        command.append('--evaluate-only')
    subprocess.run(command, cwd=project_folder, check=True)
    subprocess.run([sys.executable, '-m', 'src.report', '--out', args.out],
                   cwd=project_folder, check=True)


if __name__ == '__main__':
    main()
