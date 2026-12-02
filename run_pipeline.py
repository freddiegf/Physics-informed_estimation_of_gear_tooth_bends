"""
Run the whole pipeline (or some of its steps) for every build (or some builds).

    python run_pipeline.py                                   # steps 1-4, every build (about 1 h on a laptop CPU)
    python run_pipeline.py --builds bend_10um                # one build
    python run_pipeline.py --steps 4                         # figures only, from saved results

Steps:  1 TSA  ->  2 load path  ->  3 joint bend PINN  ->  4 figures
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = {'1': 'step1_compute_tsa.py', '2': 'step2_learn_transfer_function.py', '3': 'step3_estimate_bend.py',
         '4': 'step4_plot_results.py'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--builds', default='all', help="Comma-separated builds (default: all)")
    parser.add_argument('--steps', default='1,2,3,4', help="Comma-separated steps (default: 1,2,3,4)")
    args = parser.parse_args()
    steps = [s.strip() for s in args.steps.split(',') if s.strip()]
    if set(steps) - set(STEPS):
        parser.error(f"Unknown step(s) {sorted(set(steps) - set(STEPS))}; choose from 1, 2, 3, 4")
    for s in sorted(steps):
        print(f"\n{'=' * 70}\nStep {s}: {STEPS[s]}\n{'=' * 70}", flush=True)
        if subprocess.run([sys.executable, STEPS[s], '--builds', args.builds], cwd=ROOT).returncode != 0:
            sys.exit(f"Step {s} failed")


if __name__ == '__main__':
    main()
