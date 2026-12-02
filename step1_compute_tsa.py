"""
Step 1 of 4: time synchronous average (TSA) of every measurement file.

For each build, every file in data/{build}/ is filtered (mean, 50 Hz notch, 3 kHz low pass), cut into
revolutions at the encoder's once-per-revolution pulse, resampled onto 2048 equally spaced input-shaft
angles, and averaged over its revolutions (gearbend/tsa.py).

Writes results/{build}/tsa.npz: filenames, rotation_freqs (Hz), tsa (n_files, 2048), n_revolutions.

    python step1_compute_tsa.py                      # every build
    python step1_compute_tsa.py --builds bend_10um
"""

import argparse
import os

import numpy as np

import config
from gearbend import io
from gearbend.tsa import compute_tsa


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--builds', default='all', help=f"Comma-separated subset of {list(config.BUILDS)}")
    builds = io.parse_builds(parser.parse_args().builds)

    for build in builds:
        print(f"\n[{build}] TSA")
        paths = io.data_files(build)
        tsa, freqs, n_revs = [], [], []
        for path in paths:
            y, f_rot, n = compute_tsa(path, config.PULSES_PER_ROTATION, config.SAMPLES_PER_ROTATION,
                                      config.LOWPASS_CUTOFF_HZ, config.NOTCH_HZ, config.ACCEL_CHANNEL)
            tsa.append(y)
            freqs.append(f_rot)
            n_revs.append(n)
            print(f"  {os.path.basename(path):28s} {f_rot:7.3f} Hz, {n} revolutions")
        out = os.path.join(io.build_dir(build), 'tsa.npz')
        np.savez(out, filenames=np.array([os.path.basename(p) for p in paths]), rotation_freqs=np.array(freqs),
                 tsa=np.array(tsa), n_revolutions=np.array(n_revs))
        print(f"  saved {out}")


if __name__ == '__main__':
    main()
