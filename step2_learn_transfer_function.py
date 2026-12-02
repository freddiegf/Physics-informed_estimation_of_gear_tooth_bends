"""
Step 2 of 4: load path (modal transfer function) of each build.

The healthy mesh forcing (static load sharing, no bend; gearbend/forcing.py) is compared with the
TSA acceleration of every file of the build at the first NUM_MESH_HARMONICS mesh harmonics, and a
three-mode accelerance with one angular offset theta shared by all files is fitted to these points
(gearbend/transfer_function.py).  The bent builds are fitted with the healthy forcing as well, on the
same files that are later used to estimate the bend (the bend is unknown at this stage).

Writes results/{build}/transfer_function.json (theta, f_n, zeta and residue of each mode, R^2) and
results/{build}/transfer_function_points.csv (the measured accelerance at every harmonic).

    python step2_learn_transfer_function.py
    python step2_learn_transfer_function.py --builds healthy,bend_10um
"""

import argparse
import os

import numpy as np
import pandas as pd

import config
from gearbend import io
from gearbend.forcing import lowpass, static_forcing
from gearbend.transfer_function import fit_load_path, mesh_harmonic_points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--builds', default='all', help=f"Comma-separated subset of {list(config.BUILDS)}")
    builds = io.parse_builds(parser.parse_args().builds)

    for build in builds:
        print(f"\n[{build}] load path")
        d = io.load_tsa(build)
        spr = config.SAMPLES_PER_ROTATION

        # Healthy forcing, low-passed at the sample rate of the first (slowest) file
        F = static_forcing(config.TORQUE_NM, samples_per_rotation=spr, num_teeth=config.NUM_TEETH,
                           module_mm=config.MODULE_MM, pressure_angle_deg=config.PRESSURE_ANGLE_DEG,
                           num_teeth_gear=config.NUM_TEETH_GEAR)
        F = lowpass(F, fs=spr * d['rotation_freqs'][0], cutoff_hz=config.LOWPASS_CUTOFF_HZ)

        points = mesh_harmonic_points(F, d['tsa'], d['rotation_freqs'], spr, config.NUM_TEETH,
                                      config.NUM_MESH_HARMONICS, config.SIDEBAND_HZ)
        print(f"  {len(points['H'])} points from {len(d['tsa'])} files")
        params = fit_load_path(points, config.N_MODES, config.INIT_NATURAL_FREQS_HZ,
                               config.BUILDS[build]['theta_range_deg'], config.PHASE_WEIGHT,
                               config.NATURAL_FREQ_BOUNDS_PCT, config.DAMPING_BOUNDS, f_n_max=config.LOWPASS_CUTOFF_HZ)
        params['build'] = build
        params['tau_s'] = {str(f): params['theta'] / (2 * np.pi * r)
                           for f, r in zip(d['filenames'], d['rotation_freqs'])}

        for k in range(1, config.N_MODES + 1):
            print(f"  mode {k}: f_n = {params[f'f_n{k}']:7.1f} Hz, zeta = {params[f'zeta{k}']:.4f}, "
                  f"R = {params[f'R{k}']:+.3e}")
        lo, hi = config.BUILDS[build]['theta_range_deg']
        print(f"  theta = {params['theta_deg']:.2f} deg (search range {lo:g} to {hi:g}), "
              f"R^2 |H| = {params['r_squared']:.3f}, R^2 receptance = {params['r_squared_receptance']:.3f}")
        if min(abs(params['theta_deg'] - lo), abs(params['theta_deg'] - hi)) < 0.05:
            print("  Warning: theta is at a bound of its search range")

        out = io.build_dir(build)
        io.save_json(params, os.path.join(out, 'transfer_function.json'))
        pd.DataFrame({'filename': d['filenames'][points['file']], 'rotation_freq_hz': points['rotation_freq'],
                      'harmonic': points['harmonic'], 'freq_hz': points['freq_hz'],
                      'H_real': points['H'].real, 'H_imag': points['H'].imag}).to_csv(
            os.path.join(out, 'transfer_function_points.csv'), index=False)
        print(f"  saved {os.path.join(out, 'transfer_function.json')}")


if __name__ == '__main__':
    main()
