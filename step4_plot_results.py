"""
Step 4 of 4: every figure, from the results of steps 1-3, into results/figures/.

    Method and data       mesh_stiffness.pdf, forcing_healthy_vs_bent.pdf, tsa_{build}.pdf,
                          spectrum_raw_healthy.pdf / spectrum_tsa_healthy.pdf (one file before and after TSA)
    Load path (step 2)    transfer_function_magnitude_{build}.pdf, transfer_function_phase_{build}.pdf
    Joint bend (step 3)   joint_bend_trajectory.pdf, joint_bend_loss.pdf, joint_bend_estimates.pdf,
                          joint_bend_influence.pdf
    Representative file   representative_{revolution,zoom,difference,tooth_rms}_{build}.pdf: one file per
                          build (closest to FIGURE_SPEED_HZ), its trained network re-converged with the bend
                          held at 0 and at the estimate, against the measured TSA

The representative-file networks are re-converged once and cached in results/{build}/representative_file.npz
(--retrain recomputes them; a few minutes per build).

    python step4_plot_results.py
    python step4_plot_results.py --builds healthy,bend_10um --retrain
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch

import config
from gearbend import io, plots
from gearbend.forcing import GMS, GMS_ROT, lowpass, static_forcing
from gearbend.pinn import prepare_files
from gearbend.training import reconverge
from gearbend.transfer_function import accelerance, modal_parameters
from gearbend.tsa import read_lvm
from step3_estimate_bend import make_joint_pinn

GEOMETRY = dict(num_teeth=config.NUM_TEETH, module_mm=config.MODULE_MM, pressure_angle_deg=config.PRESSURE_ANGLE_DEG,
                num_teeth_gear=config.NUM_TEETH_GEAR)
TSA_DISPLAY_SHIFT_DEG = {'bend_50um': 60.0}   # display only: keeps the 50 um build's impact away from 0/360 deg
WINDOW_FRACTION = 0.05                       # bent tooth's window: |F(b_hat) - F(0)| above 5% of its maximum


def nearest(values, target):
    return int(np.argmin(np.abs(np.asarray(values) - target)))


# =============================================================================
# METHOD, DATA AND LOAD PATH
# =============================================================================

def method_and_data_figures(builds, fig_dir):
    print("\nMethod and data")
    plots.plot_mesh_stiffness(GMS_ROT, GMS, config.NUM_TEETH, fig_dir)
    spr, f_rot = config.SAMPLES_PER_ROTATION, config.FIGURE_SPEED_HZ
    F0, Fb = (lowpass(static_forcing(config.TORQUE_NM, b, config.BENT_TOOTH_INDEX, spr, **GEOMETRY), spr * f_rot,
                      config.LOWPASS_CUTOFF_HZ) for b in (0.0, 10.0))
    plots.plot_forcing(F0, Fb, 10.0, config.NUM_TEETH, fig_dir)

    signals = {}
    for build in builds:
        d = io.load_tsa(build)
        signals[build] = d['tsa'][nearest(d['rotation_freqs'], f_rot)]
    plots.plot_tsa(signals, config.NUM_TEETH, fig_dir, TSA_DISPLAY_SHIFT_DEG)

    if 'healthy' in builds:                                    # one healthy file before and after TSA
        d = io.load_tsa('healthy')
        i = nearest(d['rotation_freqs'], f_rot)
        time, accel, _ = read_lvm(os.path.join(config.DATA_DIR, 'healthy', str(d['filenames'][i])), config.ACCEL_CHANNEL)
        raw = accel - np.mean(accel)
        y = d['tsa'][i] - np.mean(d['tsa'][i])
        plots.plot_spectra(np.fft.rfftfreq(len(raw), np.mean(np.diff(time))), 2.0 / len(raw) * np.abs(np.fft.rfft(raw)),
                           np.arange(len(y) // 2 + 1) * d['rotation_freqs'][i],  # TSA bin k = k-th shaft order
                           2.0 / len(y) * np.abs(np.fft.rfft(y)), 'healthy', fig_dir)


def transfer_function_figures(builds, fig_dir):
    print("\nLoad path")
    curves = {}
    for build in builds:
        tf = io.load_transfer_function(build)
        pts = pd.read_csv(os.path.join(io.build_dir(build), 'transfer_function_points.csv'))
        omega = 2 * np.pi * pts['freq_hz'].values
        tau = tf['theta'] / (2 * np.pi * pts['rotation_freq_hz'].values)
        f_fit = np.logspace(np.log10(400), np.log10(4000), 600)
        curves[build] = dict(f_pts=pts['freq_hz'].values,
                             H_pts=(pts['H_real'].values + 1j * pts['H_imag'].values) * np.exp(1j * omega * tau),
                             f_fit=f_fit, H_fit=accelerance(2 * np.pi * f_fit, *modal_parameters(tf)))
    plots.plot_transfer_function(curves, fig_dir)


# =============================================================================
# JOINT BEND ESTIMATE
# =============================================================================

def joint_bend_figures(builds, fig_dir):
    print("\nJoint bend estimate")
    runs = {}
    for build in builds:
        path = os.path.join(io.build_dir(build), 'joint_bend_history.csv')
        if os.path.exists(path):
            runs[build] = {'history': pd.read_csv(path), 'summary': io.load_joint_bend(build)}
    if not runs:
        print("  no joint bend results yet (step3_estimate_bend.py)")
        return
    labels = {b: config.BUILDS[b]['label'] for b in runs}
    plots.plot_bend_trajectories(runs, labels, fig_dir)
    plots.plot_losses(runs, labels, fig_dir)
    plots.plot_estimates(runs, labels, fig_dir)
    plots.plot_influence(runs, labels, fig_dir)
    print(f"\n  {'build':16s} {'seeded':>7s} {'estimate':>9s}  95% interval")
    for b, r in runs.items():
        s = r['summary']
        print(f"  {b:16s} {s['seeded_bend_um']:5g} um {s['bend_um']:6.2f} um  {s['ci95_um'][0]:.2f}-{s['ci95_um'][1]:.2f} um")


def representative_file(build, retrain):
    """
    The trained network of the file closest to FIGURE_SPEED_HZ, re-converged (same schedule, same start) with
    the bend held at the estimate and at 0, and evaluated on the full revolution.  Cached.
    """
    cache = os.path.join(io.build_dir(build), 'representative_file.npz')
    if os.path.exists(cache) and not retrain:
        c = dict(np.load(cache))
        return {k: (v.item() if v.ndim == 0 else v) for k, v in c.items()}

    state = torch.load(os.path.join(io.build_dir(build), 'joint_bend_networks.pt'))
    d, tf = io.load_tsa(build), io.load_transfer_function(build)
    i = nearest(d['rotation_freqs'], config.FIGURE_SPEED_HZ)
    files = prepare_files(d['tsa'][i:i + 1], d['rotation_freqs'][i:i + 1], d['filenames'][i:i + 1], tf['theta'],
                          config.SAMPLES_PER_ROTATION)
    torch.manual_seed(config.SEED)
    joint, files, forcing, _ = make_joint_pinn(build, state['tooth'], state['bend_um'], torch.device('cpu'), files)
    joint.models[0].load_state_dict(state['models'][i])
    joint.load_from_models()
    start, b_hat = joint.get_state(), float(state['bend_um'])

    c = {'filename': files[0]['filename'], 'rotation_freq_hz': files[0]['rotation_freq'], 'b_hat': b_hat,
         'measured': files[0]['accel']}
    for key, b in (('estimate', b_hat), ('healthy', 0.0)):
        joint.set_state(start)
        hist = reconverge(joint, b, config.REPRESENTATIVE_EPOCHS, config.LEARNING_RATE, config, schedule='hold_cosine')
        idx = torch.arange(joint.N)
        with torch.no_grad():
            pred, res = joint.residuals(idx)
        c.update({f'{key}_pred': pred[0].numpy(), f'{key}_data_res': (pred - joint.accel)[0].numpy(),
                  f'{key}_phys_res': res[0].numpy(), f'{key}_loss_history': hist})
        print(f"  {build}: delta = {b:.2f} um, loss {hist[0]:.4f} -> {hist[-1]:.4f}")

    # Window of the bent tooth: where the bend changes the forcing (a 5 um bend if the estimate is 0)
    with torch.no_grad():
        F = lambda b: forcing.filtered(0, torch.tensor(b, dtype=torch.float64)).numpy()
        dF = np.abs(F(b_hat) - F(0.0)) if b_hat > 0 else np.abs(F(5.0) - F(0.0))
    w = np.where(dF > WINDOW_FRACTION * dF.max())[0]
    N = len(dF)
    c.update({'angle_deg': 360.0 * np.arange(N) / N, 'window_deg': np.array([360.0 * w.min() / N, 360.0 * (w.max() + 1) / N])})
    np.savez(cache, **c)
    return c


def representative_figures(builds, fig_dir, retrain):
    print("\nRepresentative file")
    for build in builds:
        if not os.path.exists(os.path.join(io.build_dir(build), 'joint_bend_networks.pt')):
            continue
        c = representative_file(build, retrain)
        plots.plot_file_traces(c, build, config.NUM_TEETH, fig_dir)
        plots.plot_file_difference(c, build, config.NUM_TEETH, fig_dir)
        plots.plot_file_tooth_rms(c, build, config.NUM_TEETH, fig_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--builds', default='all', help=f"Comma-separated subset of {list(config.BUILDS)}")
    parser.add_argument('--retrain', action='store_true', help="Recompute the cached representative-file networks")
    args = parser.parse_args()
    builds = io.parse_builds(args.builds)
    fig_dir = io.figure_dir()
    method_and_data_figures(builds, fig_dir)
    transfer_function_figures(builds, fig_dir)
    joint_bend_figures(builds, fig_dir)
    representative_figures(builds, fig_dir, args.retrain)


if __name__ == '__main__':
    main()
