"""
Step 3 of 4: joint bend estimate of each build with a physics-informed neural network.

One network per file and a single trainable tooth bend shared by every file of the build are trained
together (gearbend/pinn.py, gearbend/training.py): the networks fit the measured acceleration (data loss)
while obeying the build's load path driven by the forcing of the current bend (physics loss), and the
bend moves to the value that best explains all files at once.  A 95% interval follows from the curvature
of the objective at the estimate.

The bent tooth is BENT_TOOTH_INDEX in config.py (hard-coded; see the comment there).  --tooth runs another
tooth index, e.g. to scan every tooth when the faulty one is unknown; such runs are saved with a _tooth{N}
suffix.

Writes results/{build}/joint_bend.json (estimate, interval, per-file losses and influence, settings),
joint_bend_history.csv (every epoch) and joint_bend_networks.pt (trained networks).  About 10-15 min per
build on a laptop CPU.

    python step3_estimate_bend.py
    python step3_estimate_bend.py --builds bend_10um
    python step3_estimate_bend.py --builds bend_10um --tooth 7
"""

import argparse
import os
import time

import numpy as np
import torch

import config
from gearbend import io
from gearbend.forcing import TorchStaticForcing
from gearbend.pinn import JointBendPINN, prepare_files
from gearbend.training import bend_uncertainty, train_joint_bend
from gearbend.transfer_function import modal_parameters


def make_joint_pinn(build, tooth, bend_init_um, device, files=None):
    """The joint PINN of a build (networks initialised from the global seed), its files and its forcing."""
    tf = io.load_transfer_function(build)
    if files is None:
        d = io.load_tsa(build)
        files = prepare_files(d['tsa'], d['rotation_freqs'], d['filenames'], tf['theta'], config.SAMPLES_PER_ROTATION)
    load_path = modal_parameters(tf)
    forcing = TorchStaticForcing(files, config.TORQUE_NM, tooth, load_path[2], config.SAMPLES_PER_ROTATION,
                                 config.LOWPASS_CUTOFF_HZ, device, num_teeth=config.NUM_TEETH,
                                 module_mm=config.MODULE_MM, pressure_angle_deg=config.PRESSURE_ANGLE_DEG,
                                 num_teeth_gear=config.NUM_TEETH_GEAR)
    joint = JointBendPINN(files, forcing, load_path, config.HIDDEN_SIZE, config.NUM_LAYERS, config.LOWPASS_CUTOFF_HZ,
                          config.LAMBDA_PHYSICS, config.LAMBDA_DATA, bend_init_um, device)
    return joint, files, forcing, tf


def output_name(name, tooth):
    return name if tooth == config.BENT_TOOTH_INDEX else f'{name}_tooth{tooth}'


def run(build, tooth):
    print(f"\n[{build}] joint bend PINN, tooth {tooth}")
    t0 = time.time()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    joint, files, _, tf = make_joint_pinn(build, tooth, config.BEND_INIT_UM, device)
    print(f"  {len(files)} files, {min(f['rotation_freq'] for f in files):.1f}-"
          f"{max(f['rotation_freq'] for f in files):.1f} Hz, theta {tf['theta_deg']:.2f} deg, device {device}")

    history = train_joint_bend(joint, config)
    out = io.build_dir(build)
    joint.sync_to_models()
    torch.save({'bend_um': joint.bend_um.item(), 'tooth': tooth, 'models': [m.state_dict() for m in joint.models]},
               os.path.join(out, output_name('joint_bend_networks', tooth) + '.pt'))
    history.to_csv(os.path.join(out, output_name('joint_bend_history', tooth) + '.csv'), index=False)

    print("  uncertainty:")
    unc = bend_uncertainty(joint, config)
    evals = joint.evaluate()
    b = joint.bend_um.item()
    influence = (np.array(unc['scores_at_estimate']) - np.mean(unc['scores_at_estimate'])) / unc['curvature_nats_per_um2']
    end_of_cooling = config.WARMUP_EPOCHS + config.EXPLORE_EPOCHS + config.COOL_EPOCHS - 1
    summary = {
        'build': build, 'tooth': tooth, 'seeded_bend_um': config.BUILDS[build]['seeded_bend_um'],
        'bend_um': b, 'ci95_um': unc['ci95_um'], 'sd_um': unc['sd_um'],
        'curvature_nats_per_um2': unc['curvature_nats_per_um2'], 'curvature_points_um': unc['points_um'],
        'total_loss': sum(r['loss'] for r in evals),
        'bend_at_end_of_cooling_um': float(history['bend_um'].iloc[end_of_cooling]),
        'bend_change_last_20_epochs_um': float(np.ptp(history['bend_um'].values[-20:])),
        'theta_deg': tf['theta_deg'], 'n_files': len(files),
        'files': [dict(filename=f['filename'], rotation_freq_hz=f['rotation_freq'], **r,
                       score_nats_per_um=float(g), influence_um=float(i))
                  for f, r, g, i in zip(files, evals, unc['scores_at_estimate'], influence)],
        'settings': {k: getattr(config, k) for k in (
            'HIDDEN_SIZE', 'NUM_LAYERS', 'LAMBDA_PHYSICS', 'LAMBDA_DATA', 'N_EFF', 'BEND_RANGE_UM', 'BEND_INIT_UM',
            'WARMUP_EPOCHS', 'EXPLORE_EPOCHS', 'COOL_EPOCHS', 'SMOOTH_EPOCHS', 'ANNEAL_T0', 'LANGEVIN_ETA_UM2',
            'GRAD_FRACTION', 'SMOOTH_BEND_LR_UM', 'SMOOTH_BEND_HOLD', 'SMOOTH_NET_HOLD', 'BATCH_SIZE',
            'LEARNING_RATE', 'GRAD_CLIP', 'SEED', 'UNC_STEP_UM', 'UNC_EPOCHS', 'UNC_LR')},
        'runtime_min': (time.time() - t0) / 60,
    }
    path = os.path.join(out, output_name('joint_bend', tooth) + '.json')
    io.save_json(summary, path)
    lo, hi = unc['ci95_um']
    print(f"  bend {b:.2f} um, 95% interval {lo:.2f}-{hi:.2f} um "
          f"(seeded {config.BUILDS[build]['seeded_bend_um']} um), {summary['runtime_min']:.1f} min")
    print(f"  saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--builds', default='all', help=f"Comma-separated subset of {list(config.BUILDS)}")
    parser.add_argument('--tooth', type=int, default=config.BENT_TOOTH_INDEX,
                        help=f"Tooth index whose bend is estimated (default {config.BENT_TOOTH_INDEX})")
    args = parser.parse_args()
    for build in io.parse_builds(args.builds):
        run(build, args.tooth)


if __name__ == '__main__':
    main()
