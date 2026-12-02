"""
Settings for the whole pipeline: the gearbox builds, the gear, the signal processing, the load-path
(transfer function) fit, and the joint bend PINN.  Every step imports this file, so a setting is
changed in one place only.
"""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data')          # data/{build}/{build}_{speed}Hz.lvm
RESULTS_DIR = os.path.join(ROOT, 'results')    # results/{build}/... and results/figures/


# =============================================================================
# BUILDS
# =============================================================================
# The gearbox was rebuilt for every gear tested, and the load path from the mesh to the accelerometer
# changes on every rebuild, so each build has its own transfer function.  Each build was run at input
# speeds of 20-35 Hz (one file per speed, about 1 Hz apart).
#
#   seeded_bend_um   tip bend cut into one pinion tooth by wire EDM (0 = healthy gear); only used to
#                    label the figures, never by the estimation
#   theta_range_deg  search range of the angular offset theta between the encoder's once-per-revolution
#                    mark and tooth 0 of the mesh model.  The mesh harmonics fix theta only modulo one
#                    tooth period (360/29 = 12.4 deg), so a range of about one tooth period is searched;
#                    for the bent builds the range is the one that puts the bent tooth at BENT_TOOTH_INDEX.
#                    For a healthy build any one-period range will do.
BUILDS = {
    'healthy':         dict(seeded_bend_um=0,  theta_range_deg=(0.0, 13.0),   label='Healthy'),
    'healthy_rebuild': dict(seeded_bend_um=0,  theta_range_deg=(-6.5, 6.5),   label='Healthy (rebuild)'),
    'bend_10um':       dict(seeded_bend_um=10, theta_range_deg=(-13.0, 0.0),  label='10 µm'),
    'bend_50um':       dict(seeded_bend_um=50, theta_range_deg=(-63.0, -50.0), label='50 µm'),
}

# Index (0-28) of the tooth whose bend is estimated.  HARD-CODED: the bent tooth is known for these
# builds, and theta_range_deg above is chosen so that it is tooth 3 of the mesh model.  For a gear whose
# faulty tooth is not known, run the joint PINN once per tooth index (step3_estimate_bend.py --tooth N)
# and keep the tooth with the lowest final loss.
BENT_TOOTH_INDEX = 3


# =============================================================================
# GEAR AND TEST CONDITIONS
# =============================================================================
NUM_TEETH = 29                 # instrumented pinion (input shaft)
NUM_TEETH_GEAR = 100           # mating gear
MODULE_MM = 1.5
PRESSURE_ANGLE_DEG = 20.0
TORQUE_NM = 7.1                # applied torque


# =============================================================================
# SIGNAL PROCESSING (step 1: time synchronous average)
# =============================================================================
PULSES_PER_ROTATION = 4        # encoder pulses per input-shaft revolution (one is shorter: the 0 mark)
SAMPLES_PER_ROTATION = 2048    # angle samples per revolution of the TSA
LOWPASS_CUTOFF_HZ = 3000.0     # low pass on the acceleration (Butterworth) and on the forcing (Chebyshev)
NOTCH_HZ = 50.0                # mains interference removed from the acceleration
ACCEL_CHANNEL = 'yAcceleration'


# =============================================================================
# LOAD-PATH FIT (step 2: modal transfer function)
# =============================================================================
N_MODES = 3
NUM_MESH_HARMONICS = 3         # mesh harmonics per file used in the fit
SIDEBAND_HZ = 50.0             # H1 estimate averaged over +-SIDEBAND_HZ around each mesh harmonic
PHASE_WEIGHT = 0.1             # weight of the phase error relative to the log-magnitude error
INIT_NATURAL_FREQS_HZ = [705.0, 1390.0, 2100.0]   # candidate natural frequencies added to the data's peaks
NATURAL_FREQ_BOUNDS_PCT = 0.20 # each natural frequency may move +-20% from its starting candidate
DAMPING_BOUNDS = (0.01, 0.20)


# =============================================================================
# JOINT BEND PINN (step 3)
# =============================================================================
# Networks: one per file, Fourier features at the harmonics of the shaft speed up to the low-pass cutoff
HIDDEN_SIZE = 128
NUM_LAYERS = 3

# Losses: L = LAMBDA_PHYSICS * L_physics + LAMBDA_DATA * L_data per file, both normalised by the file's
# acceleration variance
LAMBDA_PHYSICS = 1.0
LAMBDA_DATA = 1.0
N_EFF = 29                     # independent observations per file (one per tooth) in the bend's objective
                               #   U(b) = N_EFF/2 * sum_files log L_file(b)

BEND_RANGE_UM = (0.0, 20.0)    # the bend is kept inside this range
BEND_INIT_UM = 0.0             # starting bend (held during the warm-up)

# Training schedule (epochs), one shared bend for all files of a build
WARMUP_EPOCHS = 100            # bend held at BEND_INIT_UM, networks fitted
EXPLORE_EPOCHS = 250           # Langevin steps of the bend at temperature ANNEAL_T0
COOL_EPOCHS = 100              # temperature lowered linearly to 0
SMOOTH_EPOCHS = 250            # plain Adam steps of the bend, learning rates annealed
ANNEAL_T0 = 3.0
LANGEVIN_ETA_UM2 = 0.08        # Langevin step (um^2 per epoch)
GRAD_FRACTION = 0.5            # the bend's gradient is averaged over the last half of each epoch's batches
SMOOTH_BEND_LR_UM = 0.2        # smooth phase: Adam step of the bend (um per epoch)
SMOOTH_BEND_HOLD = 0.75        # ... held for this fraction of the smooth phase, then cosine-annealed to 0
SMOOTH_NET_HOLD = 0.5          # networks' learning rate held for this fraction, then cosine-annealed to 1e-8

BATCH_SIZE = 64                # collocation points per batch (2048 per revolution)
LEARNING_RATE = 1e-3           # networks (Adam)
GRAD_CLIP = 30.0               # each network's gradient norm is clipped to this
SEED = 0

# Uncertainty: curvature of U at the estimate from networks re-converged at b_hat -+ UNC_STEP_UM
UNC_STEP_UM = 0.5
UNC_EPOCHS = 80
UNC_LR = 3e-4


# =============================================================================
# FIGURES (step 4)
# =============================================================================
FIGURE_SPEED_HZ = 30.0         # single-file figures use the file closest to this input speed
REPRESENTATIVE_EPOCHS = 400    # representative-file figure: networks re-converged at delta = 0 and at b_hat
