"""
Where every step reads and writes.

    data/{build}/{build}_{speed}Hz.lvm         measurements (one file per input speed)
    results/{build}/tsa.npz                    step 1: TSA of every file
    results/{build}/transfer_function.json     step 2: load-path parameters and theta
    results/{build}/transfer_function_points.csv   step 2: measured accelerance at the mesh harmonics
    results/{build}/joint_bend.json            step 3: bend estimate, its interval, diagnostics, settings
    results/{build}/joint_bend_history.csv     step 3: bend and losses at every epoch
    results/{build}/joint_bend_networks.pt     step 3: trained networks and bend
    results/figures/                           step 4
"""

import glob
import json
import os
import re

import numpy as np

import config


def build_dir(build):
    path = os.path.join(config.RESULTS_DIR, build)
    os.makedirs(path, exist_ok=True)
    return path


def figure_dir():
    path = os.path.join(config.RESULTS_DIR, 'figures')
    os.makedirs(path, exist_ok=True)
    return path


def data_files(build):
    """The build's .lvm files, in order of nominal input speed."""
    files = glob.glob(os.path.join(config.DATA_DIR, build, '*.lvm'))
    if not files:
        raise FileNotFoundError(f"No .lvm files in {os.path.join(config.DATA_DIR, build)}")
    return sorted(files, key=lambda p: int(re.search(r'_(\d+)Hz\.lvm$', p).group(1)))


def save_json(obj, path):
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def load_tsa(build):
    """Step 1 output: dict with filenames, rotation_freqs (Hz), tsa (n_files, samples_per_rotation), n_revolutions."""
    path = os.path.join(build_dir(build), 'tsa.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run step1_compute_tsa.py first")
    d = np.load(path)
    return {k: d[k] for k in d.files}


def load_transfer_function(build):
    path = os.path.join(build_dir(build), 'transfer_function.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run step2_learn_transfer_function.py first")
    return load_json(path)


def load_joint_bend(build):
    path = os.path.join(build_dir(build), 'joint_bend.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run step3_estimate_bend.py first")
    return load_json(path)


def parse_builds(arg):
    """--builds argument (comma-separated, or 'all') to a list of build names."""
    builds = list(config.BUILDS) if arg in (None, 'all') else [b.strip() for b in arg.split(',') if b.strip()]
    unknown = [b for b in builds if b not in config.BUILDS]
    if unknown:
        raise SystemExit(f"Unknown build(s) {unknown}; choose from {list(config.BUILDS)}")
    return builds
