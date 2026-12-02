# Physics-informed estimation of gear tooth bends

**Frederick Goodfellow** · ORCID [0009-0006-1949-0881](https://orcid.org/0009-0006-1949-0881)

Code and data for the submitted paper *Estimating micron-scale tooth bends in spur gears without fault data using a
physics-informed neural network with a trainable bend*.

From casing vibration measured at several shaft speeds, the pipeline estimates the tip bend (µm) of one
pinion tooth. No fault data are used for training. One physics-informed neural network (PINN) is trained
per measurement file. All the networks of a gearbox build share a single trainable bend, which enters the
model only through the gear-mesh forcing. The bend that lets the networks explain every file while obeying
the gearbox's identified dynamics is the estimate.

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py                       # all steps, all builds (about 1 h on a laptop CPU)
python run_pipeline.py --builds bend_10um    # one build
python run_pipeline.py --steps 4             # figures only, from the saved results
```

Each step can also be run on its own, e.g. `python step3_estimate_bend.py --builds healthy`. Every setting
is in [`config.py`](config.py).

## Pipeline

```text
data/{build}/*.lvm
   │
   ▼  step1_compute_tsa.py              time synchronous average: one averaged revolution per file
results/{build}/tsa.npz
   │
   ▼  step2_learn_transfer_function.py  load path: 3-mode accelerance + angular offset θ, per build
results/{build}/transfer_function.json
   │
   ▼  step3_estimate_bend.py            joint bend PINN: one network per file, one shared bend
results/{build}/joint_bend.json
   │
   ▼  step4_plot_results.py             figures
results/figures/*.pdf
```

Step 3 dominates the run time (10–15 min per build).

## Repository contents

| File | Role |
|---|---|
| [`config.py`](config.py) | All settings: builds, gear geometry, signal processing, load-path fit, PINN and training schedule |
| [`step1_compute_tsa.py`](step1_compute_tsa.py) | Step 1: TSA of every file of every build |
| [`step2_learn_transfer_function.py`](step2_learn_transfer_function.py) | Step 2: fits each build's load path from healthy forcing and the measured TSA |
| [`step3_estimate_bend.py`](step3_estimate_bend.py) | Step 3: trains the joint bend PINN and computes the 95% interval |
| [`step4_plot_results.py`](step4_plot_results.py) | Step 4: all figures |
| [`run_pipeline.py`](run_pipeline.py) | Runs steps 1–4 in order |
| [`gearbend/tsa.py`](gearbend/tsa.py) | Reading `.lvm` files, filtering, encoder pulses, angular resampling, averaging |
| [`gearbend/forcing.py`](gearbend/forcing.py) | Mesh stiffness, bent-tooth geometry, static load-sharing forcing (numpy and differentiable torch versions), low-pass filter |
| [`gearbend/mesh_stiffness.csv`](gearbend/mesh_stiffness.csv) | Gear mesh stiffness over one pinion revolution (N/mm against rotation fraction) |
| [`gearbend/transfer_function.py`](gearbend/transfer_function.py) | Modal accelerance, H1 estimates at the mesh harmonics, load-path fit |
| [`gearbend/pinn.py`](gearbend/pinn.py) | Per-file network and the batched joint model with the shared bend |
| [`gearbend/training.py`](gearbend/training.py) | Training schedule of the shared bend, uncertainty |
| [`gearbend/plots.py`](gearbend/plots.py) | Figure style and plotting functions |
| [`gearbend/io.py`](gearbend/io.py) | File locations of every step |

## Data

Each build is a separate assembly of the gearbox with one test pinion changed (29 teeth, module 1.5 mm, mating gear
100 teeth, 7.1 N m). The pinions were cut using wire EDM, to result in seeded bends of 0, 10, and 50 microns (with a tolerance of 2 microns). The load path from the mesh to
the accelerometer changes on every rebuild, so it is identified separately for each build. Each file is a
5 s recording at 25.6 kHz at one input speed. It holds X, Y and Z casing acceleration and the
encoder signal (4 pulses per revolution, one of them shorter). The pipeline uses the Y channel.
The acceleration channels are in m s⁻²: the acquisition system applied the accelerometer sensitivity, so
the `Volts` unit label in the `.lvm` headers is a LabVIEW default and does not apply to them.

| Build (`data/` folder) | Seeded bend | Files | Input speeds | Recorded |
|---|---|---|---|---|
| `healthy` | 0 µm | 15 | 20–34 Hz | 13 Feb 2026 |
| `healthy_rebuild` | 0 µm | 12 | 20–31 Hz | 3 Feb 2026 |
| `bend_10um` | 10 µm | 15 | 20–34 Hz | 13 Feb 2026 |
| `bend_50um` | 50 µm | 15 | 20–34 Hz | 11 Feb 2026 |

Files are named `{build}_{speed}Hz.lvm` by nominal input speed; the measured speed, about 0.3 Hz higher,
is computed in step 1.

## Method in brief

**Step 1: TSA.** The acceleration is filtered (mean removed, 50 Hz notch, 3 kHz low pass). It is cut
into revolutions at the short encoder pulse and resampled onto 2048 angles per revolution, piecewise
between pulse edges. It is then averaged over all revolutions (100–171 per file).

**Step 2: load path.** The healthy mesh forcing `F_eff` comes from static load sharing between the teeth
in contact. It is compared with each file's TSA at the first three mesh harmonics: an H1 estimate,
averaged over ±50 Hz. A three-mode accelerance

```text
H(ω) = Σ_k R_k (−ω²) / (ω_k² − ω² + 2j ζ_k ω_k ω)
```

is fitted to all files at once, with one angular offset θ between the encoder mark and tooth 0 of the mesh
model. File f is then delayed by `τ_f = θ / (2π f_rot)`. The residues follow from linear least squares;
the poles and θ come from peak-initialised local optimisation of a log-magnitude plus phase error.

**Step 3: joint bend PINN.** For each file a network maps time over one revolution to three modal
coordinates `q_k(t)`. It uses Fourier features at the shaft harmonics, so it is exactly periodic. Its loss
has two parts:

```text
physics:  q_k'' + 2 ζ_k ω_k q_k' + ω_k² q_k = R_k F_eff(t; δ)
data:     Σ_k q_k'' = a_measured
```

Both are normalised by the file's acceleration variance. The bend δ is shared by all files and enters
only through `F_eff`, which is evaluated exactly and differentiably at every δ. The networks are trained
on the summed loss. δ follows `U(δ) = (N_eff / 2) Σ_f log L_f(δ)` with `N_eff = 29`, through four phases:

1. **Warm-up:** δ held at 0 while the networks fit.
2. **Explore:** Langevin steps at a fixed temperature, to escape the shallow minima of small bends.
3. **Cool:** the temperature falls linearly to 0.
4. **Smooth:** Adam steps on δ.

The 95% interval is `δ̂ ± 1.96 / √κ`, with κ the curvature of U at δ̂, found from networks re-converged at
δ̂ ± 0.5 µm.

**Bent tooth.** The bent tooth is hard-coded as `BENT_TOOTH_INDEX = 3` in [`config.py`](config.py): it is
known for these builds, and each build's θ search range is chosen so that it is tooth 3 of the mesh model.
For a gear whose faulty tooth is unknown, run the joint PINN once per tooth index
(`python step3_estimate_bend.py --tooth N`) and keep the tooth with the lowest loss.

## Results

Outputs of `python run_pipeline.py` (seed 0, CPU), saved in `results/`:

| Build | Seeded bend | Estimated bend | 95% interval | θ | Load-path R² on \|H\| |
|---|---:|---:|---:|---:|---:|
| `healthy` | 0 µm | 0.79 µm | 0.00–2.20 µm | 2.8° | 0.43 |
| `healthy_rebuild` | 0 µm | 1.20 µm | 0.24–2.16 µm | −4.5° | 0.75 |
| `bend_10um` | 10 µm | 7.14 µm | 5.98–8.31 µm | −3.5° | 0.49 |
| `bend_50um` | 50 µm | 5.74 µm | 4.50–6.97 µm | −57.2° | 0.06 |

Both healthy builds give small bends whose intervals reach within about 0.2 µm of zero. The 10 µm build is
estimated at 7.1 µm (interval 6.0–8.3 µm), and the 50 µm build at 5.7 µm, significantly below its seeded bend. 

Per build, `results/{build}/` holds:

| File | Contents |
|---|---|
| `tsa.npz` | TSA of every file (step 1) |
| `transfer_function.json`, `transfer_function_points.csv` | Fitted load path and the measured accelerance points (step 2) |
| `joint_bend.json` | Estimate, interval, per-file losses and influence, and all settings (step 3) |
| `joint_bend_history.csv` | Bend and losses at every epoch (step 3) |
| `joint_bend_networks.pt` | The trained networks (step 3) |
| `representative_file.npz` | Cache for the representative-file figures (step 4) |

All figures are in `results/figures/`.

## Requirements

Python 3.10 or later with numpy, scipy, pandas, matplotlib and PyTorch ([`requirements.txt`](requirements.txt)).
The results above were produced with Python 3.11, numpy 2.1, scipy 1.17, pandas 2.2, matplotlib 3.9 and
PyTorch 2.9 on CPU. Training is seeded; another PyTorch version, thread count or a GPU may change the last
digits of the estimates.

## Citation

If you use this code or data, please cite the paper above (full reference to be added on publication).

## Licence

- **Code** (all `.py` files): [BSD 3-Clause License](LICENSE).
- **Data** (`data/`, `results/` and `gearbend/mesh_stiffness.csv`): [Creative Commons Attribution 4.0
  International (CC BY 4.0)](LICENSE-DATA).
