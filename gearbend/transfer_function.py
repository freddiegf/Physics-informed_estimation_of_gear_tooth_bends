"""
Load path from the gear mesh to the accelerometer: a modal accelerance with real residues R_k,

    H(omega) = sum_k R_k (-omega^2) / (omega_k^2 - omega^2 + 2j zeta_k omega_k omega),

identified from healthy forcing and measured acceleration at the mesh harmonics of every file of a build.

    mesh_harmonic_points   H1 estimate of H at each mesh harmonic of each file
    fit_load_path          natural frequencies, damping ratios, residues and the angular offset theta
    accelerance            evaluate H(omega)
    advance                shift a signal earlier by tau (aligns the measurement with the mesh model)

Angular offset: the encoder's once-per-revolution mark is at an unknown angle theta from tooth 0 of the
mesh model.  One theta is shared by all files of a build, so file f is delayed by tau_f = theta / (2 pi f_rot).

Fit (two levels): for given (f_n, zeta, theta) the residues follow by linear least squares on the
receptance H / (-omega^2) (real and imaginary parts stacked); (f_n, zeta, theta) minimise
    sum (log10|H_meas| - log10|H_fit|)^2 + PHASE_WEIGHT * sum angle(H_meas e^{j omega tau} / H_fit)^2,
from starting points made of the measured receptance's peaks (log-log detrended) and the given candidate
frequencies: every combination of n_modes candidates is scored over a coarse theta sweep, and the best
ten are polished with L-BFGS-B, Nelder-Mead, and L-BFGS-B from the Nelder-Mead result.
"""

from itertools import combinations

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize


def accelerance(omega, f_ns, zetas, residues):
    """Modal accelerance H(omega) (m s^-2 N^-1) at angular frequencies omega (rad/s)."""
    H = np.zeros_like(omega, dtype=complex)
    for f_n, zeta, R in zip(f_ns, zetas, residues):
        w_n = 2 * np.pi * f_n
        H += (R + 0j) * (-omega ** 2) / (w_n ** 2 - omega ** 2 + 1j * 2 * zeta * w_n * omega)
    return H


def advance(x, tau, dt):
    """x shifted earlier in time by tau (periodic, via the DFT): aligns a measurement delayed by tau."""
    N = len(x)
    omega = 2 * np.pi * np.fft.rfftfreq(N, d=dt)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(+1j * omega * tau), n=N)


def mesh_harmonic_points(forcing, tsa_list, rotation_freqs, samples_per_rotation, num_teeth, num_harmonics,
                         sideband_hz):
    """
    H1 estimate of the accelerance at mesh harmonics 1..num_harmonics of every file:

        H = sum conj(F) A / sum |F|^2     over the DFT bins within +-sideband_hz of the harmonic,

    with F the forcing and A the TSA acceleration of one revolution.  Returns a dict of arrays (one entry
    per point): file, harmonic, freq_hz, omega, rotation_freq, H (complex accelerance).
    """
    rows = {k: [] for k in ('file', 'harmonic', 'freq_hz', 'omega', 'rotation_freq', 'H')}
    for i, (accel, f_rot) in enumerate(zip(tsa_list, rotation_freqs)):
        dt = 1.0 / f_rot / samples_per_rotation
        F, A = np.fft.rfft(forcing), np.fft.rfft(accel)
        freqs = np.fft.rfftfreq(len(forcing), d=dt)
        for h in range(1, num_harmonics + 1):
            f_mesh = num_teeth * f_rot * h
            band = np.where(np.abs(freqs - f_mesh) <= sideband_hz)[0]
            if len(band) == 0:
                band = np.array([np.argmin(np.abs(freqs - f_mesh))])
            S_ff = np.sum(np.abs(F[band]) ** 2)
            if S_ff > 1e-40:
                for k, v in zip(rows, (i, h, f_mesh, 2 * np.pi * f_mesh, f_rot,
                                       np.sum(np.conj(F[band]) * A[band]) / S_ff)):
                    rows[k].append(v)
    return {k: np.array(v) for k, v in rows.items()}


def fit_load_path(points, n_modes, init_freqs_hz, theta_range_deg, phase_weight, f_n_bounds_pct, zeta_bounds,
                  f_n_max, verbose=True):
    """
    Fit the modal accelerance and the shared angular offset theta to the harmonic points
    (mesh_harmonic_points).  Returns a dict: theta (rad), theta_deg, f_n{k}, zeta{k}, R{k} for k = 1..n_modes,
    the fit cost, R^2 of |H| (accelerance) and R^2 of the complex receptance.
    """
    omega, f_rot = points['omega'], points['rotation_freq']
    H_rec = points['H'] / (-omega ** 2)                                   # receptance
    H_rec_mag = np.abs(H_rec)
    N = len(omega)
    freq_hz = omega / (2 * np.pi)

    def residues(f_ns, zetas, theta):
        """Least-squares residues for given poles and theta, and the theta-aligned receptance."""
        tau = theta / (2 * np.pi * f_rot)                                # delay of each point's file
        H_corr = H_rec * np.exp(1j * omega * tau)
        A = np.zeros((2 * N, n_modes))
        for k in range(n_modes):
            w_n = 2 * np.pi * f_ns[k]
            basis = 1.0 / (w_n ** 2 - omega ** 2 + 2j * zetas[k] * w_n * omega)
            A[:N, k], A[N:, k] = np.real(basis), np.imag(basis)
        x, _, _, _ = lstsq(A, np.concatenate([np.real(H_corr), np.imag(H_corr)]))
        return x.astype(complex), H_corr

    def receptance_fit(f_ns, zetas, C):
        H = np.zeros(N, dtype=complex)
        for k in range(n_modes):
            w_n = 2 * np.pi * f_ns[k]
            H += C[k] / (w_n ** 2 - omega ** 2 + 2j * zetas[k] * w_n * omega)
        return H

    def cost(f_ns, zetas, theta):
        C, H_corr = residues(f_ns, zetas, theta)
        H_fit = receptance_fit(f_ns, zetas, C)
        mag = np.sum((np.log10(H_rec_mag + 1e-30) - np.log10(np.abs(H_fit) + 1e-30)) ** 2)
        return mag + phase_weight * np.sum(np.angle(H_corr * np.conj(H_fit)) ** 2)

    def cost_packed(x):                                                   # x = [f_ns, zetas, theta_deg]
        return cost(x[:n_modes], x[n_modes:2 * n_modes], np.deg2rad(x[2 * n_modes]))

    # 1. Candidate natural frequencies: peaks of the detrended log-log receptance, plus init_freqs_hz
    log_f, log_mag = np.log10(freq_hz), np.log10(H_rec_mag + 1e-30)
    detrended = log_mag - np.polyval(np.polyfit(log_f, log_mag, 1), log_f)
    peaks = []
    for idx in np.argsort(-detrended):
        f = freq_hz[idx]
        if f <= f_n_max and all(abs(f - p) > 100.0 for p in peaks):
            peaks.append(f)
        if len(peaks) >= 4 * n_modes:
            break
    candidates = list(peaks)
    for f in init_freqs_hz:
        if f <= f_n_max and all(abs(f - c) > 100.0 for c in candidates):
            candidates.append(f)
    candidates.sort()

    # 2. Score every combination of candidates (>= 200 Hz apart) over a coarse theta sweep, zeta = 0.1
    zeta0 = np.full(n_modes, 0.1)
    scored = []
    for combo in combinations(candidates, n_modes):
        f_ns = np.array(combo)
        if np.any(np.diff(f_ns) < 200.0):
            continue
        best = min((cost(f_ns, zeta0, np.deg2rad(t)), t) for t in np.linspace(*theta_range_deg, 21))
        scored.append((best[0], f_ns, best[1]))
    scored.sort(key=lambda s: s[0])
    if verbose:
        print(f"  {len(candidates)} candidate natural frequencies {[round(c) for c in candidates]} Hz, "
              f"{len(scored)} combinations scored")

    # 3. Polish the best ten with local optimisers
    polished = []
    for _, f0, t0 in scored[:10]:
        x0 = np.concatenate([f0, zeta0, [t0]])
        bounds = ([(f * (1 - f_n_bounds_pct), min(f * (1 + f_n_bounds_pct), f_n_max)) for f in f0]
                  + [zeta_bounds] * n_modes + [tuple(theta_range_deg)])
        lb = minimize(cost_packed, x0, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-8})
        nm = minimize(cost_packed, x0, method='Nelder-Mead',
                      options={'maxiter': 10000, 'xatol': 1e-8, 'fatol': 1e-12, 'adaptive': True})
        x_nm = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(nm.x, bounds)])
        lb2 = minimize(cost_packed, x_nm, method='L-BFGS-B', bounds=bounds,
                       options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-8})
        polished.append(min([(lb.fun, lb.x), (cost_packed(x_nm), x_nm), (lb2.fun, lb2.x)], key=lambda t: t[0]))
    polished.sort(key=lambda t: t[0])
    valid = [p for p in polished if np.all(np.diff(np.sort(p[1][:n_modes])) >= 10.0)]   # no merged modes
    if not valid:
        raise RuntimeError("Every polished fit has two natural frequencies within 10 Hz")
    best_cost, x = valid[0]

    f_ns, zetas, theta = x[:n_modes], x[n_modes:2 * n_modes], np.deg2rad(x[2 * n_modes])
    C, H_corr = residues(f_ns, zetas, theta)
    H_fit = receptance_fit(f_ns, zetas, C)
    r2_receptance = 1 - np.sum(np.abs(H_corr - H_fit) ** 2) / np.sum(np.abs(H_corr - np.mean(H_corr)) ** 2)
    mag = np.abs(points['H'])
    mag_fit = np.abs(accelerance(omega, f_ns, zetas, np.real(C)))
    r2_accelerance = 1 - np.sum((mag - mag_fit) ** 2) / np.sum((mag - np.mean(mag)) ** 2)

    params = {'n_modes': n_modes, 'theta': float(theta), 'theta_deg': float(x[2 * n_modes]),
              'cost': float(best_cost), 'r_squared': float(r2_accelerance),
              'r_squared_receptance': float(r2_receptance), 'num_points': N}
    for k in range(n_modes):
        params.update({f'f_n{k + 1}': float(f_ns[k]), f'zeta{k + 1}': float(zetas[k]), f'R{k + 1}': float(np.real(C[k]))})
    return params


def modal_parameters(params):
    """(natural frequencies Hz, damping ratios, residues) of a fitted load path."""
    n = params['n_modes']
    return ([params[f'f_n{k}'] for k in range(1, n + 1)], [params[f'zeta{k}'] for k in range(1, n + 1)],
            [params[f'R{k}'] for k in range(1, n + 1)])
