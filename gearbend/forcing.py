"""
Mesh forcing of the gear pair, with or without a bent pinion tooth (static load sharing).

The gear mesh stiffness (GMS) over one pinion revolution is read from mesh_stiffness.csv.  At every
angle one or two teeth are in contact; the GMS is split between them with a smooth single-pair
stiffness curve fitted to the GMS.  A tooth bent by delta (tip bend, um) is rotated rigidly about its
root, so it meets its mate later: its clearance at the contact point is delta * E(angle), with E the
contact point's offset per unit tip bend projected on the line of action.

The teeth in contact share the transmitted load L = T / r_base.  With stiffnesses k_i and clearances
e_i, the mesh compression c solves  sum_i k_i max(0, c - e_i) = L,  and the effective forcing of a
constant mean-stiffness mesh with the same compression is

    F_eff = -k_mean (c - <c>)                (N; the mean only sets a static deflection)

There are no dynamics in F_eff, so it does not depend on speed.  Two implementations:

    static_forcing          numpy, by bisection on c (load-path fit, figures)
    TorchStaticForcing      torch, in closed form and differentiable in delta (joint bend PINN)

Both are low-passed with the same zero-phase Chebyshev filter (lowpass / TorchStaticForcing.filtered).
"""

import os

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d
from scipy.signal import cheby1, sosfiltfilt, sosfreqz

GMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mesh_stiffness.csv')
PAIR_FIT_DEGREE = 4          # Legendre degree of the single-pair stiffness (higher degrees overfit the GMS steps)
CHEBYSHEV_ORDER, CHEBYSHEV_RIPPLE_DB = 8, 0.1


# =============================================================================
# MESH STIFFNESS AND ITS SHARING BETWEEN THE TEETH IN CONTACT
# =============================================================================

def _load_gms():
    """GMS (N/m) against pinion rotation fraction 0-1 (the CSV holds N/mm)."""
    data = pd.read_csv(GMS_PATH)
    rot, gms = data['cycVctr'].values, data['gmsCyc'].values * 1.0e3
    m = rot <= 1.0
    return rot[m], gms[m]


GMS_ROT, GMS = _load_gms()
GMS_INTERP = interp1d(GMS_ROT, GMS, kind='linear', fill_value='extrapolate')


def _double_contact_fraction(rot, gms, num_teeth=29):
    """
    Fraction alpha of a tooth period spent in double contact (two teeth in mesh): the GMS drops from
    its double- to its single-contact level at f = alpha (f = position in the tooth period, 0-1).
    Found where the stiffness first exceeds 20% of its range, walking back from the minimum.
    """
    k = gms[rot <= 1.0 / num_teeth]
    threshold = k.min() + 0.20 * (k.max() - k.min())
    for i in range(np.argmin(k), -1, -1):
        if k[i] > threshold:
            return (i + 1) / len(k)
    return 0.75


ALPHA = _double_contact_fraction(GMS_ROT, GMS)
CONTACT_RATIO = 1.0 + ALPHA  # a tooth is in mesh for engagement phase 0 <= phi < CONTACT_RATIO (tooth periods)


def _fit_pair_stiffness(rot, gms, num_teeth=29, degree=PAIR_FIT_DEGREE):
    """
    Single-pair stiffness k_pair(phi), phi in [0, CR), fitted to the GMS by least squares on a Legendre
    basis: in double contact the GMS is k_pair(f) + k_pair(f + 1) (entering and leaving tooth), in single
    contact k_pair(f).  Returns the Legendre coefficients (N/m).
    """
    f = (rot * num_teeth) % 1.0
    dbl = f < ALPHA
    basis = lambda phi: np.polynomial.legendre.legvander(2.0 * phi / CONTACT_RATIO - 1.0, degree)
    V = np.vstack([basis(f[dbl]) + basis(f[dbl] + 1.0), basis(f[~dbl])])
    coef, *_ = np.linalg.lstsq(V, np.r_[gms[dbl], gms[~dbl]], rcond=None)
    return coef


PAIR_COEF = _fit_pair_stiffness(GMS_ROT, GMS)


def pair_stiffness(phi):
    """Fitted single-pair stiffness (N/m) at engagement phase phi."""
    return float(np.polynomial.legendre.legval(2.0 * phi / CONTACT_RATIO - 1.0, PAIR_COEF))


def tooth_shares(f):
    """Shares of the GMS carried by the (entering, leaving) tooth at tooth-period position f; they sum to 1."""
    if f >= ALPHA:
        return 1.0, 0.0
    k_p, k_s = pair_stiffness(f), pair_stiffness(f + 1.0)
    return k_p / (k_p + k_s), k_s / (k_p + k_s)


# =============================================================================
# BENT TOOTH GEOMETRY
# =============================================================================

def bend_offset_per_um(phase, module_mm=1.5, pressure_angle_deg=20.0, num_teeth=29, num_teeth_gear=100):
    """
    Clearance of a bent tooth at engagement phase `phase`, per unit tip bend: the tooth rotates rigidly
    about its root, so the offset grows with the contact point's height above the root circle (as a
    fraction of the tooth height), and is projected on the line of action (factor r_base / r).
    """
    m = module_mm * 1e-3
    alpha = np.radians(pressure_angle_deg)
    r_p, r_g = m * num_teeth / 2, m * num_teeth_gear / 2
    r_b, r_root, r_tip = r_p * np.cos(alpha), r_p - 1.25 * m, r_p + m
    s_start = (r_p + r_g) * np.sin(alpha) - np.sqrt((r_g + m) ** 2 - (r_g * np.cos(alpha)) ** 2)
    s_tip = np.sqrt(r_tip ** 2 - r_b ** 2)
    s = s_start + (s_tip - s_start) * np.clip(phase, 0.0, CONTACT_RATIO) / CONTACT_RATIO   # along the line of action
    r = np.sqrt(r_b ** 2 + s ** 2)                                                           # contact radius
    return (r - r_root) / (r_tip - r_root) * r_b / r


def contact_slots(torque, bent_tooth, samples_per_rotation=2048, num_teeth=29, module_mm=1.5,
                  pressure_angle_deg=20.0, num_teeth_gear=100):
    """
    The two teeth that can be in contact at each of samples_per_rotation pinion angles:

        k                (2, N)  stiffness (N/m) of the entering and the leaving tooth (0 if not in mesh)
        offset_per_bend  (2, N)  clearance per unit tip bend (nonzero only for the bent tooth)
        load             float   transmitted load on the line of action (N)
        k_mean           float   mean mesh stiffness (N/m)

    bent_tooth = -1 for a healthy gear.
    """
    theta = np.arange(samples_per_rotation) / samples_per_rotation
    k_total = GMS_INTERP(theta)
    f = (theta * num_teeth) % 1.0
    entering = (theta * num_teeth).astype(int) % num_teeth
    shares = np.array([tooth_shares(fi) for fi in f])
    slots = [(k_total * shares[:, 0], f, entering),
             (np.where(f < ALPHA, k_total * shares[:, 1], 0.0), f + 1.0, (entering - 1) % num_teeth)]
    geometry = dict(module_mm=module_mm, pressure_angle_deg=pressure_angle_deg, num_teeth=num_teeth,
                    num_teeth_gear=num_teeth_gear)
    pitch_radius = module_mm * 1e-3 * num_teeth / 2
    return {
        'k': np.stack([k for k, _, _ in slots]),
        'offset_per_bend': np.stack([np.where(tooth == bent_tooth, bend_offset_per_um(phase, **geometry), 0.0)
                                     for _, phase, tooth in slots]),
        'load': torque / (pitch_radius * np.cos(np.radians(pressure_angle_deg))),
        'k_mean': float(np.mean(k_total)),
    }


# =============================================================================
# FORCING
# =============================================================================

def static_forcing(torque, bend_um=0.0, bent_tooth=-1, samples_per_rotation=2048, **geometry):
    """Unfiltered F_eff (N) over one revolution for a tip bend bend_um on tooth bent_tooth (numpy, bisection)."""
    sl = contact_slots(torque, bent_tooth, samples_per_rotation, **geometry)
    k, e, load = sl['k'], bend_um * 1e-6 * sl['offset_per_bend'], sl['load']
    lo, hi = np.zeros(samples_per_rotation), np.full(samples_per_rotation, 1e-4)
    for _ in range(80):                       # the load carried increases monotonically with c
        c = 0.5 * (lo + hi)
        carried = np.sum(k * np.maximum(0.0, c[None] - e), axis=0)
        lo, hi = np.where(carried < load, c, lo), np.where(carried < load, hi, c)
    c = 0.5 * (lo + hi)
    return -sl['k_mean'] * (c - np.mean(c))


def lowpass(x, fs, cutoff_hz):
    """
    Zero-phase Chebyshev type I low pass (order 8, 0.1 dB ripple) of one periodic revolution: the signal
    is tiled three times, filtered forwards and backwards, and the middle copy returned.
    """
    if cutoff_hz >= fs / 2.0:
        return x.copy()
    sos = cheby1(CHEBYSHEV_ORDER, CHEBYSHEV_RIPPLE_DB, cutoff_hz / (fs / 2.0), btype='low', output='sos')
    n = len(x)
    return sosfiltfilt(sos, np.tile(x, 3))[n:2 * n]


class TorchStaticForcing:
    """
    The static load-sharing forcing in torch, exact at any bend b (um) and differentiable in b, with each
    file's low pass.  Used by the joint bend PINN so the bend's gradient is the model's own.

    With tooth a the one of smaller clearance (e_i = b E_i), the compression is

        c = e_a + L / k_a                          if c <= e_b (tooth b not touching)
        c = (L + k_a e_a + k_b e_b) / (k_a + k_b)  otherwise

    and F_eff = -k_mean (c - <c>).  The case is piecewise constant in b and each case is smooth, so autograd
    gives dc/db.  The low pass is the gain |H(f)|^2 of the zero-phase Chebyshev filter applied to the DFT
    of one revolution at the file's sample rate; with real modal residues mode k is forced by R_k F_eff.
    Units inside: um and N/um.
    """

    def __init__(self, files, torque, tooth, residues, samples_per_rotation, lowpass_hz, device, **geometry):
        sl = contact_slots(torque, tooth, samples_per_rotation, **geometry)
        self.N, self.device = samples_per_rotation, device
        self.load = float(sl['load'])
        self.k_mean = sl['k_mean'] * 1e-6                                         # N/um
        gains = []
        for f in files:
            fs = 1.0 / f['dt']
            g = np.ones(samples_per_rotation // 2 + 1)
            if lowpass_hz < fs / 2:
                sos = cheby1(CHEBYSHEV_ORDER, CHEBYSHEV_RIPPLE_DB, lowpass_hz / (fs / 2), btype='low', output='sos')
                g = np.abs(sosfreqz(sos, worN=np.fft.rfftfreq(samples_per_rotation, d=f['dt']), fs=fs)[1]) ** 2
            gains.append(g)
        arrays = {'k': sl['k'] * 1e-6, 'E': sl['offset_per_bend'], 'gain': np.array(gains), 'R': np.array(residues)}
        self.t = {dt: {n: torch.tensor(a, dtype=dt, device=device) for n, a in arrays.items()}
                  for dt in (torch.float32, torch.float64)}

    def raw(self, b):
        """Unfiltered F_eff (N) at bends b (um, tensor), shape b.shape + (N,)."""
        t = self.t[b.dtype]
        k, e = t['k'], b[..., None, None] * t['E']                          # (2, N), (..., 2, N)
        e = torch.where(k > 0, e, torch.full_like(e, 1e6))                  # a tooth out of mesh never touches
        a_first = e[..., 0, :] <= e[..., 1, :]
        ka, kb = torch.where(a_first, k[0], k[1]), torch.where(a_first, k[1], k[0])
        ea, eb = torch.where(a_first, e[..., 0, :], e[..., 1, :]), torch.where(a_first, e[..., 1, :], e[..., 0, :])
        c_one = ea + self.load / ka
        c_two = (self.load + ka * ea + kb * torch.where(kb > 0, eb, torch.zeros_like(eb))) / (ka + kb)
        c = torch.where((kb > 0) & (c_one > eb), c_two, c_one)
        return -self.k_mean * (c - c.mean(dim=-1, keepdim=True))

    def filtered(self, i, b):
        """File i's low-passed F_eff at bends b, shape b.shape + (N,)."""
        F = torch.fft.rfft(self.raw(b), dim=-1) * self.t[b.dtype]['gain'][i]
        return torch.fft.irfft(F, n=self.N, dim=-1)
