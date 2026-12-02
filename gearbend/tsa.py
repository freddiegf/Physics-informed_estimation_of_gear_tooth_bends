"""
Time synchronous average (TSA): one averaged revolution of casing acceleration per measurement file.

    read_lvm               the LabVIEW .lvm file: time, acceleration, encoder (tach) signal
    filter_acceleration    remove the mean, the 50 Hz mains line and content above the low-pass cutoff
    detect_pulses          rising/falling edges of the encoder pulses
    find_revolutions       group the pulses into revolutions, starting at the short (once-per-rev) pulse
    resample_to_angle      map every revolution onto a uniform angle grid, piecewise between pulse edges
    compute_tsa            all of the above for one file, then the mean over revolutions
"""

import numpy as np
import pandas as pd
from scipy import interpolate, signal


def read_lvm(path, accel_channel='yAcceleration'):
    """Time (s), acceleration and tach signal of a LabVIEW .lvm file (data after the second header)."""
    with open(path) as fh:
        lines = fh.readlines()
    headers = [i for i, line in enumerate(lines) if '***End_of_Header***' in line]
    df = pd.read_csv(path, sep='\t', skiprows=headers[1] + 1, header=0)
    return df['X_Value'].values, df[accel_channel].values, df['Tach'].values


def filter_acceleration(accel, time, lowpass_hz, notch_hz=50.0):
    """Mean removed, then a 50 Hz notch (Q = 30) and a 4th-order Butterworth low pass, both zero phase."""
    fs = 1.0 / np.mean(np.diff(time))
    x = accel - np.mean(accel)
    b, a = signal.iirnotch(notch_hz, 30, fs)
    x = signal.filtfilt(b, a, x)
    b, a = signal.butter(4, lowpass_hz / (fs / 2.0), btype='low', analog=False)
    return signal.filtfilt(b, a, x)


def detect_pulses(tach, time):
    """
    Start and end times of the encoder pulses (regions where the tach signal is positive), with the
    zero crossings interpolated linearly.  Glitches shorter than 1% of the median pulse are dropped and
    pulses separated by less than 10% of the median width are merged.
    """
    def crossing(i):
        """Time at which the tach signal crosses zero between samples i - 1 and i."""
        if tach[i - 1] == tach[i]:
            return time[i]
        return time[i - 1] + (-tach[i - 1] / (tach[i] - tach[i - 1])) * (time[i] - time[i - 1])

    starts, ends = [], []
    in_pulse = tach[0] > 0
    for i in range(1, len(tach)):
        if not in_pulse and tach[i] > 0:
            starts.append(crossing(i))
            in_pulse = True
        elif in_pulse and tach[i] <= 0:
            ends.append(crossing(i))
            in_pulse = False
    starts, ends = np.array(starts), np.array(ends)

    # Pair every start with the following end
    if len(starts) and len(ends) and ends[0] < starts[0]:          # recording began inside a pulse
        ends = ends[1:]
    n = min(len(starts), len(ends))
    starts, ends = starts[:n], ends[:n]
    if np.any(ends <= starts):
        raise ValueError("Pulse alignment error: some pulse ends occur before starts")

    # Drop glitches, merge pulses split by noise
    widths = ends - starts
    keep = widths >= min(0.001, np.median(widths) * 0.01)
    starts, ends = starts[keep], ends[keep]
    merge_gap = min(0.001, np.median(ends - starts) * 0.1)
    merged = [[starts[0], ends[0]]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - merged[-1][1] < merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = np.array(merged)
    return merged[:, 0], merged[:, 1]


def find_revolutions(starts, ends, pulses_per_rotation):
    """
    Revolution start/end times.  One encoder pulse per revolution is shorter than the others; its
    position in each group of pulses is found by vote over the first 100 revolutions, and every
    revolution starts at the rising edge of that pulse.
    """
    widths = ends - starts
    votes = np.zeros(pulses_per_rotation, dtype=int)
    n_groups = min(100, (len(widths) - pulses_per_rotation + 1) // pulses_per_rotation)
    for i in range(0, n_groups * pulses_per_rotation, pulses_per_rotation):
        group = widths[i:i + pulses_per_rotation]
        j = np.argmin(group)
        if group[j] < 0.8 * np.median(group):
            votes[j] += 1
    first = int(np.argmax(votes))
    idx = np.arange(first, len(starts) - pulses_per_rotation, pulses_per_rotation)
    return starts[idx], starts[idx + pulses_per_rotation]


def resample_to_angle(time, accel, starts, ends, rev_starts, rev_ends, pulses_per_rotation, samples_per_rotation):
    """
    Acceleration on a uniform angle grid, (n_revolutions, samples_per_rotation).

    Each revolution is split into 2 * pulses_per_rotation segments at the pulse edges (pulse on, pulse
    off, ...).  The angular extent of each segment is its mean share of the revolution over all
    revolutions, and time maps linearly to angle within each segment, so speed variations within a
    revolution are followed at the encoder's resolution.
    """
    n_seg = 2 * pulses_per_rotation

    def edges(t0, t1):
        """Segment boundaries (times) of the revolution [t0, t1), or None if a pulse is missing."""
        inside = (starts >= t0) & (starts < t1)
        ps, pe = starts[inside], ends[inside]
        if len(ps) < pulses_per_rotation or len(pe) < pulses_per_rotation:
            return None
        b = [t0]
        for p in range(pulses_per_rotation):
            b.append(pe[p])
            b.append(ps[p + 1] if p < pulses_per_rotation - 1 else t1)
        return np.array(b)

    # Template: mean angular share of each segment
    shares = [[] for _ in range(n_seg)]
    for t0, t1 in zip(rev_starts, rev_ends):
        b = edges(t0, t1)
        if b is not None:
            for k in range(n_seg):
                shares[k].append((b[k + 1] - b[k]) / (t1 - t0))
    mean_share = np.array([np.mean(s) if s else 1.0 / n_seg for s in shares])
    seg_angle = np.concatenate([[0.0], np.cumsum(mean_share / mean_share.sum() * 360.0)])
    seg_angle[-1] = 360.0

    grid = np.linspace(0, 360, samples_per_rotation, endpoint=False)
    revs = []
    for t0, t1 in zip(rev_starts, rev_ends):
        m = (time >= t0) & (time < t1)
        t, a = time[m], accel[m]
        b = edges(t0, t1)
        if len(t) < 2 or b is None:
            continue
        angle = np.zeros_like(t)
        for k in range(n_seg):
            s = (t >= b[k]) & (t < b[k + 1])
            if np.any(s) and b[k + 1] > b[k]:
                angle[s] = seg_angle[k] + (t[s] - b[k]) / (b[k + 1] - b[k]) * (seg_angle[k + 1] - seg_angle[k])
        angle[t >= b[-1]] = 360.0
        order = np.argsort(angle)
        angle, a = angle[order], a[order]
        unique = np.concatenate([[True], np.diff(angle) > 0])
        angle, a = angle[unique], a[unique]
        if len(angle) < 2:
            continue
        revs.append(interpolate.interp1d(angle, a, kind='linear', fill_value='extrapolate', bounds_error=False)(grid))
    return np.array(revs)


def compute_tsa(path, pulses_per_rotation=4, samples_per_rotation=2048, lowpass_hz=3000.0, notch_hz=50.0,
                accel_channel='yAcceleration'):
    """
    TSA of one file.  Returns (tsa, rotation_freq_hz, n_revolutions): tsa is the acceleration averaged
    over every complete revolution at samples_per_rotation equally spaced input-shaft angles, and
    rotation_freq_hz the mean input-shaft speed (mean of 1/period over the revolutions).
    """
    time, accel, tach = read_lvm(path, accel_channel)
    accel = filter_acceleration(accel, time, lowpass_hz, notch_hz)
    starts, ends = detect_pulses(tach, time)
    rev_starts, rev_ends = find_revolutions(starts, ends, pulses_per_rotation)
    periods = np.diff(rev_starts)
    if np.any(np.abs(periods / periods.mean() - 1) > 0.1):
        print(f"  Warning: {path}: some revolution periods differ from the mean by more than 10%")
    revs = resample_to_angle(time, accel, starts, ends, rev_starts, rev_ends, pulses_per_rotation,
                             samples_per_rotation)
    rotation_freq = float(np.mean(1.0 / (rev_ends - rev_starts)))
    return revs.mean(axis=0), rotation_freq, len(revs)
