"""
Figures (vector PDFs at printed size: 8 pt text, Arial).  Called by step4_plot_results.py.

    Method and data      plot_mesh_stiffness, plot_forcing, plot_tsa, plot_spectra
    Load path            plot_transfer_function
    Joint bend estimate  plot_bend_trajectories, plot_losses, plot_estimates, plot_influence
    Representative file  plot_file_traces, plot_file_difference, plot_file_tooth_rms
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, MultipleLocator, NullFormatter, ScalarFormatter

TWO_PANEL = (3.1, 2.4)        # 0.48 \textwidth
FULL_WIDTH = (6.5, 2.6)       # \textwidth
SMALL_PANEL = (2.07, 1.8)     # 0.32 \textwidth
LINE_WIDTH = 1.0
MARKER_SIZE = 3

# One colour and marker per build (Okabe-Ito palette); other builds fall back to grey
BUILD_STYLE = {
    'healthy':         dict(color='#009E73', marker='o'),
    'healthy_rebuild': dict(color='#CC79A7', marker='D'),
    'bend_10um':       dict(color='#0072B2', marker='s'),
    'bend_50um':       dict(color='#D55E00', marker='^'),
}
TRACES = {                    # representative-file figures
    'measured': dict(color='0.45', linestyle='-', linewidth=0.8, label='Measured TSA'),
    'healthy':  dict(color='#D55E00', linestyle='--', linewidth=LINE_WIDTH, label=r'PINN, $\delta = 0$'),
    'estimate': dict(color='#0072B2', linestyle='-', linewidth=LINE_WIDTH, label=r'PINN, $\delta = \hat{\delta}$'),
}
PHASE_SHADE = {'explore': '0.86', 'cool': '0.93'}
WINDOW_COLOUR = '0.85'
BEND_LABEL = r'Tooth bend $\delta$ (µm)'
SPEED_LABEL = r'Input speed $f_\mathrm{rot}$ (Hz)'
ANGLE_LABEL = 'Input shaft angle (°)'
ACCEL_LABEL = r'Acceleration (m s$^{-2}$)'

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
    'lines.linewidth': LINE_WIDTH, 'lines.markersize': MARKER_SIZE, 'axes.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def style(build):
    return BUILD_STYLE.get(build, dict(color='0.4', marker='x'))


def style_axes(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.minorticks_on()
    ax.grid(True, which='major', alpha=0.25)
    ax.grid(True, which='minor', alpha=0.10)


def angle_axis(ax, num_teeth, major=60, xlim=(0, 360)):
    ax.set_xlim(*xlim)
    ax.set_xlabel(ANGLE_LABEL)
    style_axes(ax)
    ax.xaxis.set_major_locator(MultipleLocator(major))
    ax.xaxis.set_minor_locator(MultipleLocator(360.0 / num_teeth))      # one minor tick per tooth


def save(fig, folder, name):
    fig.tight_layout(pad=0.5)
    path = os.path.join(folder, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {path}")


# =============================================================================
# METHOD AND DATA
# =============================================================================

def plot_mesh_stiffness(rot_fraction, stiffness_n_per_m, num_teeth, folder):
    fig, ax = plt.subplots(figsize=TWO_PANEL)
    ax.plot(rot_fraction * 360.0, stiffness_n_per_m / 1e6, color='k', linewidth=LINE_WIDTH)
    ax.set_ylabel(r'Mesh stiffness (MN m$^{-1}$)')
    angle_axis(ax, num_teeth)
    save(fig, folder, 'mesh_stiffness.pdf')


def plot_forcing(F_healthy, F_bent, bend_um, num_teeth, folder):
    """Healthy and bent effective forcing over one revolution."""
    angle = 360.0 * np.arange(len(F_healthy)) / len(F_healthy)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH[0], 2.2))
    ax.plot(angle, F_bent, color=TRACES['estimate']['color'], linewidth=LINE_WIDTH, label=f'{bend_um:g} µm bend')
    ax.plot(angle, F_healthy, color=TRACES['healthy']['color'], linestyle='--', linewidth=LINE_WIDTH, label='Healthy')
    ax.set_ylabel(r'Effective forcing $F_\mathrm{eff}$ (N)')
    angle_axis(ax, num_teeth)
    ax.legend(frameon=False, loc='lower right', ncol=2, handlelength=2.0)
    save(fig, folder, 'forcing_healthy_vs_bent.pdf')


def plot_tsa(signals, num_teeth, folder, shift_deg=None):
    """
    TSA of one file per build on one y-scale.  signals: {build: tsa}.  shift_deg {build: deg} rotates a
    plot for display only, so a feature is not split across 0/360 deg.
    """
    lim = 1.05 * max(np.abs(y).max() for y in signals.values())
    for build, y in signals.items():
        shift = int(round((shift_deg or {}).get(build, 0.0) / 360.0 * len(y)))
        fig, ax = plt.subplots(figsize=SMALL_PANEL)
        ax.plot(360.0 * np.arange(len(y)) / len(y), np.roll(y, shift), color='k', linewidth=0.6)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel(ACCEL_LABEL)
        angle_axis(ax, num_teeth, major=90)
        save(fig, folder, f'tsa_{build}.pdf')


def plot_spectra(freqs_raw, amps_raw, freqs_tsa, amps_tsa, build, folder, max_hz=6000):
    """Amplitude spectrum of one file before and after TSA, on one amplitude scale."""
    top = 1.05 * max(amps_raw[freqs_raw <= max_hz].max(), amps_tsa[freqs_tsa <= max_hz].max())
    for name, fr, am in (('raw', freqs_raw, amps_raw), ('tsa', freqs_tsa, amps_tsa)):
        m = fr <= max_hz
        fig, ax = plt.subplots(figsize=TWO_PANEL)
        ax.plot(fr[m], am[m], color='k', linewidth=0.5)
        ax.set_xlim(0, max_hz)
        ax.set_ylim(0, top)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel(r'Amplitude (m s$^{-2}$)')
        style_axes(ax)
        save(fig, folder, f'spectrum_{name}_{build}.pdf')


# =============================================================================
# LOAD PATH
# =============================================================================

def plot_transfer_function(curves, folder, freq_range=(400, 4000), ticks=(500, 1000, 2000, 4000)):
    """
    Measured accelerance at the mesh harmonics and the three-mode fit, magnitude and phase, one pair of
    figures per build on shared axes.  curves: {build: dict(f_pts, H_pts (theta-aligned), f_fit, H_fit)}.
    The measured phase is shifted by whole turns to the branch of the fitted curve.
    """
    mag_top = 1.05 * max(max(np.abs(c['H_pts']).max(), np.abs(c['H_fit']).max()) for c in curves.values())
    for i, (build, c) in enumerate(curves.items()):
        phase_fit = np.degrees(np.unwrap(np.angle(c['H_fit'])))
        phase_pts = np.degrees(np.angle(c['H_pts']))
        near = np.interp(c['f_pts'], c['f_fit'], phase_fit)
        phase_pts += 360.0 * np.round((near - phase_pts) / 360.0)
        for kind, y_fit, y_pts, ylabel in (
                ('magnitude', np.abs(c['H_fit']), np.abs(c['H_pts']), r'$|H|$ (m s$^{-2}$ N$^{-1}$)'),
                ('phase', phase_fit, phase_pts, r'Phase of $H$ (°)')):
            fig, ax = plt.subplots(figsize=TWO_PANEL)
            ax.plot(c['f_fit'], y_fit, color='k', linewidth=LINE_WIDTH, label='Three-mode fit')
            ax.plot(c['f_pts'], y_pts, linestyle='none', marker='o', markersize=MARKER_SIZE, color='#0072B2',
                    alpha=0.8, label='Measured')
            ax.set_xscale('log')
            ax.set_xlim(*freq_range)
            if kind == 'magnitude':
                ax.set_ylim(0, mag_top)
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel(ylabel)
            style_axes(ax)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                ax.legend(frameon=False, loc='upper left' if kind == 'magnitude' else 'lower left', handlelength=1.6)
            save(fig, folder, f'transfer_function_{kind}_{build}.pdf')


# =============================================================================
# JOINT BEND ESTIMATE
# =============================================================================

def shade_phases(ax, h):
    """Shade the explore and cool epochs; name every phase along the top."""
    for phase, name in (('warmup', 'Warm-\nup'), ('explore', 'Explore'), ('cool', 'Cool'), ('smooth', 'Smooth')):
        e = h.loc[h['phase'] == phase, 'epoch']
        if not len(e):
            continue
        if phase in PHASE_SHADE:
            ax.axvspan(e.min(), e.max() + 1, color=PHASE_SHADE[phase], linewidth=0, zorder=0)
        ax.annotate(name, xy=((e.min() + e.max() + 1) / 2, 0.99), xycoords=('data', 'axes fraction'),
                    ha='center', va='top', fontsize=7, color='0.35', linespacing=1.0)


def plot_bend_trajectories(runs, labels, folder):
    """Shared bend against epoch for every build.  runs: {build: dict(history, summary)}."""
    fig, ax = plt.subplots(figsize=TWO_PANEL)
    h0 = next(iter(runs.values()))['history']
    shade_phases(ax, h0)
    for b, r in runs.items():
        ax.plot(r['history']['epoch'], r['history']['bend_um'], color=style(b)['color'], linewidth=LINE_WIDTH,
                label=labels[b])
    ax.set_xlabel('Epoch')
    ax.set_ylabel(BEND_LABEL)
    ax.set_ylim(-0.3, max(12, max(r['history']['bend_um'].max() for r in runs.values()) + 1))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.set_xlim(0, h0['epoch'].max() + 1)
    style_axes(ax)
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.4,
              columnspacing=1.0, borderaxespad=0.2)
    save(fig, folder, 'joint_bend_trajectory.pdf')


def plot_losses(runs, labels, folder):
    """Mean total PINN loss per file against epoch for every build."""
    fig, ax = plt.subplots(figsize=TWO_PANEL)
    h0 = next(iter(runs.values()))['history']
    shade_phases(ax, h0)
    for b, r in runs.items():
        ax.plot(r['history']['epoch'], r['history']['loss_per_file'], color=style(b)['color'], linewidth=LINE_WIDTH,
                label=labels[b])
    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total loss per file (normalised)')
    ax.set_xlim(0, h0['epoch'].max() + 1)
    ax.set_ylim(8e-2, 3)
    style_axes(ax)
    ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.9), handlelength=1.6)
    save(fig, folder, 'joint_bend_loss.pdf')


def plot_estimates(runs, labels, folder):
    """Bend estimate of every build with its 95% interval."""
    fig, ax = plt.subplots(figsize=TWO_PANEL)
    builds = list(runs)
    for x, b in enumerate(builds):
        s, st = runs[b]['summary'], style(b)
        est, (lo, hi) = s['bend_um'], s['ci95_um']
        ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], color=st['color'], linestyle='none', elinewidth=1.2,
                    capsize=4, capthick=1.2)
        ax.plot(x, est, marker=st['marker'], color=st['color'], markersize=MARKER_SIZE + 2, linestyle='none')
    ax.set_xticks(range(len(builds)))
    ax.set_xticklabels([labels[b].replace(' (', '\n(') for b in builds])
    ax.set_xlim(-0.5, len(builds) - 0.5)
    ax.set_xlabel('Build (seeded bend)')
    ax.set_ylabel(r'Estimated bend $\hat{\delta}$ (µm)')
    ax.set_ylim(-0.3, max(10, max(r['summary']['ci95_um'][1] for r in runs.values()) + 1))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    style_axes(ax)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    save(fig, folder, 'joint_bend_estimates.pdf')


def plot_influence(runs, labels, folder):
    """Each file's influence on its build's estimate (the shift if it were left out, to first order)."""
    fig, ax = plt.subplots(figsize=TWO_PANEL)
    ax.axhline(0, color='k', linewidth=0.6)
    for b, r in runs.items():
        files = sorted(r['summary']['files'], key=lambda f: f['rotation_freq_hz'])
        ax.plot([f['rotation_freq_hz'] for f in files], [f['influence_um'] for f in files], color=style(b)['color'],
                marker=style(b)['marker'], linewidth=0.6, markersize=MARKER_SIZE + 0.5, label=labels[b])
    ax.set_xlabel(SPEED_LABEL)
    ax.set_ylabel('Shift of the estimate if the\nfile were left out (µm)')
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    style_axes(ax)
    ax.legend(frameon=False, loc='best', handlelength=1.6)
    save(fig, folder, 'joint_bend_influence.pdf')


# =============================================================================
# REPRESENTATIVE FILE: TRAINED PINN AT DELTA = 0 AND AT THE ESTIMATE
# =============================================================================

def plot_file_traces(c, build, num_teeth, folder, zoom_deg=(0, 100)):
    """Measured TSA and the PINN's acceleration at delta = 0 and delta_hat, full revolution and zoomed."""
    for name, figsize, xlim, legend in (('revolution', FULL_WIDTH, (0, 360), True),
                                        ('zoom', TWO_PANEL, zoom_deg, False)):
        fig, ax = plt.subplots(figsize=figsize)
        ax.axvspan(*c['window_deg'], color=WINDOW_COLOUR, linewidth=0, zorder=0)
        ax.plot(c['angle_deg'], c['measured'], **TRACES['measured'])
        ax.plot(c['angle_deg'], c['healthy_pred'], **TRACES['healthy'])
        ax.plot(c['angle_deg'], c['estimate_pred'], **TRACES['estimate'])
        ax.set_ylabel(ACCEL_LABEL)
        angle_axis(ax, num_teeth, major=60 if xlim[1] - xlim[0] > 180 else 20, xlim=xlim)
        if legend:
            ax.legend(frameon=False, loc='upper right', ncol=3, handlelength=2.0)
        save(fig, folder, f'representative_{name}_{build}.pdf')


def plot_file_difference(c, build, num_teeth, folder, zoom_deg=(0, 100), size=(3.55, 2.9)):
    """What the healthy PINN misses (measured - PINN at 0) and what the bend adds (PINN at delta_hat - at 0)."""
    fig, ax = plt.subplots(figsize=size)
    ax.axvspan(*c['window_deg'], color=WINDOW_COLOUR, linewidth=0, zorder=0)
    ax.axhline(0, color='0.6', linewidth=0.5, zorder=1)
    ax.plot(c['angle_deg'], c['measured'] - c['healthy_pred'], color='0.6', linewidth=0.8,
            label=r'Measured $-$ PINN at $\delta = 0$')
    ax.plot(c['angle_deg'], c['estimate_pred'] - c['healthy_pred'], color=TRACES['estimate']['color'], linewidth=1.4,
            label=r'PINN at $\hat{\delta}$ $-$ PINN at $\delta = 0$')
    ax.set_ylabel(r'Acceleration difference (m s$^{-2}$)')
    angle_axis(ax, num_teeth, major=20, xlim=zoom_deg)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.3 * (hi - lo))                                 # room for the legend
    ax.legend(frameon=False, loc='upper left', handlelength=1.6, fontsize='small')
    save(fig, folder, f'representative_difference_{build}.pdf')


def tooth_rms(angle_deg, x, num_teeth):
    """RMS in each tooth period; x is (N,) or (N, n_modes), the latter combined as the L2 norm over modes."""
    x2 = x ** 2 if x.ndim == 1 else np.sum(x ** 2, axis=1)
    tooth = np.floor(angle_deg / (360.0 / num_teeth)).astype(int)
    return np.array([np.sqrt(np.mean(x2[tooth == j])) for j in range(num_teeth)])


def plot_file_tooth_rms(c, build, num_teeth, folder, size=(2.85, 2.9)):
    """Data (top) and physics (bottom) residual RMS per tooth period, at delta = 0 and delta_hat."""
    j = np.arange(num_teeth)
    lo, hi = np.array(c['window_deg']) / (360.0 / num_teeth)
    fig, axes = plt.subplots(2, 1, figsize=size, sharex=True)
    for ax, kind, label in zip(axes, ('data_res', 'phys_res'), ('Data residual', 'Physics residual')):
        ax.axvspan(np.floor(lo) - 0.5, np.ceil(hi) - 0.5, color=WINDOW_COLOUR, linewidth=0, zorder=0)
        for key, dx in (('healthy', -0.2), ('estimate', 0.2)):
            ax.bar(j + dx, tooth_rms(c['angle_deg'], c[f'{key}_{kind}'], num_teeth), width=0.4,
                   color=TRACES[key]['color'], label=TRACES[key]['label'].replace('PINN, ', ''))
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f'{label}\nRMS (m s$^{{-2}}$)')
        style_axes(ax)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(False, axis='x', which='both')
    axes[0].legend(frameon=False, loc='upper right', handlelength=1.2)
    axes[1].set_xlim(-0.8, num_teeth - 0.2)
    axes[1].set_xlabel('Tooth period')
    save(fig, folder, f'representative_tooth_rms_{build}.pdf')
