"""
Joint bend PINN: one network per file of a build and a single trainable tooth bend b shared by all files.

Model of file f (TSA, one revolution, time t):
    modal coordinates q_k(t), k = 1..n_modes, output by the file's network
    physics:  q_k'' + 2 zeta_k omega_k q_k' + omega_k^2 q_k = R_k F_eff(t; b)       (per mode)
    data:     a(t) = sum_k q_k''                                                    (measured acceleration)

with omega_k, zeta_k, R_k the build's load path (step 2) and F_eff(t; b) the low-passed static forcing
with a bend b (um) on the bent tooth.  Each file's loss is

    L_f = LAMBDA_PHYSICS * n_modes * mean_t sum_k (residual_k / a_scale_f)^2 + LAMBDA_DATA * mean_t ((sum_k q_k'' - a) / a_scale_f)^2

with a_scale_f the standard deviation of the file's acceleration.  The bend enters only through F_eff.

    FilePINN         the network of one file: Fourier features at the shaft harmonics -> MLP -> q_k
    JointBendPINN    all files' networks evaluated as one batched model, with the shared bend
    prepare_files    measured TSA of each file aligned with the mesh model, and its scales
"""

import numpy as np
import torch
import torch.nn as nn

from .transfer_function import advance


def prepare_files(tsa, rotation_freqs, filenames, theta, samples_per_rotation):
    """
    Each file's TSA advanced by its delay tau = theta / (2 pi f_rot), so tooth j of the mesh model lines
    up with the measurement, with its acceleration scale (std) and displacement scale (std of the
    acceleration integrated twice in the frequency domain, which sets the networks' output scale).
    """
    files = []
    for y, f_rot, name in zip(tsa, rotation_freqs, filenames):
        dt = 1.0 / f_rot / samples_per_rotation
        tau = theta / (2 * np.pi * f_rot)
        accel = advance(y, tau, dt)
        omega = 2 * np.pi * np.fft.rfftfreq(len(accel), d=1.0 / f_rot / samples_per_rotation)
        disp_fft = -np.fft.rfft(accel) / np.where(np.abs(omega) < 1e-10, 1e-10, omega) ** 2
        disp_fft[0] = 0
        files.append({'filename': str(name), 'rotation_freq': float(f_rot), 'dt': dt, 'tau': tau, 'accel': accel,
                      'a_scale': float(np.std(accel)),
                      'x_scale': float(np.std(np.fft.irfft(disp_fft, n=len(accel))))})
    return files


class FilePINN(nn.Module):
    """
    Network of one file.  Input: normalised time t in [0, 1] over one revolution.  Features: sin and cos of
    every harmonic of the shaft speed up to the low-pass cutoff (capped at 95% of Nyquist), so the output is
    exactly periodic.  Then num_layers GELU layers of hidden_size and a linear output of n_modes, scaled by
    the file's displacement scale.
    """

    def __init__(self, rotation_freq, dt, n_samples, n_modes, hidden_size, num_layers, cutoff_hz, output_scale):
        super().__init__()
        dt_scale = (n_samples - 1) * dt                       # time normalisation: t_norm = t / dt_scale
        nyquist = 0.5 * min(1.0 / dt, 24000.0)
        n_harmonics = max(1, int(np.floor(min(cutoff_hz, 0.95 * nyquist) / rotation_freq)))
        self.register_buffer('freqs', torch.arange(1, n_harmonics + 1, dtype=torch.float32) * (rotation_freq * dt_scale))
        self.num_frequencies = n_harmonics
        self.output_scale = output_scale
        layers = [nn.Linear(2 * n_harmonics, hidden_size), nn.GELU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), nn.GELU()]
        layers.append(nn.Linear(hidden_size, n_modes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, t):
        x = 2 * np.pi * t * self.freqs
        return self.mlp(torch.cat([torch.sin(x), torch.cos(x)], dim=-1)) * self.output_scale


class JointBendPINN:
    """
    The networks of every file of a build, evaluated together, and the shared bend `bend_um`.

    For speed the per-file weights are stacked (the first layer zero-padded to the largest number of
    harmonics, padded features masked to zero), the time derivatives of the outputs are propagated forward
    through the layers in closed form (sin/cos features differentiate analytically; exact GELU:
    s' = Phi + z phi, s'' = phi (2 - z^2)), and the forcing is computed once per step at the shared bend,
    each file's low pass applied as a gain in one batched inverse FFT.

    The per-file networks (`models`) are created first, in file order with the global seed, and hold the
    weights in the saved format (sync_to_models / load_from_models copy between the two).
    """

    def __init__(self, files, forcing, load_path, hidden_size, num_layers, cutoff_hz, lambda_physics, lambda_data,
                 bend_init_um, device):
        f_ns, zetas, residues = load_path
        self.device, self.forcing_model = device, forcing
        self.lambda_physics, self.lambda_data = lambda_physics, lambda_data
        self.n_modes = len(f_ns)
        self.omega_ns = torch.tensor([2 * np.pi * f for f in f_ns], dtype=torch.float32, device=device)
        self.zetas = torch.tensor(zetas, dtype=torch.float32, device=device)
        self.bend_um = nn.Parameter(torch.tensor([bend_init_um], dtype=torch.float32, device=device))
        self.N = len(files[0]['accel'])
        self.t_norm = torch.linspace(0, 1, self.N, device=device).reshape(-1, 1)
        self.models = [FilePINN(f['rotation_freq'], f['dt'], self.N, self.n_modes, hidden_size, num_layers, cutoff_hz,
                                f['x_scale']).to(device) for f in files]

        F, dev = len(files), device
        self.Ks = [m.num_frequencies for m in self.models]
        K = self.K = max(self.Ks)
        freqs, mask = torch.zeros(F, K, device=dev), torch.zeros(F, K, device=dev)
        for i, m in enumerate(self.models):
            freqs[i, :self.Ks[i]] = m.freqs
            mask[i, :self.Ks[i]] = 1.0
        self.w_feat = (2 * np.pi * freqs)[:, None, :]           # (F, 1, K) angular frequency in normalised time
        self.mask = mask[:, None, :]
        self.linears = [[l for l in m.mlp if isinstance(l, nn.Linear)] for m in self.models]
        self.W = [nn.Parameter(w) for w in self._stack_weights()]
        self.b = [nn.Parameter(torch.stack([lin[j].bias.detach() for lin in self.linears]).clone())
                  for j in range(len(self.linears[0]))]
        self.out_scale = torch.tensor([m.output_scale for m in self.models], device=dev)[:, None, None]
        self.dt_scale = torch.tensor([(self.N - 1) * f['dt'] for f in files], device=dev)[:, None, None]
        self.a_scale = torch.tensor([f['a_scale'] for f in files], device=dev)
        self.accel = torch.stack([torch.tensor(f['accel'], dtype=torch.float32, device=dev) for f in files])
        self.file_ids = list(range(F))

    # --- weights ---------------------------------------------------------------------------------
    def _stack_weights(self):
        """Per-file weights stacked, the first layer's sin and cos blocks zero-padded to K harmonics."""
        F, K = len(self.linears), self.K
        W0 = torch.zeros(F, self.linears[0][0].out_features, 2 * K, device=self.device)
        for i, lin in enumerate(self.linears):
            k, w = self.Ks[i], lin[0].weight.detach()
            W0[i, :, :k], W0[i, :, K:K + k] = w[:, :k], w[:, k:2 * k]
        return [W0] + [torch.stack([lin[j].weight.detach() for lin in self.linears]).clone()
                       for j in range(1, len(self.linears[0]))]

    def network_parameters(self):
        return self.W + self.b

    def get_state(self):
        return [p.detach().clone() for p in self.W + self.b]

    def set_state(self, state):
        with torch.no_grad():
            for p, s in zip(self.W + self.b, state):
                p.copy_(s)

    def sync_to_models(self):
        """Write the stacked weights back into the per-file networks (e.g. before saving them)."""
        K = self.K
        with torch.no_grad():
            for i, lin in enumerate(self.linears):
                k = self.Ks[i]
                lin[0].weight.copy_(torch.cat([self.W[0][i, :, :k], self.W[0][i, :, K:K + k]], dim=1))
                for j, layer in enumerate(lin):
                    if j > 0:
                        layer.weight.copy_(self.W[j][i])
                    layer.bias.copy_(self.b[j][i])

    def load_from_models(self):
        """Re-stack the weights from the per-file networks (after loading their state dicts)."""
        self.set_state(self._stack_weights() + [torch.stack([lin[j].bias.detach() for lin in self.linears])
                                                for j in range(len(self.linears[0]))])

    def clip_gradients(self, max_norm):
        """Scale each file's network gradient so its norm is at most max_norm (per network)."""
        params = [p for p in self.network_parameters() if p.grad is not None]
        norms = torch.sqrt(sum((p.grad.reshape(p.shape[0], -1) ** 2).sum(dim=1) for p in params))
        scale = torch.clamp(max_norm / (norms + 1e-12), max=1.0)
        for p in params:
            p.grad.mul_(scale.reshape(-1, *([1] * (p.grad.dim() - 1))))

    # --- model -----------------------------------------------------------------------------------
    def modal(self, t):
        """q, dq/dt and d2q/dt2 (normalised time) of every file's network at times t (B, 1): each (F, B, n_modes)."""
        ph = t[None] * self.w_feat
        s, c, w, m = torch.sin(ph), torch.cos(ph), self.w_feat, self.mask
        x = torch.cat([s * m, c * m], dim=-1)
        dx = torch.cat([w * c * m, -w * s * m], dim=-1)
        d2x = torch.cat([-w * w * s * m, -w * w * c * m], dim=-1)
        last = len(self.W) - 1
        for j, (W, b) in enumerate(zip(self.W, self.b)):
            z = torch.einsum('fbd,fhd->fbh', x, W) + b[:, None, :]
            dz = torch.einsum('fbd,fhd->fbh', dx, W)
            d2z = torch.einsum('fbd,fhd->fbh', d2x, W)
            if j < last:                                          # exact GELU and its derivatives
                Phi = 0.5 * (1.0 + torch.erf(z * 0.7071067811865476))
                phi = torch.exp(-0.5 * z * z) * 0.3989422804014327
                s1 = Phi + z * phi
                x, dx, d2x = z * Phi, s1 * dz, phi * (2.0 - z * z) * dz * dz + s1 * d2z
            else:
                x, dx, d2x = z, dz, d2z
        return x * self.out_scale, dx * self.out_scale, d2x * self.out_scale

    def forcing(self, idx):
        """Per-mode forcing R_k F_eff(t; b) of every file at the collocation points idx: (F, B, n_modes)."""
        b = self.bend_um[0]
        fm = self.forcing_model
        tt = fm.t[b.dtype]
        filt = torch.fft.irfft(torch.fft.rfft(fm.raw(b))[None, :] * tt['gain'][self.file_ids], n=self.N, dim=-1)
        return filt[:, idx, None] * tt['R'][None, None, :]

    def residuals(self, idx):
        """Predicted acceleration (F, B) and physics residuals (F, B, n_modes), m s^-2, at the points idx."""
        q, dq, d2q = self.modal(self.t_norm[idx])
        q_dot, q_ddot = dq / self.dt_scale, d2q / self.dt_scale ** 2
        res = q_ddot + 2 * self.zetas * self.omega_ns * q_dot + self.omega_ns ** 2 * q - self.forcing(idx)
        return q_ddot.sum(dim=2), res

    def losses(self, idx):
        """(total, physics, data) loss of every file on the collocation points idx, each (F,)."""
        pred, res = self.residuals(idx)
        physics = torch.mean(torch.sum((res / self.a_scale[:, None, None]) ** 2, dim=2), dim=1) * self.n_modes
        data = torch.mean(((pred - self.accel[:, idx]) / self.a_scale[:, None]) ** 2, dim=1)
        return self.lambda_physics * physics + self.lambda_data * data, physics, data

    def evaluate(self):
        """Per-file loss, data RMS and physics RMS (m s^-2, RMS over modes) on the full revolution."""
        _, physics, data = self.losses(torch.arange(self.N, device=self.device))
        return [{'loss': (self.lambda_physics * p + self.lambda_data * d).item(),
                 'data_rms': torch.sqrt(d).item() * a, 'physics_rms': torch.sqrt(p / self.n_modes).item() * a}
                for p, d, a in zip(physics, data, self.a_scale.tolist())]
