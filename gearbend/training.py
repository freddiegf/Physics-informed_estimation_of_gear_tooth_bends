"""
Training of the joint bend PINN (gearbend/pinn.py) and the uncertainty of its bend.

The bend b is shared by every file of a build and is moved on the objective

    U(b) = N_EFF / 2 * sum_f log L_f(b),

the negative log-likelihood of N_EFF independent Gaussian observations per file with each file's noise
level unknown (integrated out), L_f the file's converged PINN loss.  The networks are trained on the plain
sum of the L_f throughout.  Schedule (train_joint_bend):

    warm-up   b held at its start, networks fitted                                    (Adam, constant rate)
    explore   one Langevin step of b per epoch at temperature T0:                    b <- b - eta dU/db + sqrt(2 eta T) xi
              carries b over the shallow local minima below ~2 um (a small bend keeps the bent tooth in
              contact and barely changes the forcing)
    cool      the same, with T lowered linearly to 0, so b settles in the deepest basin found
    smooth    one Adam step of b per epoch, held then cosine-annealed to 0; the networks' rate is held then
              cosine-annealed to 1e-8, so b converges while the networks can still follow it

dU/db is averaged over the last GRAD_FRACTION of each epoch's batches (the networks are then closest to
converged at the current b) and each file's loss is normalised by its previous-epoch value, so the
gradient is that of U.  b is kept in BEND_RANGE_UM (reflected during Langevin, clamped during smooth).
"""

import time

import numpy as np
import pandas as pd
import torch


def train_joint_bend(joint, cfg, print_every=10):
    """
    Train the networks and the shared bend with the schedule above.  cfg is the config module.
    Returns the history (one row per epoch: phase, temperature, bend, mean losses per file).
    """
    opt = torch.optim.Adam(joint.network_parameters(), lr=cfg.LEARNING_RATE)
    n_files = len(joint.models)
    n_batches = int(np.ceil(joint.N / cfg.BATCH_SIZE))
    first_grad_batch = int(n_batches * (1 - cfg.GRAD_FRACTION))
    lo, hi = map(float, cfg.BEND_RANGE_UM)
    w, x, c, s = cfg.WARMUP_EPOCHS, cfg.EXPLORE_EPOCHS, cfg.COOL_EPOCHS, cfg.SMOOTH_EPOCHS
    langevin_end, n_epochs = w + x + c, w + x + c + s
    eta = cfg.LANGEVIN_ETA_UM2
    history, scheduler, L_prev = [], None, None
    t_start = time.time()

    for epoch in range(n_epochs):
        phase = 'warmup' if epoch < w else 'explore' if epoch < w + x else 'cool' if epoch < langevin_end else 'smooth'
        T = cfg.ANNEAL_T0 * float(np.clip(1 - (epoch - w - x) / c, 0.0, 1.0)) if phase in ('explore', 'cool') else 0.0
        if epoch == w:
            print(f"  --- epoch {epoch}: Langevin steps of the bend at T = {cfg.ANNEAL_T0:g}, cooled to 0 by "
                  f"epoch {langevin_end} ---")
        if epoch == langevin_end:
            n_hold, floor = cfg.SMOOTH_NET_HOLD * s, 1e-8 / cfg.LEARNING_RATE
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0 if e < n_hold else floor + (1 - floor) * 0.5 * (
                1 + np.cos(np.pi * min(1.0, (e - n_hold) / (s - n_hold)))))
            bend_opt = torch.optim.Adam([joint.bend_um], lr=cfg.SMOOTH_BEND_LR_UM)
            print(f"  --- epoch {epoch}: smooth phase (b = {joint.bend_um.item():.3f} um) ---")

        # One pass over the revolution in random batches; networks stepped every batch
        perm = torch.randperm(joint.N, device=joint.device)
        sums = np.zeros((n_files, 3))
        g_sum, n_g = torch.zeros_like(joint.bend_um), 0
        for bi in range(n_batches):
            idx = perm[bi * cfg.BATCH_SIZE:(bi + 1) * cfg.BATCH_SIZE]
            opt.zero_grad()
            losses, physics, data = joint.losses(idx)
            sums += torch.stack([losses, physics, data], dim=1).detach().cpu().numpy()
            g = None
            if phase != 'warmup' and bi >= first_grad_batch:      # dU/db on this batch
                U = 0.5 * cfg.N_EFF * torch.sum(losses / torch.as_tensor(L_prev, dtype=losses.dtype, device=losses.device))
                g = torch.autograd.grad(U, joint.bend_um, retain_graph=True)[0]
            losses.sum().backward()
            joint.bend_um.grad = None                             # the bend is stepped once per epoch, below
            if g is not None:
                g_sum += g
                n_g += 1
            joint.clip_gradients(cfg.GRAD_CLIP)
            opt.step()
        if scheduler is not None:
            scheduler.step()

        per_file = sums / n_batches                               # epoch-mean (total, physics, data) per file
        L_prev = per_file[:, 0].copy()
        bend = float(joint.bend_um.detach().cpu().numpy()[0])     # bend used during this epoch

        # One step of the bend per epoch
        if phase == 'smooth':
            x_ = (epoch - langevin_end - cfg.SMOOTH_BEND_HOLD * s) / ((1 - cfg.SMOOTH_BEND_HOLD) * s)
            for group in bend_opt.param_groups:
                group['lr'] = cfg.SMOOTH_BEND_LR_UM * (1.0 if x_ <= 0 else 0.5 * (1 + np.cos(np.pi * min(x_, 1.0))))
            joint.bend_um.grad = g_sum / n_g
            bend_opt.step()
            joint.bend_um.grad = None
            with torch.no_grad():
                joint.bend_um.clamp_(lo, hi)
        if phase in ('explore', 'cool'):
            with torch.no_grad():
                b = joint.bend_um - eta * g_sum / n_g + np.sqrt(2 * eta * T) * torch.randn_like(joint.bend_um) - lo
                joint.bend_um.copy_(lo + (hi - lo) - torch.abs(torch.remainder(b, 2 * (hi - lo)) - (hi - lo)))  # reflect

        mean_loss, mean_phys, mean_data = per_file.mean(axis=0)
        history.append({'epoch': epoch, 'phase': phase, 'temperature': T, 'bend_um': bend,
                        'loss_per_file': mean_loss, 'physics_per_file': mean_phys, 'data_per_file': mean_data})
        if epoch == 0:
            print(f"  first epoch {time.time() - t_start:.1f} s -> about {(time.time() - t_start) * n_epochs * 1.15 / 60:.0f} min")
        if epoch % print_every == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:4d} [{phase:7s}] T {T:4.2f}  b = {bend:6.3f} um  loss/file = {mean_loss:.4f}  "
                  f"[{(time.time() - t_start) / 60:.1f} min]", flush=True)
    return pd.DataFrame(history)


def file_scores(joint, n_eff):
    """Each file's score g_f = dU_f/db, U_f = n_eff/2 log L_f, on the full revolution with the networks as they are."""
    losses, _, _ = joint.losses(torch.arange(joint.N, device=joint.device))
    n = len(losses)
    return np.array([0.5 * n_eff * torch.autograd.grad(losses[i], joint.bend_um, retain_graph=i < n - 1)[0].item()
                     / losses[i].item() for i in range(n)])


def reconverge(joint, bend_um, epochs, lr, cfg, schedule='cosine'):
    """
    Retrain the networks with the bend held at bend_um (Adam from lr; 'cosine': cosine-annealed to 1e-8;
    'hold_cosine': held for half the epochs, then cosine-annealed).  Returns the loss after every epoch.
    """
    with torch.no_grad():
        joint.bend_um.fill_(bend_um)
    opt = torch.optim.Adam(joint.network_parameters(), lr=lr)
    if schedule == 'cosine':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-8)
    else:
        hold = epochs // 2
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 1.0 if e < hold else max(1e-8 / lr, 0.5 * (1 + np.cos(np.pi * (e - hold) / (epochs - hold)))))
    n_batches = int(np.ceil(joint.N / cfg.BATCH_SIZE))
    history = []
    for _ in range(epochs):
        perm = torch.randperm(joint.N, device=joint.device)
        for bi in range(n_batches):
            idx = perm[bi * cfg.BATCH_SIZE:(bi + 1) * cfg.BATCH_SIZE]
            opt.zero_grad()
            joint.losses(idx)[0].sum().backward()
            joint.bend_um.grad = None
            joint.clip_gradients(cfg.GRAD_CLIP)
            opt.step()
        sched.step()
        if schedule != 'cosine':
            history.append(sum(r['loss'] for r in joint.evaluate()))
    return np.array(history)


def bend_uncertainty(joint, cfg):
    """
    Laplace 95% interval of the shared bend, from the trained PINNs alone.  The networks are re-converged
    with the bend held at b1 = max(b_hat - h, 0) and at b2 = b1 + 2h, and the summed scores give the
    curvature kappa = (G(b2) - G(b1)) / (b2 - b1) of U (nats/um^2); sd = 1 / sqrt(kappa).  Each file's score
    at the estimate, divided by kappa, is that file's influence on the estimate.  The networks and the bend
    are restored afterwards.
    """
    b_hat = joint.bend_um.item()
    state = joint.get_state()
    g_hat = file_scores(joint, cfg.N_EFF)
    h = cfg.UNC_STEP_UM
    b1 = max(b_hat - h, float(cfg.BEND_RANGE_UM[0]))
    G = {}
    for b in (b1, b1 + 2 * h):
        reconverge(joint, b, cfg.UNC_EPOCHS, cfg.UNC_LR, cfg, schedule='cosine')
        G[b] = file_scores(joint, cfg.N_EFF).sum()
        print(f"    networks re-converged at b = {b:.3f} um: summed score {G[b]:+.3f} nats/um")
        joint.set_state(state)
    with torch.no_grad():
        joint.bend_um.fill_(b_hat)
    kappa = (G[b1 + 2 * h] - G[b1]) / (2 * h)
    sd = float(kappa ** -0.5) if kappa > 0 else float('nan')
    return {'curvature_nats_per_um2': float(kappa), 'sd_um': sd,
            'ci95_um': [max(0.0, b_hat - 1.96 * sd), b_hat + 1.96 * sd],
            'scores_at_estimate': g_hat.tolist(), 'points_um': [b1, b1 + 2 * h]}
