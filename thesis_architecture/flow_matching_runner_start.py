#!/usr/bin/env python3
"""
flow_matching_runner_particles.py
=================================
Flow-matching trainer for character/shape trajectories with PARTICLE conditioning.

Uses ParticleTokenizer + Cross-Attention.
Conditions on a set of N points sampled uniformly from the target density's support,
with their exact density value mu as a 3rd feature [x, y, mu].
"""

import argparse, os, random, sqlite3, sys, math, json
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import wandb
    _WANDB_OK = True
except ImportError:
    _WANDB_OK = False

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.join(_here, '..')
for _p in (os.path.join(_root, 'bsplinax-main'), os.path.join(_root, 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bsplinax.bspline import BsplineBasisClamped
from flow_matching_cond_particles_start import (
    ParticleCrossAttnFlowNetwork, compute_particle_cfm_loss,
    generate_particle_trajectories,
)

sys.path.append(os.path.join(_here, 'ergodic_dataset_generator'))
from diffusion_cond_particles_start import compute_particle_diffusion_loss
from shape_library import pdf_on_grid
from checkpoint_rotation import nach_zwischenstand, nach_endstand

# Der Startpunkt-Zweig hat eine eigene Datenbank: dort sind die Startpunkte
# gleichverteilt ueber die Flaeche gezogen statt in der linken unteren Ecke,
# und sie enthaelt zusaetzlich die flachen Formen (Sockel, weichgezeichnet,
# breite Moden, Konturen). Ueber --db laesst sich jede andere waehlen.
_DB_PATH = os.path.join(_here, 'ergodic_dataset_generator', 'ergodic_dataset_start.db')


# ===========================================================================
# Helpers
# ===========================================================================

def cp_to_bspline(cps, pts=512, deg=5):
    nxi = cps.shape[0]
    B = np.array(BsplineBasisClamped(
        degree=deg, num_control_points=nxi,
        num_phase_points=pts, compute_derivatives=False).B)
    return B @ cps


# ===========================================================================
# Sampling and Augmentation (GPU)
# ===========================================================================

def augment_batch_torch(x, particles, p_flip=0.2, rot_range=20.0, scale_range=(0.75, 1.25),
                        trans_range=0.08, noise_std=0.01):
    """
    Synchronized vectorized geometric augmentation for trajectory AND particle cloud.
    x: (B, nxi, 2)
    particles: (B, N, 3) where [:,:,:2] is (x,y) and [:,:,2] is mu
    """
    B = x.shape[0]
    device = x.device
    
    centroids = x.clone().mean(dim=1, keepdim=True)
    
    # Random parameters
    angles = (torch.rand(B, device=device) * 2 - 1) * rot_range * (math.pi / 180.0)
    c, s = torch.cos(angles), torch.sin(angles)
    R = torch.stack([
        torch.stack([c, -s], dim=-1),
        torch.stack([s, c], dim=-1)
    ], dim=1)
    
    scales = torch.empty(B, 1, 1, device=device).uniform_(*scale_range)
    trans = torch.empty(B, 1, 2, device=device).uniform_(-trans_range, trans_range)
    flip_mask = torch.rand(B, device=device) < p_flip
    
    def apply_transform(pts):
        out = pts.clone()
        out = torch.bmm((out - centroids), R.transpose(1, 2)) + centroids
        out = (out - centroids) * scales + centroids
        out = out + trans
        out[flip_mask, :, 0] = 1.0 - out[flip_mask, :, 0]
        return out
        
    x_out = apply_transform(x)
    x_out = x_out + torch.randn_like(x_out) * noise_std
    x_out = torch.clamp(x_out, 0.0, 1.0)
    
    part_coords = apply_transform(particles[:, :, :2])
    part_coords = part_coords + torch.randn_like(part_coords) * noise_std
    part_coords = torch.clamp(part_coords, 0.0, 1.0)
    
    # Re-attach mu
    part_out = torch.cat([part_coords, particles[:, :, 2:3]], dim=-1)
    
    return x_out, part_out


def sample_particles(density_grids, shape_indices, N, device, threshold=1e-5, mode='uniform'):
    """
    Samples N particles vectorized over the batch.
    density_grids: (num_total_shapes, H, W)
    shape_indices: (B,) batch indices mapping to the density_grids
    """
    B = shape_indices.shape[0]
    H, W = density_grids.shape[1], density_grids.shape[2]
    
    batch_grids = density_grids[shape_indices].to(device) # (B, H, W)
    batch_grids_flat = batch_grids.view(B, -1)
    
    if mode == 'uniform':
        weights = (batch_grids_flat > threshold).float()
    else:
        weights = batch_grids_flat + 1e-7 # small epsilon
        
    idx = torch.multinomial(weights, num_samples=N, replacement=True)
    
    sy = idx // W
    sx = idx % W
    
    nx = (torch.rand(B, N, device=device) - 0.5) / (W - 1)
    ny = (torch.rand(B, N, device=device) - 0.5) / (H - 1)
    
    px = torch.clamp(sx.float() / (W - 1) + nx, 0.0, 1.0)
    py = torch.clamp(sy.float() / (H - 1) + ny, 0.0, 1.0)
    
    pmu = torch.gather(batch_grids_flat, 1, idx)
    
    particles = torch.stack([px, py, pmu], dim=-1)
    return particles


# ===========================================================================
# Dataset loader
# ===========================================================================

def _load_shapes(nxi, grid_res=128, target_cps=False):
    """`target_cps`: use the DB's exact B-spline `control_points` column
    (written by `generate_dataset_adam_svgd.py`) as targets instead of `nxi`
    waypoints subsampled from the dense trajectory. The subsampled waypoints
    are only an approximation -- rendered as control points they give a
    smoothed, shrunken copy of the solver's curve."""
    conn = sqlite3.connect(_DB_PATH)
    cur  = conn.cursor()
    if target_cps:
        cols = {r[1] for r in cur.execute("PRAGMA table_info(ergodic_pairs)")}
        if 'control_points' not in cols:
            raise SystemExit(f"--target_cps: {_DB_PATH} has no control_points column")
        db_nxi = {r[0] for r in cur.execute("SELECT DISTINCT nxi FROM ergodic_pairs")}
        if db_nxi != {nxi}:
            raise SystemExit(f"--target_cps: DB control points have nxi={sorted(db_nxi)}, --nxi={nxi}")
        cur.execute("SELECT control_points, shape_name, split, density_params FROM ergodic_pairs WHERE split IN ('train', 'val') ORDER BY id ASC")
    else:
        cur.execute("SELECT trajectory, shape_name, split, density_params FROM ergodic_pairs WHERE split IN ('train', 'val') ORDER BY id ASC")
    rows = cur.fetchall()
    conn.close()

    train_shapes = {}
    val_shapes = {}
    train_densities = {}
    val_densities = {}
    
    print(f"  Precomputing {grid_res}x{grid_res} density grids for all shapes (this takes a moment)...")
    # Several rows can share one density (e.g. several start points per density
    # in the Adam-SVGD DB): evaluate each density once. Every row still gets
    # its own copy, as before.
    grid_cache = {}
    for blob, label, split, density_params_str in rows:
        xy = np.frombuffer(blob, dtype=np.float32).reshape(-1, 2)
        idx = np.linspace(0, len(xy) - 1, nxi).astype(int)

        if density_params_str not in grid_cache:
            params = json.loads(density_params_str)
            # We don't need gx, gy for this
            d_map, _, _ = pdf_on_grid(params, resolution=grid_res)
            # Normalize strictly to max=1.0 for consistency
            if d_map.max() > 0:
                d_map /= d_map.max()
            grid_cache[density_params_str] = d_map
        d_map = grid_cache[density_params_str].copy()
            
        if split == 'val':
            key = label if label not in val_shapes else f"{label}#{len(val_shapes)}"
            val_shapes[key] = xy[idx]
            val_densities[key] = d_map
        else:
            key = label if label not in train_shapes else f"{label}#{len(train_shapes)}"
            train_shapes[key] = xy[idx]
            train_densities[key] = d_map
            
    return train_shapes, val_shapes, train_densities, val_densities


def _build_dataset(train_shapes, train_densities, holdout_shapes, holdout_densities, copies_per_char, n_particles, device, sample_mode='uniform', plain_oversample_factor=1.0):
    all_x1 = []
    all_indices = []

    shape_keys = list(train_shapes.keys())
    density_grid_tensors = []

    for i, lbl in enumerate(shape_keys):
        base = train_shapes[lbl]
        d_map = train_densities[lbl]
        density_grid_tensors.append(torch.tensor(d_map, dtype=torch.float32))

        # '#unk' rows are the injected-unknown-region variants from
        # generate_dataset_unknown.py (n_variants=2 per base shape by
        # default), so plain rows are outnumbered 1:2 in the raw DB.
        # plain_oversample_factor lets a finetune rebalance the per-epoch
        # gradient mass back toward plain shapes without touching the DB.
        n_copies = copies_per_char if '#unk' in lbl else max(1, round(copies_per_char * plain_oversample_factor))
        tiled = np.tile(base[None], (n_copies, 1, 1))
        all_x1.append(tiled)
        all_indices.extend([i] * n_copies)

    x1_np = np.concatenate(all_x1, axis=0)
    all_indices = np.array(all_indices)
    
    perm = np.random.permutation(len(x1_np))
    x1 = torch.tensor(x1_np[perm], dtype=torch.float32).to(device)
    shape_indices = torch.tensor(all_indices[perm], dtype=torch.long).to(device)
    
    density_grids_stack = torch.stack(density_grid_tensors).to(device) # (num_train_shapes, 128, 128)
    
    # Precompute sampled particles for holdout shapes for visualization
    holdout_particles = {}
    for lbl, d_map in holdout_densities.items():
        grid_t = torch.tensor(d_map, dtype=torch.float32).unsqueeze(0).to(device)
        idx_t = torch.tensor([0], dtype=torch.long).to(device)
        parts = sample_particles(grid_t, idx_t, n_particles, device=device, mode=sample_mode)
        holdout_particles[lbl] = parts[0]  # (N, 3)

    return x1, shape_indices, density_grids_stack, holdout_particles


# ===========================================================================
# Training
# ===========================================================================

def _atomic_save(obj, path):
    """torch.save to a temp file, then rename: an interrupted save (signal, SIGKILL after the
    120 s grace) can never leave a truncated file under `path`, which would replace the last
    good checkpoint of the same name and pass checkpoint_rotation's size check."""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _backbone_meta(args):
    """Checkpoint keys of the backbone; U-Net runs keep their old dicts (no keys)."""
    if getattr(args, 'backbone', 'unet') != 'dit':
        return {}
    return {'backbone': 'dit', 'dit_depth': args.dit_depth, 'dit_heads': args.dit_heads,
            'dit_mlp_ratio': args.dit_mlp_ratio}


def _objective_meta(args):
    """Checkpoint keys of the training objective; CFM runs keep their old dicts (no keys)."""
    if getattr(args, 'objective', 'cfm') != 'diffusion':
        return {}
    return {'objective': 'diffusion', 'diff_pred': args.diff_pred,
            'diff_schedule': 'cosine-vp', 'diff_eta': args.diff_eta}


def _save_checkpoint(model, optimizer, scheduler, epoch, loss, args):
    os.makedirs(os.path.dirname(args.save_model) or '.', exist_ok=True)
    stem = os.path.splitext(args.save_model)[0]
    path = f"{stem}_{args.run_str}_ep{epoch+1:04d}.pt"
    ckpt_dict = {
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'loss':  loss,
        'nxi':   args.nxi, 'nd': args.nd, 'D': args.D, 'n_particles': args.n_particles,
        'p_drop': args.p_drop, 'cfg_weight': args.cfg_weight,
        'sample_mode': args.sample_mode,
        'lambda_erg': getattr(args, 'lambda_erg', 0.0),
        'erg_K': getattr(args, 'erg_K', 0),
        'erg_pts': getattr(args, 'erg_pts', 0),
        'erg_t_power': getattr(args, 'erg_t_power', 0.0),
    }
    if getattr(args, 'erg_unroll_steps', 0) > 0:
        # opt-in solver-aware ErgLoss (2026-12-10); absent from the dict when off
        ckpt_dict.update(erg_unroll_steps=args.erg_unroll_steps, erg_unroll_weight=args.erg_unroll_weight,
                         erg_unroll_K=args.erg_unroll_K)
    ckpt_dict['db'] = _DB_PATH
    ckpt_dict['n_flat'] = getattr(args, 'n_flat', 0)
    ckpt_dict['start_cond'] = True
    ckpt_dict['target_cps'] = getattr(args, 'target_cps', False)
    ckpt_dict['start_inpaint'] = getattr(args, 'start_inpaint', False)
    ckpt_dict.update(_backbone_meta(args))
    ckpt_dict.update(_objective_meta(args))
    if getattr(args, 'use_wandb', False) and _WANDB_OK and wandb.run is not None:
        ckpt_dict['wandb_id'] = wandb.run.id
    _atomic_save(ckpt_dict, path)
    nach_zwischenstand(stem, args.run_str, path,
                       behalten=getattr(args, "keep_checkpoints", 1))
    return path


def _alte_staende_entfernen(stem, args, neu):
    """Aeltere Checkpoints desselben Laufs loeschen.

    Regelmaessig speichern, aber den Speicher nicht mit Zwischenstaenden
    zumuellen: nach Abschluss oder Abbruch eines Laufs soll genau der
    aktuellste Stand uebrig sein.

    Die Reihenfolge ist der Punkt: der neue Stand ist zu diesem Zeitpunkt
    bereits geschrieben und wird geprueft, *bevor* irgendetwas geloescht wird.
    Andersherum waere ein fehlgeschlagener Schreibvorgang der Verlust des
    ganzen Trainings.

    Geloescht wird ausschliesslich, was zum selben Lauf gehoert — gleicher
    `run_str`, gleiches `_ep####.pt`-Muster. Checkpoints anderer Laeufe im
    selben Verzeichnis bleiben unangetastet, auch aeltere.
    """
    keep = max(1, int(getattr(args, 'keep_checkpoints', 1)))
    if not os.path.isfile(neu) or os.path.getsize(neu) < 1024:
        print(f"  [!] Neuer Checkpoint fehlt oder ist leer ({neu}) — "
              f"alte Staende bleiben stehen.")
        return
    import glob, re
    staende = []
    for f in glob.glob(f"{stem}_{args.run_str}_ep*.pt"):
        m = re.search(r'_ep(\d+)\.pt$', f)
        if m:
            staende.append((int(m.group(1)), f))
    staende.sort()
    for _, alt in staende[:-keep]:
        if os.path.abspath(alt) == os.path.abspath(neu):
            continue
        try:
            os.remove(alt)
            print(f"  alter Stand entfernt: {os.path.basename(alt)}")
        except OSError as e:
            print(f"  [!] konnte {alt} nicht entfernen: {e}")


def _save_viz(model, holdout_shapes, holdout_particles, holdout_densities, title, ep_num, args, device, tag=None):
    out_dir  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Trajectory_data_generator')
    os.makedirs(out_dir, exist_ok=True)
    tag_str  = f"_{tag}" if tag else ""
    viz_path = os.path.join(out_dir, f"{args.run_str}{tag_str}_ep{ep_num:04d}.png")
    model.eval()
    with torch.no_grad():
        visualise_set(model, holdout_shapes, holdout_particles, holdout_densities, title, viz_path, args, device, max_cols=5)
    model.train()
    return viz_path


def train(model, x1_clean, shape_indices, density_grids_stack, loss_fn, args, holdout_shapes=None, holdout_particles=None, holdout_densities=None):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_epochs = getattr(args, 'lr_warmup_epochs', 0)
    if warmup_epochs > 0:
        # AdamW's bias-corrected moment estimates can take oversized first
        # steps even at a low nominal --lr ("cold start"), which matters when
        # finetuning on top of an already-converged checkpoint (no such
        # moment history yet) instead of training from scratch. Linear
        # ramp-up before the usual cosine decay avoids that initial shock.
        warmup  = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1e-2, end_factor=1.0, total_iters=warmup_epochs)
        cosine  = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs - warmup_epochs), eta_min=1e-5)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            opt, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    model.train()

    ergodic = None
    if getattr(args, 'lambda_erg', 0.0) > 0.0:
        from ergodic_metric import ErgodicLoss
        ergodic = ErgodicLoss(
            nxi=args.nxi, K=args.erg_K, pts=args.erg_pts, deg=args.bspline_deg,
            weight=args.lambda_erg, t_power=args.erg_t_power,
            weighted_target=(args.sample_mode == 'uniform'),
            metric=args.erg_metric, sinkhorn_blur=args.sinkhorn_blur,
            sinkhorn_scaling=args.sinkhorn_scaling,
            sinkhorn_ratio=args.sinkhorn_ratio,
            unroll_steps=getattr(args, 'erg_unroll_steps', 0),
            unroll_weight=getattr(args, 'erg_unroll_weight', 0.0),
            unroll_K=getattr(args, 'erg_unroll_K', 10),
        ).to(x1_clean.device)
        print(f"  Ergodic loss term active: {ergodic.extra_repr()}")

    use_cuda    = x1_clean.device.type == 'cuda'
    N           = x1_clean.shape[0]
    start_epoch = 0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=x1_clean.device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"  Resumed from epoch {start_epoch} (loss={ckpt['loss']:.5f})")
        # The diffusion buffer is adopted from the checkpoint on load, so a resume with the
        # wrong --objective / --diff_pred would otherwise train on with the wrong loss.
        want = args.diff_pred if getattr(args, 'objective', 'cfm') == 'diffusion' else None
        if getattr(model, 'diffusion_pred', None) != want:
            raise SystemExit(f"Checkpoint objective (diffusion_pred={model.diffusion_pred}) "
                             f"does not match --objective/--diff_pred ({want})")

    import signal
    class TerminateInterrupt(Exception): pass
    def _sigterm_handler(signum, frame):
        # Slurm sends more than one SIGTERM (scavenger preemption: the --signal one, then
        # its own); a second one must not interrupt the emergency save below.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise TerminateInterrupt()
    signal.signal(signal.SIGTERM, _sigterm_handler)

    from tqdm import tqdm
    pbar = tqdm(range(start_epoch, args.epochs), desc="Training", unit="ep")
    ep  = start_epoch
    avg = 0.0

    try:
        for ep in pbar:
            perm        = torch.randperm(N, device=x1_clean.device)
            ep_loss, nb = 0.0, 0
            ep_parts    = {}

            for i in range(0, N, args.mini_batch):
                idx         = perm[i : i + args.mini_batch]
                batch_clean = x1_clean[idx]
                batch_indices = shape_indices[idx]

                # 1. Sample fresh particles from the base grid!
                particles_clean = sample_particles(density_grids_stack, batch_indices, args.n_particles, x1_clean.device, mode=args.sample_mode)

                # 2. Augment BOTH trajectory and particles synchronously
                batch_aug, particles_aug = augment_batch_torch(
                    batch_clean, particles_clean, noise_std=args.noise_std, p_flip=args.p_flip,
                    rot_range=args.rot_range, scale_range=args.scale_range,
                    trans_range=args.trans_range,
                )

                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type='cuda' if use_cuda else 'cpu',
                    dtype=torch.bfloat16,
                ):
                    loss, parts = loss_fn(
                        model, batch_aug, particles_aug,
                        p_drop=args.p_drop, ergodic=ergodic,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += loss.item()
                for k, v in parts.items():
                    ep_parts[k] = ep_parts.get(k, 0.0) + v.item()
                if ergodic is not None and getattr(ergodic, 'unroll', None) is not None:
                    # opt-in solver-aware term: its raw value, logged next to cfm / erg
                    ep_parts['unroll'] = ep_parts.get('unroll', 0.0) + ergodic.last_unroll.item()
                nb      += 1

            scheduler.step()
            avg    = ep_loss / max(nb, 1)
            avg_parts = {k: v / max(nb, 1) for k, v in ep_parts.items()}
            lr_now = scheduler.get_last_lr()[0]
            if ep % 10 == 0 or ep == args.epochs - 1:
                post = {'loss': f"{avg:.5f}", 'lr': f"{lr_now:.2e}"}
                if 'erg' in avg_parts:
                    main = 'diff' if 'diff' in avg_parts else 'cfm'
                    post[main] = f"{avg_parts[main]:.5f}"
                    post['erg'] = f"{avg_parts['erg']:.2e}"
                if 'unroll' in avg_parts:
                    post['unroll'] = f"{avg_parts['unroll']:.2e}"
                pbar.set_postfix(**post)

            if getattr(args, 'use_wandb', False) and _WANDB_OK:
                log = {'train/loss': avg, 'train/lr': lr_now, 'epoch': ep + 1}
                for k, v in avg_parts.items():
                    log[f'train/{k}'] = v
                if 'erg' in avg_parts:
                    # Contribution actually added to the total, for tuning lambda.
                    log['train/erg_weighted'] = ergodic.weight * avg_parts['erg']
                if 'unroll' in avg_parts:
                    log['train/unroll_weighted'] = ergodic.unroll_weight * avg_parts['unroll']
                wandb.log(log)

            if args.save_every > 0 and (ep + 1) % args.save_every == 0:
                _save_checkpoint(model, opt, scheduler, ep, avg, args)

            if (getattr(args, 'viz_every', 0) > 0
                    and (ep + 1) % args.viz_every == 0
                    and holdout_shapes is not None):
                _save_viz(model, holdout_shapes, holdout_particles, holdout_densities,
                          f"Holdout Shapes - Epoch {ep+1}", ep + 1, args, x1_clean.device)

    except (KeyboardInterrupt, TerminateInterrupt):
        print(f"\n  [!] Training interrupted at epoch {ep+1}. Saving emergency state...")
        _save_checkpoint(model, opt, scheduler, ep, avg, args)
        if holdout_shapes is not None:
            _save_viz(model, holdout_shapes, holdout_particles, holdout_densities,
                      f"Emergency Holdout - Epoch {ep+1}", ep + 1,
                      args, x1_clean.device, tag="emergency")
        sys.exit(0)


# ===========================================================================
# Visualisation
# ===========================================================================

# ── Shared white-inferno colormap (module-level, built once) ─────────────
import matplotlib.colors as _mcolors

_inferno_colors = plt.colormaps['inferno'](np.linspace(0.0, 1.0, 256))
_n_white = 40
for _i in range(_n_white):
    _t = _i / _n_white
    _inferno_colors[_i] = (1 - _t) * np.array([1, 1, 1, 1]) + _t * _inferno_colors[_n_white]
WHITE_INFERNO = _mcolors.LinearSegmentedColormap.from_list('white_inferno', _inferno_colors)


def _draw_traj(ax, base, gen_cps, particles, density_grid, title, bspline_pts=512, bspline_deg=5):
    ax.set_facecolor('white')

    if density_grid is not None:
        d = density_grid.copy()
        if d.max() > 0:
            d /= d.max()
        ax.imshow(d, extent=[0, 1, 0, 1], origin='lower',
                  cmap=WHITE_INFERNO, vmin=0, vmax=1, alpha=0.55, aspect='auto', zorder=0)

    # Particle scatter — small dark dots
    if particles is not None:
        ax.scatter(particles[:, 0], particles[:, 1],
                   c='#444444', s=6, alpha=0.3, zorder=1, edgecolors='none')

    if len(base) >= 6:
        ax.plot(*cp_to_bspline(base, bspline_pts, bspline_deg).T,
                color='#1565C0', lw=2.5, label='Ground Truth', zorder=2)
        ax.scatter(base[:, 0], base[:, 1],
                   color='#1565C0', s=12, alpha=0.5, zorder=2)

    for i, cp in enumerate(gen_cps):
        main_alpha = 0.95 if i == 0 else 0.3
        if len(cp) >= 6:
            ax.plot(*cp_to_bspline(cp, bspline_pts, bspline_deg).T,
                    color='#00C853', lw=2.2, alpha=main_alpha,
                    label='Generated' if i == 0 else '', zorder=3)
        ax.scatter(cp[:, 0], cp[:, 1],
                   color='#00C853', s=8, alpha=max(0.1, main_alpha * 0.65), zorder=3)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=10, color='#1A1A2E', pad=4)
    ax.set_xlabel('x', fontsize=7, color='#555')
    ax.set_ylabel('y', fontsize=7, color='#555')
    ax.tick_params(labelsize=6, colors='#555')
    for spine in ax.spines.values():
        spine.set_color('#ccc')
    ax.grid(True, alpha=0.2, lw=0.4, color='gray')


def visualise_set(model, shapes_dict, particles_dict, densities_dict, title_prefix, save_path,
                  args, device, max_cols=5):
    labels = list(shapes_dict.keys())
    n = len(labels)
    if n == 0:
        return
    n_cols = min(n, max_cols)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(4.5 * n_cols, 5 * n_rows),
                              facecolor='white', squeeze=False)
    fig.suptitle(title_prefix, fontsize=14, fontweight='bold',
                 color='#1A1A2E', y=1.01)

    for idx, lbl in enumerate(labels):
        ax = axes[idx // n_cols][idx % n_cols]
        base = shapes_dict[lbl]
        parts = particles_dict[lbl].cpu().numpy()
        d_map = densities_dict[lbl] if densities_dict else None

        # particles_dict[lbl] is (N, 3) — generate_particle_trajectories
        # handles the batch expansion internally
        cond_t = particles_dict[lbl]  # (N, 3)
        # Ohne `start=` wuerde diese Visualisierung nie die FiLM-Konditionierung
        # oder das harte Setzen des ersten Kontrollpunkts durchlaufen und immer
        # so aussehen wie das unkonditionierte Basismodell — genau das Verhalten,
        # das dieser Lauf eigentlich zeigen soll.
        start_t = torch.tensor(base[0], dtype=torch.float32, device=device)

        gen, lam = generate_particle_trajectories(
            model, cond_t,
            num_samples=args.n_gen, nxi=args.nxi, nd=args.nd,
            steps=args.steps, device=str(device),
            cfg_weight=args.cfg_weight,
            start=start_t, eta=getattr(args, 'diff_eta', None),
        )
        gen = gen.cpu().numpy()
        _draw_traj(ax, base, gen, parts, d_map, f"'{lbl}'",
                   args.bspline_pts, args.bspline_deg)
        ax.scatter([start_t[0].item()], [start_t[1].item()], color='#1565C0',
                   marker='*', s=140, edgecolors='white', linewidths=0.6,
                   zorder=4, label='Start' if idx == 0 else '')

        if lam is not None:
            lam_str = ", ".join(f"{v:.2f}" for v in lam[0].cpu().numpy())
            ax.text(0.02, 0.02, f"lam=[{lam_str}]",
                    transform=ax.transAxes, fontsize=5, alpha=0.5,
                    verticalalignment='bottom')

        if idx == 0:
            ax.legend(frameon=True, fontsize=7, loc='upper right',
                      facecolor='white', edgecolor='#ddd', framealpha=0.9)

    for idx in range(n, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved -> {save_path}")


# ===========================================================================
# Main
# ===========================================================================

def run(args):
    # Always generate a fresh timestamp; run_str is always fully rebuilt
    if not hasattr(args, 'timestamp'):
        args.timestamp = datetime.now().strftime("date_%m_%d_%Hh%Mmin")
        # A resumed run keeps the timestamp of its checkpoint, so it stays the same run
        # for checkpoint_rotation (otherwise every requeue/resume leaves the previous
        # _ep####.pt behind).
        import re
        m = re.search(r'date_\d{2}_\d{2}_\d{2}h\d{2}min', os.path.basename(args.resume or ''))
        if m:
            args.timestamp = m.group(0)
    args.run_str = f"flow_matching_particle_ergodic_{args.timestamp}_nxi{args.nxi}_D{args.D}_N{args.n_particles}_C{args.copies_per_char}_flip{args.p_flip}_START"
    # Wie viele der flachen Formen (Sockel, weichgezeichnet, breite Moden,
    # Konturen) im Datensatz stecken. Sie fuehren die Trainingsverteilung an
    # Glaubensdichten heran; ohne sie bleibt der Name unveraendert, damit
    # aeltere Laeufe weiter zum bisherigen Schema passen.
    try:
        _c = sqlite3.connect(_DB_PATH)
        args.n_flat = _c.execute(
            "SELECT count(*) FROM ergodic_pairs "
            "WHERE split IN ('train','val') AND shape_name LIKE 'flat_%'"
        ).fetchone()[0]
        _c.close()
    except Exception:
        args.n_flat = 0
    if args.n_flat > 0:
        args.run_str += f"_FLAT{args.n_flat}"
    # Eigener Marker je Lauf. Ohne ihn greifen zwei gleichzeitig laufende Jobs
    # mit demselben Glob auf die Checkpoints des jeweils anderen zu — der lange
    # Lauf wuerde vom Stand des kurzen fortsetzen.
    # Both markers only appear with their opt-in flag, older names stay as they were.
    if args.target_cps:
        args.run_str += "_CPS"
    if args.start_inpaint:
        args.run_str += "_INPAINT"
    if args.backbone == 'dit':
        args.run_str += f"_DIT-d{args.dit_depth}-h{args.dit_heads}"
    if args.objective == 'diffusion':
        args.run_str += f"_DIFF-{args.diff_pred}"
    if getattr(args, 'tag', None):
        args.run_str += f"_{args.tag}"
    # Distinct marker for runs that use the ergodic coverage term in the loss, so
    # their checkpoints and figures never get mixed up with the pure-CFM runs.
    # Without the term the name is byte-identical to before.
    if getattr(args, 'lambda_erg', 0.0) > 0.0:
        if args.erg_metric == 'fourier':
            # Unchanged name, so older runs keep matching the old scheme.
            args.run_str += f"_ERGLOSS-w{args.lambda_erg:g}-K{args.erg_K}-tp{args.erg_t_power:g}"
        elif args.erg_metric == 'sinkhorn':
            args.run_str += (f"_ERGLOSS-SINKHORN-w{args.lambda_erg:g}"
                             f"-blur{args.sinkhorn_blur:g}-tp{args.erg_t_power:g}")
        else:
            args.run_str += (f"_ERGLOSS-BOTH-w{args.lambda_erg:g}-K{args.erg_K}"
                             f"-blur{args.sinkhorn_blur:g}-r{args.sinkhorn_ratio:g}"
                             f"-tp{args.erg_t_power:g}")
    # Opt-in solver-aware ErgLoss (2026-12-10): marker only when active.
    if getattr(args, 'erg_unroll_steps', 0) > 0 and getattr(args, 'erg_unroll_weight', 0.0) > 0.0:
        if getattr(args, 'lambda_erg', 0.0) <= 0.0:
            raise SystemExit('--erg_unroll_* needs the ErgLoss (--lambda_erg > 0)')
        args.run_str += f"_UNROLL-s{args.erg_unroll_steps}-w{args.erg_unroll_weight:g}"
        if args.erg_unroll_K != 10:
            args.run_str += f"-K{args.erg_unroll_K}"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    print(f"\n{'=' * 70}")
    print(f"  Particle Cross-Attention {'Diffusion (' + args.diff_pred + '-pred, cosine VP)' if args.objective == 'diffusion' else 'Flow Matching'}")
    print(f"  device={device}  nxi={args.nxi}  D={args.D}  n_particles={args.n_particles}")
    print(f"  epochs={args.epochs}  sample_mode={args.sample_mode}")
    print(f"  CFG: p_drop={args.p_drop}  cfg_weight={args.cfg_weight}")
    print(f"{'=' * 70}")

    train_shapes, holdout_shapes, train_densities, holdout_densities = _load_shapes(
        args.nxi, grid_res=128, target_cps=args.target_cps)
    print(f"  Loaded {len(train_shapes)} train shapes and {len(holdout_shapes)} val shapes from DB")

    x1, shape_indices, density_grids_stack, holdout_particles = _build_dataset(
        train_shapes, train_densities, holdout_shapes, holdout_densities,
        copies_per_char=args.copies_per_char, n_particles=args.n_particles,
        device=device, sample_mode=args.sample_mode,
        plain_oversample_factor=args.plain_oversample_factor,
    )

    print(f"  Training: {len(train_shapes)} shapes, {x1.shape[0]} samples")

    if args.backbone == 'dit':
        from flow_matching_cond_particles_dit import ParticleDiTFlowNetwork
        model = ParticleDiTFlowNetwork(
            nxi=args.nxi, nd=args.nd, D=args.D, depth=args.dit_depth,
            n_heads=args.dit_heads, mlp_ratio=args.dit_mlp_ratio,
            start_inpaint=args.start_inpaint,
        ).to(device)
    else:
        model = ParticleCrossAttnFlowNetwork(
            nxi=args.nxi, nd=args.nd, D=args.D, start_inpaint=args.start_inpaint,
            diffusion_pred=args.diff_pred if args.objective == 'diffusion' else None,
        ).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {params:,}\n")

    # Finetuning auf einer neuen Datenbasis: nur die Gewichte uebernehmen,
    # Optimierer/Scheduler/Epochenzaehler bleiben frisch und laufen ueber die
    # volle neue `--epochs`-Spanne. Bewusst getrennt von `--resume`: dessen
    # `optimizer_state_dict`/`scheduler_state_dict` existieren nur in den
    # `_ep####.pt`-Zwischenstaenden, nicht im `_final.pt` eines abgeschlossenen
    # Laufs (`nach_endstand` loescht genau diese) -- `--resume` auf einem
    # `_final.pt` wuerde mit KeyError('optimizer_state_dict') abbrechen.
    if args.finetune_from and os.path.isfile(args.finetune_from):
        ft_ckpt = torch.load(args.finetune_from, map_location=device, weights_only=True)
        model.load_state_dict(ft_ckpt['model_state_dict'])
        print(f"  Finetuning: Gewichte aus {args.finetune_from} geladen "
              f"(frischer Optimizer/Scheduler, {args.epochs} neue Epochen)")

    if args.load_model and os.path.isfile(args.load_model):
        ckpt = torch.load(args.load_model, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"  Loaded checkpoint from {args.load_model}")
    else:
        if args.use_wandb:
            if not _WANDB_OK:
                print("  Warning: wandb not installed. Skipping.")
            else:
                resume_id = None
                if args.resume and os.path.isfile(args.resume):
                    try:
                        ckpt_meta = torch.load(args.resume, map_location='cpu', weights_only=True)
                        resume_id = ckpt_meta.get('wandb_id', None)
                    except Exception:
                        pass

                wandb.init(
                    project=args.wandb_project,
                    name=args.run_name if args.run_name else args.run_str,
                    config=vars(args),
                    id=resume_id,
                    resume="allow" if resume_id else None
                )
        loss_fn = (compute_particle_diffusion_loss if args.objective == 'diffusion'
                   else compute_particle_cfm_loss)
        train(model, x1, shape_indices, density_grids_stack, loss_fn, args,
              holdout_shapes=holdout_shapes, holdout_particles=holdout_particles, holdout_densities=holdout_densities)
        print("  Training complete!")
        if args.use_wandb and _WANDB_OK:
            wandb.finish()

        save_path = args.save_model
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        stem = os.path.splitext(save_path)[0]
        final_save_path = f"{stem}_{args.run_str}_final.pt"
        
        _atomic_save({
            'model_state_dict': model.state_dict(),
            'nxi': args.nxi, 'nd': args.nd, 'D': args.D, 'n_particles': args.n_particles,
            'epochs': args.epochs, 'lr': args.lr, 'sample_mode': args.sample_mode,
            'epoch': args.epochs - 1,
            # Ohne dieses Flag laedt model_zoo.load_model (und jeder andere
            # Konsument von `ckpt.get('start_cond', False)`) die Basis-
            # Architektur ohne `start_emb` — das state_dict passt dann nicht
            # ("Unexpected key(s): start_emb.*") und der Checkpoint ist nach
            # `nach_endstand` (die alle `_ep####.pt` loescht) der einzige
            # verbleibende, also unbrauchbare Stand des Laufs.
            'start_cond': True,
            'p_drop': args.p_drop, 'cfg_weight': args.cfg_weight,
            'lambda_erg': getattr(args, 'lambda_erg', 0.0),
            'erg_K': getattr(args, 'erg_K', 0),
            'erg_pts': getattr(args, 'erg_pts', 0),
            'erg_t_power': getattr(args, 'erg_t_power', 0.0),
            'db': _DB_PATH,
            'n_flat': getattr(args, 'n_flat', 0),
            'target_cps': args.target_cps,
            'start_inpaint': args.start_inpaint,
            **({'erg_unroll_steps': args.erg_unroll_steps, 'erg_unroll_weight': args.erg_unroll_weight,
                'erg_unroll_K': args.erg_unroll_K} if getattr(args, 'erg_unroll_steps', 0) > 0 else {}),
            **_backbone_meta(args),
            **_objective_meta(args),
        }, final_save_path)
        print(f"  Checkpoint saved -> {final_save_path}")
        # Nach dem Endstand bleibt nur das `_final`: die Zwischenstaende
        # desselben Laufs werden entfernt. Bricht der Job vorher ab,
        # bleibt statt dessen der letzte Zwischenstand liegen.
        nach_endstand(stem, args.run_str, final_save_path)

    # Visualise Training sample
    viz_train_keys = random.sample(list(train_shapes.keys()), min(5, len(train_shapes)))
    viz_train = {k: train_shapes[k] for k in viz_train_keys}
    viz_train_particles = {}
    for lbl in viz_train_keys:
        d_map = train_densities[lbl]
        grid_t = torch.tensor(d_map, dtype=torch.float32).unsqueeze(0).to(device)
        idx_t = torch.tensor([0], dtype=torch.long).to(device)
        parts = sample_particles(grid_t, idx_t, args.n_particles, device=device, mode=args.sample_mode)
        viz_train_particles[lbl] = parts[0]  # (N, 3)
        
    out_dir = os.path.join(_here, 'Trajectory_data_generator')
    visualise_set(
        model, viz_train, viz_train_particles, train_densities,
        f'Training Shapes ({args.n_particles} Particles)',
        os.path.join(out_dir, f"{args.run_str}_train.png"),
        args, device,
    )

    visualise_set(
        model, holdout_shapes, holdout_particles, holdout_densities,
        f'HELD-OUT Shapes ({args.n_particles} Particles)',
        os.path.join(out_dir, f"{args.run_str}_holdout.png"),
        args, device,
    )


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--nxi', type=int, default=25)
    p.add_argument('--nd',  type=int, default=2)
    p.add_argument('--D',   type=int, default=256)
    p.add_argument('--n_particles', type=int, default=256)
    
    p.add_argument('--sample_mode', type=str, default='uniform', choices=['uniform', 'density'])
    
    p.add_argument('--epochs',          type=int,   default=500)
    p.add_argument('--lr',              type=float, default=1e-4)
    p.add_argument('--mini_batch',      type=int,   default=64)
    p.add_argument('--copies_per_char', type=int,   default=100)
    p.add_argument('--plain_oversample_factor', type=float, default=1.0,
                   help='Multiplies copies_per_char for shape rows WITHOUT '
                        '"#unk" in their name (plain shapes, see '
                        'generate_dataset_unknown.py). Default 1.0 keeps old '
                        'behaviour unchanged; e.g. 2.0 roughly rebalances a '
                        'DB with 2 unknown-region variants per plain shape '
                        'back to ~1:1 per-epoch gradient mass.')
    p.add_argument('--lr_warmup_epochs', type=int, default=0,
                   help='Linear LR warmup over this many epochs before the '
                        'usual cosine decay (0 = old behaviour, no warmup). '
                        'See train() for why this matters for finetuning.')
    p.add_argument('--noise_std',       type=float, default=0.015)
    
    p.add_argument('--p_flip',      type=float, default=0.0)
    p.add_argument('--rot_range',   type=float, default=20.0)
    p.add_argument('--scale_range', type=float, nargs=2, default=[0.75, 1.25])
    p.add_argument('--trans_range', type=float, default=0.08)
    
    p.add_argument('--p_drop',     type=float, default=0.1)
    p.add_argument('--cfg_weight', type=float, default=2.0)

    # Ergodic coverage term in the loss. Default 0.0 = off, i.e. exactly the
    # pure flow-matching behaviour of previous runs.
    p.add_argument('--lambda_erg',  type=float, default=0.0,
                   help='Weight of the ergodic coverage term. 0 disables it.')
    p.add_argument('--erg_K',       type=int,   default=8,
                   help='Frequency grid is erg_K x erg_K (K^2 modes).')
    p.add_argument('--erg_pts',     type=int,   default=128,
                   help='B-spline samples used for the trajectory time average.')
    p.add_argument('--erg_t_power', type=float, default=2.0,
                   help='Ramp exponent t^p; the endpoint estimate is poor at small t.')
    # Which discrepancy measure the ergodic term uses. 'fourier' is the previous
    # behaviour byte for byte; 'sinkhorn' drops the K x K basis truncation.
    p.add_argument('--erg_metric', type=str, default='fourier',
                   choices=['fourier', 'sinkhorn', 'both'],
                   help='Discrepancy measure for the coverage term.')
    p.add_argument('--sinkhorn_blur', type=float, default=0.05,
                   help='Entropic length scale in domain widths (sinkhorn only).')
    p.add_argument('--sinkhorn_scaling', type=float, default=0.5,
                   help='Epsilon-annealing density; 0.5 is 6x cheaper than '
                        'geomloss default 0.9 at the same gradient.')
    p.add_argument('--sinkhorn_ratio', type=float, default=1.0,
                   help="Factor on the Sinkhorn part when --erg_metric both.")
    # Opt-in solver-aware ErgLoss (2026-12-10, solver_unroll.py): the endpoint estimate is
    # taken this many damped Gauss-Newton steps of the TSVEC refiner further (differentiable,
    # no swarm coupling, start pinned) and the mean spectral error over those states is added
    # with its own weight and the t-ramp. Default 0 = off, the previous behaviour.
    p.add_argument('--erg_unroll_steps', type=int, default=0,
                   help='Refiner steps unrolled after x1_hat (0 = off). Needs --lambda_erg > 0.')
    p.add_argument('--erg_unroll_weight', type=float, default=0.0,
                   help='Weight of the unrolled spectral error (same role as --lambda_erg).')
    p.add_argument('--erg_unroll_K', type=int, default=10,
                   help='Fourier grid of the unrolled refiner (TSVEC uses 10).')
    
    p.add_argument('--n_gen',       type=int, default=5)
    p.add_argument('--steps',       type=int, default=100)
    p.add_argument('--bspline_pts', type=int, default=512)
    p.add_argument('--bspline_deg', type=int, default=5)
    
    p.add_argument('--save_model', type=str,
                   default=os.path.join(_here, 'checkpoints', 'cond_particles_crossattn.pt'))
    p.add_argument('--load_model', type=str, default=None)
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--finetune_from', type=str, default=None,
                   help='Checkpoint, dessen Gewichte als Startpunkt fuer ein '
                        'frisches Training (--epochs neue Epochen, neuer '
                        'Optimizer/Scheduler) uebernommen werden. Anders als '
                        '--resume: funktioniert auch mit einem `_final.pt`, '
                        'das kein Optimizer-/Scheduler-State mehr hat.')
    p.add_argument('--save_every', type=int, default=100)
    p.add_argument('--viz_every', type=int, default=250)
    
    p.add_argument('--use_wandb',      action='store_true', default=False)
    p.add_argument('--wandb_project',  type=str, default='flow-matching')
    p.add_argument('--run_name',       type=str, default=None)
    p.add_argument('--tag', type=str, default=None,
                   help='Kurzer Marker, der an den Laufnamen angehaengt wird, '
                        'damit sich parallele Laeufe nicht gegenseitig '
                        'fortsetzen (etwa K200 oder L500).')
    p.add_argument('--keep_checkpoints', type=int, default=1,
                   help='Wie viele Checkpoints eines Laufs behalten werden. '
                        'Vorgabe 1: beim Speichern eines neuen Standes werden '
                        'aeltere desselben Laufs entfernt.')
    p.add_argument('--target_cps', action='store_true', default=False,
                   help='Train on the exact B-spline control points of the DB '
                        '(control_points column, generate_dataset_adam_svgd.py) '
                        'instead of waypoints subsampled from the trajectory. '
                        'Run name gets _CPS.')
    p.add_argument('--start_inpaint', action='store_true', default=False,
                   help='Hold control point 0 at the start point along the whole '
                        'flow (training and sampling) instead of generating it. '
                        'Run name gets _INPAINT.')
    p.add_argument('--backbone', type=str, default='unet', choices=['unet', 'dit'],
                   help='unet (default, unchanged) or dit: Diffusion Transformer with '
                        'adaLN-Zero (flow_matching_cond_particles_dit.py), hidden size '
                        '--D. Run name gets _DIT-d<depth>-h<heads>.')
    p.add_argument('--dit_depth', type=int, default=12, help='DiT blocks (DiT-S: 12).')
    p.add_argument('--dit_heads', type=int, default=6, help='DiT attention heads (DiT-S: 6).')
    p.add_argument('--dit_mlp_ratio', type=float, default=4.0, help='DiT MLP width / hidden size.')
    p.add_argument('--objective', type=str, default='cfm', choices=['cfm', 'diffusion'],
                   help='cfm (default, unchanged) or diffusion: cosine-VP diffusion on the same '
                        'U-Net (diffusion_cond_particles_start.py). Run name gets _DIFF-<pred>.')
    p.add_argument('--diff_pred', type=str, default='v', choices=['v', 'eps', 'x0'],
                   help='Diffusion prediction target (v: Salimans & Ho 2022; eps: DDPM/MPD).')
    p.add_argument('--diff_eta', type=float, default=1.0,
                   help='Diffusion sampler: 1.0 DDPM ancestral, 0.0 deterministic DDIM '
                        '(sampling only, the training is the same).')
    p.add_argument('--db', type=str, default=None,
                   help='Pfad zur Datensatz-Datenbank. Vorgabe ist '
                        'ergodic_dataset_start.db im Generator-Verzeichnis.')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.objective == 'diffusion' and args.backbone != 'unet':
        raise SystemExit('--objective diffusion is only wired up for --backbone unet')
    if getattr(args, 'db', None):
        _DB_PATH = args.db if os.path.isabs(args.db) else os.path.join(
            _here, 'ergodic_dataset_generator', args.db)
    if not os.path.exists(_DB_PATH):
        raise SystemExit(f'Datenbank nicht gefunden: {_DB_PATH}')
    print(f'  Datensatz: {_DB_PATH}')
    run(args)
