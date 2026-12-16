#!/usr/bin/env python3
r"""
flow_matching_runner_particles_svgditers.py
===========================================
Self-supervised training of the single-pass generator for *solver speed*. The
network's swarm is handed to the TSVEC-SVGD of the active-sensing benchmarks,
which runs until the ergodic error has converged for the target. The number of
iterations this takes is the cost the network learns to minimise. The
mathematics (convergence level, soft/penalised hitting time, Gaussian policy,
RLOO score-function gradient) is in the docstring of `svgd_iters_reward.py`.

The principle is the same as in `flow_matching_runner_particles_selfsupervised.py`:
no solved trajectory is used, only target densities, and the solver is the only
teacher. What changes is the signal. That runner asks "how low is the solver's
energy at the network's output"; this one asks "how many iterations does the
solver still need from it".

Per training step: `--mini_batch` targets x `--n_swarms` (G) independent swarms
x `--swarm` (N, 8 = the benchmarks' n_init) candidates. Each swarm runs as one
joint SVGD for at most `--n_iters` (500, the benchmark budget) iterations and
stops early once every swarm has converged.

Starting point: the trained self-supervised U-Net (`--init_ckpt`, by default
the checkpoint the benchmarks use as `selfsup`). Its own iteration counts
define the per-target convergence levels, so training starts at the
round-convergence numbers of that model. There is no DiT variant of the
self-supervised generator (the DiT exists only as a CFM net,
`flow_matching_cond_particles_dit.py`).

Checkpoints keep the selfsup format (`selfsupervised: True`, nxi/nd/D/n_particles),
so `model_zoo`, `evaluation_full_matrix/selfsup_planner.py` and the
active-sensing runners load them unchanged (`--selfsup_ckpt <path>`). That
includes `replay_round_convergence.py`, which measures the effect in the
benchmark itself.

Nothing existing is modified. Every new behaviour lives in this runner and in
`svgd_iters_reward.py`.

Usage:
  # local smoke test (CPU, a few minutes): small random net, 3 shapes, short budget
  python flow_matching_runner_particles_svgditers.py --init_ckpt none --D 32 --n_particles 32 \
      --shapes A,B,C --grid_res 64 --n_iters 30 --swarm 4 --n_swarms 2 --mini_batch 3 \
      --epochs 2 --viz_every 0 --save_model /tmp/x/svgditers.pt

  # full run (cluster): fine-tune the trained selfsup U-Net on the 750-shape split
  python -u flow_matching_runner_particles_svgditers.py --epochs 40 --use_wandb
"""
import argparse
import csv
import glob
import hashlib
import math
import os
import signal
import sys
import time
from datetime import datetime

import numpy as np
import torch

try:
    import wandb
    _WANDB_OK = True
except ImportError:
    _WANDB_OK = False

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

# Target preparation, particle sampling, plotting: reused verbatim from the selfsup runner.
from flow_matching_runner_particles_selfsupervised import (  # noqa: E402
    SOLVER_T, _load_gt_for_reference, load_shape_defs_from_db, prepare_targets, visualise_set)
from flow_matching_runner_particles import sample_particles  # noqa: E402
from flow_matching_particles_selfsupervised import SelfSupervisedParticleGenerator  # noqa: E402
from shape_library import VALIDATION_SHAPES, train_shape_names  # noqa: E402
from ergodic_energy_torch import ErgodicEnergy, K_DEFAULT  # noqa: E402
from checkpoint_rotation import nach_endstand, nach_zwischenstand  # noqa: E402
import svgd_iters_reward as sir  # noqa: E402

_CACHE_DIR = os.path.join(_here, 'cache')
_RESULTS_DIR = os.path.join(_here, 'results', 'svgditers')
#: The trained self-supervised U-Net the benchmarks use as `selfsup` (evaluation_full_matrix/selfsup_planner.py).
DEFAULT_INIT = os.path.join(
    _here, 'checkpoints',
    'selfsup_selfsup_particles_date_08_12_10h13min_nxi25_D384_N256_K8_div10_final.pt')
#: Swarms per batched solver call when computing reference levels / evaluating.
EVAL_BATCH = 64
#: Optimiser defaults; a run that deviates carries the value in its name (`_lr..`, `_B..`).
DEFAULT_LR = 1e-5
DEFAULT_MINI_BATCH = 8


class TerminateInterrupt(Exception):
    pass


# ===========================================================================
# Deterministic deployment-mode runs (reference levels and evaluation)
# ===========================================================================

@torch.no_grad()
def run_deterministic(model, particles, phi, solver, args, levels=None, seed=0):
    """Mean outputs (sigma = 0), one swarm of `args.swarm` candidates per target, noise from a
    fixed seed: the way the benchmark plans. The same seed and batching reproduce the same swarms,
    so the reference run and the evaluation at step 0 coincide.

    particles: (S, Np, 3), phi: (S, M). `levels` None -> full budget, the plateau defines the level
    (reference mode); otherwise the given levels with early stopping.
    Returns dict of numpy arrays (S,): tau, tau_soft, cost, censored, e0, e_last, plateau, level."""
    was_training = model.training
    model.eval()
    dev = particles.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = {k: [] for k in ('tau', 'tau_soft', 'cost', 'censored', 'e0', 'e_last', 'plateau', 'level')}
    nxi, nd, N = model.nxi, model.nd, args.swarm
    for i in range(0, particles.shape[0], EVAL_BATCH):
        p = particles[i:i + EVAL_BATCH]
        n = p.shape[0]
        z = torch.randn(n * N, nxi, nd, device=dev, generator=gen)
        x0 = model(z, p.repeat_interleave(N, dim=0)).view(n, N, nxi, nd)
        ph = phi[i:i + n]
        if levels is None:
            res = solver.run(x0, ph, args.n_iters)
            plat = sir.plateau_level(res['trace'])
            lev = (1.0 + args.delta) * plat
        else:
            lev = levels[i:i + n]
            res = solver.run(x0, ph, args.n_iters,
                             stop_below=sir.stop_threshold(lev, args.kappa, args.band))
            plat = torch.full_like(lev, float('nan'))
        hc = sir.hitting_cost(res['trace'], lev, args.n_iters, args.kappa, args.band, args.censor_weight)
        for k in ('tau', 'tau_soft', 'cost', 'censored'):
            out[k].append(hc[k])
        out['e0'].append(res['trace'][:, 0])
        out['e_last'].append(torch.cummin(res['trace'], dim=1).values[:, -1])
        out['plateau'].append(plat)
        out['level'].append(lev)
    if was_training:
        model.train()
    return {k: torch.cat(v).detach().cpu().numpy() for k, v in out.items()}


def _levels_cache_path(args, names, tag):
    st = os.stat(args.init_ckpt) if os.path.isfile(args.init_ckpt) else None
    key = '|'.join([os.path.basename(args.init_ckpt), str(st.st_size if st else 0), *names,
                    str(args.n_iters), str(args.swarm), str(args.n_particles), args.sample_mode,
                    str(args.ref_seed), str(args.grid_res), str(args.solver_points),
                    f'seed{args.seed}' if args.init_ckpt.lower() == 'none' else ''])
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return os.path.join(_CACHE_DIR, f'svgditers_plateau_{tag}_{len(names)}t_{h}.npz')


def reference_plateaus(model, names, particles, phi, solver, args, tag):
    """Plateau e*_c of the initial generator on every target (cached). The level is (1+delta) e*_c."""
    path = _levels_cache_path(args, names, tag)
    if not args.no_cache and os.path.isfile(path):
        z = np.load(path)
        print(f"  Reference plateaus ({tag}) from cache: {os.path.basename(path)}")
        return z['plateau'], z['tau_ref']
    print(f"  Reference runs ({tag}): {len(names)} targets x {args.n_iters} iterations ...")
    t0 = time.perf_counter()
    r = run_deterministic(model, particles, phi, solver, args, levels=None, seed=args.ref_seed)
    print(f"    done in {time.perf_counter() - t0:.0f}s: median plateau {np.median(r['plateau']):.3f}, "
          f"iterations to converge mean {r['tau'].mean():.1f} / median {np.median(r['tau']):.0f}")
    if not args.no_cache:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        np.savez_compressed(path, plateau=r['plateau'], tau_ref=r['tau'], names=np.array(names, dtype='U64'))
    return r['plateau'], r['tau']


# ===========================================================================
# Checkpointing
# ===========================================================================

def _ckpt_dict(model, args, epoch, extra=None):
    d = {
        'model_state_dict': model.state_dict(),
        'epoch': epoch,
        'nxi': model.nxi, 'nd': model.nd, 'D': model.D,
        'n_particles': args.n_particles, 'sample_mode': args.sample_mode,
        # selfsup format, so model_zoo / selfsup_planner build the right class
        'selfsupervised': True,
        'n_candidates': args.swarm, 'diversity_weight': 0.0, 'use_obstacle': False,
        'erg_K': K_DEFAULT, 'solver_T': args.solver_points,
        # this objective
        'objective': 'svgd_iters',
        'init_ckpt': os.path.basename(args.init_ckpt),
        'n_iters': args.n_iters, 'swarm': args.swarm, 'n_swarms': args.n_swarms,
        'level_mode': args.level_mode, 'delta': args.delta, 'kappa': args.kappa, 'band': args.band,
        'censor_weight': args.censor_weight, 'sigma': args.sigma,
        'kl_weight': args.kl_weight, 'energy_weight': args.energy_weight,
    }
    if extra:
        d.update(extra)
    if getattr(args, 'use_wandb', False) and _WANDB_OK and wandb.run is not None:
        d['wandb_id'] = wandb.run.id
    return d


def save_checkpoint(model, opt, scheduler, epoch, args, levels):
    os.makedirs(os.path.dirname(args.save_model) or '.', exist_ok=True)
    stem = os.path.splitext(args.save_model)[0]
    path = f"{stem}_{args.run_str}_ep{epoch + 1:04d}.pt"
    d = _ckpt_dict(model, args, epoch, extra={
        'optimizer_state_dict': opt.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        # the levels belong to the *initial* model: a resume must not recompute them
        'ref_plateau_train': torch.as_tensor(levels['train']),
        'ref_plateau_val': torch.as_tensor(levels['val']) if levels.get('val') is not None else None,
    })
    torch.save(d, path)
    nach_zwischenstand(stem, args.run_str, path, behalten=args.keep_checkpoints)
    return path


def latest_checkpoint(args):
    stem = os.path.splitext(args.save_model)[0]
    found = sorted(glob.glob(f"{stem}_{args.run_str}_ep*.pt"))
    return found[-1] if found else None


# ===========================================================================
# Training
# ===========================================================================

def build_model(args, device):
    if args.init_ckpt.lower() == 'none':
        print(f"  Model: random init (D={args.D}, nxi={args.nxi})")
        return SelfSupervisedParticleGenerator(nxi=args.nxi, nd=2, D=args.D).to(device)
    if not os.path.isfile(args.init_ckpt):
        raise SystemExit(f"init checkpoint not found: {args.init_ckpt}\n"
                         "(pull it from the cluster, pass --init_ckpt <path>, or --init_ckpt none)")
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=True)
    if not ck.get('selfsupervised', False):
        raise SystemExit(f"{args.init_ckpt} is not a self-supervised generator checkpoint")
    args.nxi, args.D = ck.get('nxi', 25), ck.get('D', 384)
    args.n_particles = ck.get('n_particles', args.n_particles)
    if ck.get('nd', 2) != 2:
        raise SystemExit("only the 2D generator is supported (TSVEC-SVGD here is the flat 2D solver)")
    model = SelfSupervisedParticleGenerator(nxi=args.nxi, nd=2, D=args.D).to(device)
    model.load_state_dict(ck['model_state_dict'])
    print(f"  Model: {os.path.basename(args.init_ckpt)} (D={args.D}, nxi={args.nxi}, "
          f"n_particles={args.n_particles})")
    return model


def train_step(model, ref_model, energy, solver, densities_t, phi_t, levels_t, idx, args, device):
    """One policy-gradient step on `idx` targets. Returns (loss, dict of floats for logging)."""
    Bt, G, N = idx.shape[0], args.n_swarms, args.swarm
    nxi, nd = model.nxi, model.nd
    parts = sample_particles(densities_t, idx, args.n_particles, device, mode=args.sample_mode)
    cond = parts.repeat_interleave(G * N, dim=0)                          # (Bt*G*N, Np, 3)
    z = torch.randn(Bt * G * N, nxi, nd, device=device)
    mu = model(z, cond)                                                   # policy mean
    eps = torch.randn_like(mu)
    x0 = (mu.detach() + args.sigma * eps).view(Bt * G, N, nxi, nd)       # sampled swarms
    phi_s = phi_t[idx].repeat_interleave(G, dim=0)                        # (Bt*G, M)

    t0 = time.perf_counter()
    if args.level_mode == 'reference':
        level = levels_t[idx].repeat_interleave(G)
        res = solver.run(x0, phi_s, args.n_iters,
                         stop_below=sir.stop_threshold(level, args.kappa, args.band))
    else:                                       # each run's own plateau (no early stop possible)
        res = solver.run(x0, phi_s, args.n_iters)
        level = (1.0 + args.delta) * sir.plateau_level(res['trace'])
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_solver = time.perf_counter() - t0

    hc = sir.hitting_cost(res['trace'], level, args.n_iters, args.kappa, args.band, args.censor_weight)
    adv = sir.rloo_advantage(hc['cost'].view(Bt, G)).view(-1)            # (Bt*G,)
    # surrogate: its gradient is sigma^2 * the likelihood-ratio estimator (svgd_iters_reward docstring)
    score = (args.sigma * eps * mu).sum(dim=(1, 2)).view(Bt * G, N).sum(dim=1)
    loss_pg = (adv.detach() * score).mean()
    loss = loss_pg
    log = {}
    if ref_model is not None:
        with torch.no_grad():
            mu_ref = ref_model(z, cond)
        loss_kl = 0.5 * (mu - mu_ref).pow(2).sum(dim=(1, 2)).mean()
        loss = loss + args.kl_weight * loss_kl
        log['loss/kl'] = loss_kl.item()
    if energy is not None:
        E = energy(mu.float(), phi_t[idx].repeat_interleave(G * N, dim=0).float())
        loss = loss + args.energy_weight * E.mean()
        log['loss/energy'] = E.mean().item()

    tr0 = res['trace'][:, 0]
    log.update({
        'loss/pg': loss_pg.item(),
        'train/cost': hc['cost'].mean().item(),
        'train/tau': hc['tau'].mean().item(),
        'train/tau_soft': hc['tau_soft'].mean().item(),
        'train/censored': hc['censored'].mean().item(),
        'train/gap': hc['gap'].mean().item(),
        'train/e0_over_level': (tr0 / level).mean().item(),
        'train/adv_abs': adv.abs().mean().item(),
        'train/solver_iters': float(res['n_done']),
        'time/solver_s': t_solver,
    })
    return loss, log


def train(model, ref_model, energy, solver, data, args, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    start_epoch = 0
    if data.get('resume_ckpt') is not None:
        ck = data['resume_ckpt']
        opt.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        start_epoch = ck['epoch'] + 1
        print(f"  Resumed after epoch {start_epoch}")

    def _on_signal(signum, frame):
        raise TerminateInterrupt()
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)

    S = data['densities'].shape[0]
    levels_t = data['levels_train']
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(_RESULTS_DIR, f"{args.run_str}_log.csv")
    history = []
    ep = start_epoch
    try:
        if start_epoch == 0 and data.get('val') is not None:
            history.append(evaluate(model, solver, data, args, epoch=0))
            _write_csv(csv_path, history)
        for ep in range(start_epoch, args.epochs):
            model.train()
            t_ep = time.perf_counter()
            perm = torch.randperm(S, device=device)
            acc, nb = {}, 0
            for i in range(0, S, args.mini_batch):
                idx = perm[i:i + args.mini_batch]
                loss, log = train_step(model, ref_model, energy, solver, data['densities'],
                                       data['phi'], levels_t, idx, args, device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                log['train/grad_norm'] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad))
                opt.step()
                for k, v in log.items():
                    acc[k] = acc.get(k, 0.0) + v
                nb += 1
                if ep == start_epoch and nb == 1:
                    print(f"    first step: solver {log['time/solver_s']:.1f}s for {int(log['train/solver_iters'])} "
                          f"iterations; ~{log['time/solver_s'] * math.ceil(S / args.mini_batch) / 60:.1f} min/epoch "
                          f"in the solver")
            scheduler.step()
            avg = {k: v / max(nb, 1) for k, v in acc.items()}
            avg['time/epoch_s'] = time.perf_counter() - t_ep
            avg['train/lr'] = scheduler.get_last_lr()[0]
            print(f"  ep {ep + 1:3d}/{args.epochs}  cost {avg['train/cost']:.3f}  tau {avg['train/tau']:.1f}  "
                  f"censored {avg['train/censored']:.2f}  e0/level {avg['train/e0_over_level']:.2f}  "
                  f"({avg['time/epoch_s'] / 60:.1f} min)")

            row = None
            if data.get('val') is not None and args.eval_every > 0 and (ep + 1) % args.eval_every == 0:
                row = evaluate(model, solver, data, args, epoch=ep + 1)
                history.append(row)
                _write_csv(csv_path, history)
            if args.use_wandb and _WANDB_OK:
                wandb.log({**avg, **({f'val/{k}': v for k, v in row.items() if k != 'epoch'} if row else {}),
                           'epoch': ep + 1})
            if args.save_every > 0 and (ep + 1) % args.save_every == 0:
                save_checkpoint(model, opt, scheduler, ep, args, data['levels_np'])
            if args.viz_every > 0 and (ep + 1) % args.viz_every == 0 and data.get('val') is not None:
                _visualise(model, data, args, device, f"Solver-iteration objective - epoch {ep + 1}",
                           f"{args.run_str}_ep{ep + 1:04d}.png")
    except (KeyboardInterrupt, TerminateInterrupt):
        print(f"\n  [!] Interrupted in epoch {ep + 1}; saving the last completed epoch's state "
              f"(this epoch is redone on resume)")
        save_checkpoint(model, opt, scheduler, ep - 1, args, data['levels_np'])
        raise
    return history


@torch.no_grad()
def evaluate(model, solver, data, args, epoch):
    """Deployment-mode iterations to convergence on the held-out targets."""
    v = data['val']
    # same seed as the reference run: paired comparison on identical swarms; at epoch 0 this
    # reproduces the reference run's own iteration counts
    r = run_deterministic(model, v['particles'], v['phi'], solver, args,
                          levels=v['levels'], seed=args.ref_seed)
    row = dict(epoch=epoch, tau_mean=float(r['tau'].mean()), tau_median=float(np.median(r['tau'])),
               tau_soft=float(r['tau_soft'].mean()), censored=float(r['censored'].mean()),
               cost=float(r['cost'].mean()), e0_over_level=float((r['e0'] / r['level']).mean()),
               e_last_over_level=float((r['e_last'] / r['level']).mean()))
    print(f"    val  tau mean {row['tau_mean']:.1f} / median {row['tau_median']:.0f}  "
          f"censored {row['censored']:.2f}  e0/level {row['e0_over_level']:.2f}")
    return row


def _write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _visualise(model, data, args, device, title, fname):
    v = data['val']
    out_dir = os.path.join(_here, 'Trajectory_data_generator')
    os.makedirs(out_dir, exist_ok=True)
    pmap = {n: v['particles'][i] for i, n in enumerate(v['names'])}
    visualise_set(model, v['names'], v['densities'], pmap, title, os.path.join(out_dir, fname),
                  args, device, gt_map=v.get('gt'))


# ===========================================================================
# Main
# ===========================================================================

def run(args):
    if args.kappa < 0 or args.band <= 0 or args.n_swarms < 2 or args.sigma <= 0:
        raise SystemExit('need kappa >= 0, band > 0, n_swarms >= 2, sigma > 0')
    if args.init_ckpt.lower() == 'none' and args.energy_weight == 0.0:
        print("  [!] Random init without --energy_weight: the score-function signal alone starts from "
              "trajectories the solver never converges from (all runs censored). Expect slow progress.")
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(args.seed)

    model = build_model(args, device)
    args.timestamp = args.timestamp or datetime.now().strftime("date_%m_%d_%Hh%Mmin")
    args.run_str = (f"svgditers_{args.timestamp}_D{args.D}_N{args.swarm}x{args.n_swarms}_T{args.n_iters}"
                    f"_sig{args.sigma:g}_d{args.delta:g}_k{args.kappa:g}")
    if args.level_mode != 'reference':
        args.run_str += f"_{args.level_mode}"
    if args.kl_weight > 0:
        args.run_str += f"_kl{args.kl_weight:g}"
    if args.energy_weight > 0:
        args.run_str += f"_E{args.energy_weight:g}"
    if args.lr != DEFAULT_LR:
        args.run_str += f"_lr{args.lr:g}"
    if args.mini_batch != DEFAULT_MINI_BATCH:
        args.run_str += f"_B{args.mini_batch}"
    if args.init_ckpt.lower() == 'none':
        args.run_str += "_scratch"

    if not args.resume:
        args.resume = latest_checkpoint(args)
    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(resume_ckpt['model_state_dict'])
        print(f"  Resuming from {os.path.basename(args.resume)}")

    # -- targets (same pipeline and split as the selfsup runner) ---------------------------
    shape_defs, splits = load_shape_defs_from_db()
    if args.shapes:
        train_names = [s.strip() for s in args.shapes.split(',') if s.strip()]
        val_names = list(train_names)
    elif splits.get('train'):
        train_names = splits['train'][:args.n_train_shapes]
        val_names = list(splits.get('val', VALIDATION_SHAPES))
    else:
        train_names = train_shape_names(args.n_train_shapes)
        val_names = list(VALIDATION_SHAPES)
    train_names, dens_np, phi_np = prepare_targets(train_names, args.grid_res, K_DEFAULT,
                                                   use_cache=not args.no_cache, shape_defs=shape_defs)
    densities_t = torch.tensor(dens_np, dtype=torch.float32, device=device)
    phi_t = torch.tensor(phi_np, dtype=torch.float32, device=device)
    val_names, vdens_np, vphi_np = prepare_targets(val_names, args.grid_res, K_DEFAULT,
                                                   use_cache=not args.no_cache, shape_defs=shape_defs)
    vdens_t = torch.tensor(vdens_np, dtype=torch.float32, device=device)

    solver = sir.SwarmTsvec(sir.benchmark_basis(args.nxi, args.solver_points, args.bspline_deg),
                            device=device)

    # fixed conditioning clouds for the deterministic runs
    torch.manual_seed(args.ref_seed)
    ref_particles = sample_particles(densities_t, torch.arange(len(train_names), device=device),
                                     args.n_particles, device, mode=args.sample_mode)
    val_particles = sample_particles(vdens_t, torch.arange(len(val_names), device=device),
                                     args.n_particles, device, mode=args.sample_mode)
    torch.manual_seed(args.seed)

    print(f"\n{'=' * 78}\n  Self-supervised generator, objective: SVGD iterations to convergence\n"
          f"  device={device}  targets={len(train_names)} train / {len(val_names)} val  "
          f"swarm={args.swarm}  swarms/target={args.n_swarms}  budget={args.n_iters}\n"
          f"  level={args.level_mode} (delta={args.delta:g})  kappa={args.kappa:g} band={args.band:g}  "
          f"censor_weight={args.censor_weight:g}  sigma={args.sigma:g}  kl={args.kl_weight:g}  "
          f"energy={args.energy_weight:g}\n  run: {args.run_str}\n{'=' * 78}")

    # -- reference plateaus of the INITIAL model (stored in every checkpoint) -----------------
    if resume_ckpt is not None and resume_ckpt.get('ref_plateau_train') is not None:
        plat_train = resume_ckpt['ref_plateau_train'].cpu().numpy()
        plat_val = resume_ckpt['ref_plateau_val'].cpu().numpy() \
            if resume_ckpt.get('ref_plateau_val') is not None else None
        print("  Reference plateaus taken from the resumed checkpoint")
    elif args.level_mode == 'reference':
        plat_train, _ = reference_plateaus(model, train_names, ref_particles, phi_t, solver, args, 'train')
        plat_val, _ = reference_plateaus(model, val_names, val_particles,
                                         torch.tensor(vphi_np, device=device), solver, args, 'val')
    else:
        plat_train = np.full(len(train_names), np.nan, dtype=np.float32)
        plat_val, _ = reference_plateaus(model, val_names, val_particles,
                                         torch.tensor(vphi_np, device=device), solver, args, 'val')
    levels_train = torch.as_tensor((1.0 + args.delta) * plat_train, dtype=torch.float32, device=device)
    val = dict(names=val_names, densities=vdens_np, particles=val_particles,
               phi=torch.tensor(vphi_np, dtype=torch.float32, device=device),
               levels=torch.as_tensor((1.0 + args.delta) * plat_val, dtype=torch.float32, device=device),
               gt=_load_gt_for_reference(val_names, args.nxi))
    data = dict(densities=densities_t, phi=phi_t, levels_train=levels_train, val=val,
                levels_np=dict(train=np.asarray(plat_train, dtype=np.float32),
                               val=np.asarray(plat_val, dtype=np.float32)),
                resume_ckpt=resume_ckpt)

    # -- optional regularisers -------------------------------------------------------------
    ref_model = None
    if args.kl_weight > 0:
        ref_model = build_model(args, device) if args.init_ckpt.lower() != 'none' else None
        if ref_model is None:
            raise SystemExit('--kl_weight needs a pretrained --init_ckpt as the reference policy')
        ref_model.eval().requires_grad_(False)
    energy = None
    if args.energy_weight > 0:
        from bsplinax.bspline import BsplineBasisClamped
        basis = np.array(BsplineBasisClamped(degree=args.bspline_deg, num_control_points=args.nxi,
                                             num_phase_points=SOLVER_T, compute_derivatives=False).B)
        energy = ErgodicEnergy(K=K_DEFAULT, basis=torch.from_numpy(basis).float()).to(device)

    if args.use_wandb and _WANDB_OK:
        rid = resume_ckpt.get('wandb_id') if resume_ckpt is not None else None
        wandb.init(project=args.wandb_project, name=args.run_name or args.run_str, config=vars(args),
                   id=rid, resume='allow' if rid else None)
    elif args.use_wandb:
        print("  Warning: wandb not installed. Skipping.")

    history = train(model, ref_model, energy, solver, data, args, device)

    if args.use_wandb and _WANDB_OK:
        wandb.finish()
    stem = os.path.splitext(args.save_model)[0]
    final = f"{stem}_{args.run_str}_final.pt"
    os.makedirs(os.path.dirname(final) or '.', exist_ok=True)
    torch.save(_ckpt_dict(model, args, args.epochs - 1, extra={
        'ref_plateau_train': torch.as_tensor(data['levels_np']['train']),
        'ref_plateau_val': torch.as_tensor(data['levels_np']['val'])}), final)
    nach_endstand(stem, args.run_str, final)
    print(f"\n  Training complete. Checkpoint -> {final}")
    if args.viz_every > 0:
        _visualise(model, data, args, device, 'HELD-OUT shapes (solver-iteration objective)',
                   f"{args.run_str}_holdout.png")
    if len(history) >= 2:
        a, b = history[0], history[-1]
        print(f"  val iterations to converge: {a['tau_mean']:.1f} (epoch {a['epoch']}) -> "
              f"{b['tau_mean']:.1f} (epoch {b['epoch']}); censored {a['censored']:.2f} -> {b['censored']:.2f}")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                description=__doc__.split('\n\n')[0])
    g = p.add_argument_group('model')
    g.add_argument('--init_ckpt', type=str, default=DEFAULT_INIT,
                   help="Trained self-supervised generator to start from; 'none' = random init (--D, --nxi).")
    g.add_argument('--D', type=int, default=384, help='Width, only with --init_ckpt none.')
    g.add_argument('--nxi', type=int, default=25, help='Control points, only with --init_ckpt none.')
    g.add_argument('--n_particles', type=int, default=256,
                   help='Conditioning cloud size (taken from the checkpoint when there is one).')
    g = p.add_argument_group('targets')
    g.add_argument('--shapes', type=str, default=None,
                   help='Comma-separated shape names (also used as the held-out set). Default: 750-shape split.')
    g.add_argument('--n_train_shapes', type=int, default=750)
    g.add_argument('--grid_res', type=int, default=128)
    g.add_argument('--sample_mode', type=str, default='uniform', choices=['uniform', 'density'])
    g.add_argument('--no_cache', action='store_true', help='Recompute targets and reference plateaus.')
    g = p.add_argument_group('solver (defaults = the active-sensing benchmarks)')
    g.add_argument('--n_iters', type=int, default=500, help='SVGD iteration budget T.')
    g.add_argument('--swarm', type=int, default=8, help='Candidates per joint SVGD swarm (benchmark n_init).')
    g.add_argument('--solver_points', type=int, default=sir.N_POINTS, help='Dense render points of the solver.')
    g.add_argument('--bspline_deg', type=int, default=sir.DEGREE)
    g = p.add_argument_group('convergence criterion (see svgd_iters_reward.py)')
    g.add_argument('--level_mode', type=str, default='reference', choices=['reference', 'plateau'],
                   help="'reference': fixed per-target level (1+delta) x plateau of the initial model "
                        "(recommended). 'plateau': each run's own plateau (literal, but rewards settling "
                        "fast in worse basins; no early stopping).")
    g.add_argument('--delta', type=float, default=0.1, help='Level = (1 + delta) x plateau (0.1 = it_rel10).')
    g.add_argument('--kappa', type=float, default=0.05,
                   help='Log-level smoothing of the hitting time; 0 = hard iteration count.')
    g.add_argument('--band', type=float, default=3.0,
                   help='Truncation m of the random level, in units of kappa (early stop at level x exp(-m kappa)).')
    g.add_argument('--censor_weight', type=float, default=1.0,
                   help='lambda_c: penalty per unit log gap for runs that end above the level.')
    g = p.add_argument_group('policy gradient')
    g.add_argument('--sigma', type=float, default=0.02, help='Exploration noise on the control points.')
    g.add_argument('--n_swarms', type=int, default=4, help='G independent swarms per target (RLOO baseline).')
    g.add_argument('--kl_weight', type=float, default=0.0,
                   help='Trust region 1/2||G - G_ref||^2 to the initial model (sigma^2 KL). 0 = off.')
    g.add_argument('--energy_weight', type=float, default=0.0,
                   help='Add the original selfsup solver energy (pathwise). 0 = off.')
    g = p.add_argument_group('optimisation')
    g.add_argument('--epochs', type=int, default=40)
    g.add_argument('--lr', type=float, default=DEFAULT_LR)
    g.add_argument('--mini_batch', type=int, default=DEFAULT_MINI_BATCH,
                   help='Targets per step (x n_swarms x swarm generator samples).')
    g.add_argument('--clip_grad', type=float, default=1.0)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--ref_seed', type=int, default=1234, help='Seed of the deterministic reference/eval runs.')
    g = p.add_argument_group('bookkeeping')
    g.add_argument('--save_model', type=str, default='checkpoints/selfsup.pt',
                   help='Checkpoint stem; files are <stem>_<run_str>_ep*.pt, e.g. selfsup_svgditers_...')
    g.add_argument('--resume', type=str, default=None,
                   help='Checkpoint to resume; default: latest of this run_str (needs a fixed --timestamp).')
    g.add_argument('--timestamp', type=str, default=None,
                   help='Fixed run tag (e.g. the SLURM job id) so a requeued job resumes its own run.')
    g.add_argument('--keep_checkpoints', type=int, default=1)
    g.add_argument('--save_every', type=int, default=1)
    g.add_argument('--eval_every', type=int, default=1)
    g.add_argument('--viz_every', type=int, default=5)
    g.add_argument('--n_gen', type=int, default=5)
    g.add_argument('--device', type=str, default=None)
    g.add_argument('--use_wandb', action='store_true')
    g.add_argument('--wandb_project', type=str, default='flow-matching')
    g.add_argument('--run_name', type=str, default=None)
    return p.parse_args(argv)


if __name__ == '__main__':
    sys.exit(run(parse_args()))
