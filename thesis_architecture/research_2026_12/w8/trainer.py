"""One training code path for every W8 candidate.

Port of the core of ``MatchedTrainer`` from the unet2 worktree
(``thesis_architecture/flow_matching_runner_start.py``, diff on top of 38fa187a): one logical
update = gradient accumulation over micro-batches weighted by their size, global-norm clipping
at 1.0, AdamW (weight decay 1e-4), cosine schedule stepped once per epoch, EMA after each
committed update. Differences (on purpose, logged in decisions.md):

- FP32 only (the W8 recipe is FP32), so the FP16 GradScaler replay is dropped.
- Two EMAs (0.999 and 0.9999) instead of one, both stored (plan 06_w8_plan.md section 2).
- The loss comes from ``formulations.loss(name, ...)``, not from a hard-coded CFM loss.
- Checkpoints/snapshots are plain atomic files in a fingerprinted run directory
  (``research_2026_12/fingerprint.py``); published snapshots are never overwritten.
- Signals: SIGTERM/SIGINT only set a flag; the loop stops after the current committed update,
  writes a resumable checkpoint and exits with code 130.
"""
from __future__ import annotations

import copy
import json
import math
import os
import pathlib
import signal
import tempfile
import time
from dataclasses import asdict, dataclass, field

import torch

from . import data as w8data
from . import formulations

__all__ = ['Recipe', 'W8Trainer', 'train_loop', 'EMA_DECAYS']

EMA_DECAYS = (0.999, 0.9999)


@dataclass
class Recipe:
    """Training recipe shared by all candidates (LM630, plan section 2)."""
    formulation: str = 'cfm'
    lr: float = 1e-4
    weight_decay: float = 1e-4
    eta_min: float = 1e-5
    epochs: int = 180                 # cosine horizon: 180 x 666 = 119 880 updates
    mini_batch: int = 256
    micro_batch: int = 64
    clip: float = 1.0
    copies: int = 25
    n_particles: int = 256
    sample_mode: str = 'uniform'
    p_drop: float = 0.1
    augment: bool = True
    p_flip: float = 0.0
    rot_range: float = 20.0
    scale_range: tuple = (0.75, 1.25)
    trans_range: float = 0.08
    noise_std: float = 0.015
    lambda_erg: float = 630.0
    erg_metric: str = 'sinkhorn'
    erg_K: int = 8
    erg_pts: int = 128
    erg_t_power: float = 2.0
    sinkhorn_blur: float = 0.05
    sinkhorn_scaling: float = 0.5
    sinkhorn_diameter: float = 2.0
    sinkhorn_ratio: float = 1.0
    nxi: int = 25
    bspline_deg: int = 5
    seed: int = 42
    max_updates: int = 0              # 0 = full horizon
    # Screening snapshots, then every 13 320 updates up to the full horizon (plan section 2).
    milestones: tuple = (1998, 3996, 6660, 9990, 11655) + tuple(range(13320, 119881, 13320))
    # Snapshots store both EMAs only at these steps (raw weights at every milestone); the
    # screening evaluates raw weights, EMAs matter for the full runs. Disk budget, decisions.md.
    ema_snapshot_steps: tuple = (13320, 119880)
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        d['scale_range'] = list(self.scale_range)
        d['milestones'] = list(self.milestones)
        d['ema_snapshot_steps'] = list(self.ema_snapshot_steps)
        return d


def build_ergodic(recipe: Recipe, device):
    arc = recipe.extra.get('training') == 'arclength'
    if arc and recipe.sample_mode != 'uniform':
        # ArcLoss already weights targets by density. Importance sampling would weight them twice.
        raise ValueError("TR3b requires sample_mode == 'uniform'")
    if recipe.lambda_erg <= 0:
        return None
    from ergodic_metric import ErgodicLoss
    metric = ErgodicLoss(nxi=recipe.nxi, K=recipe.erg_K, pts=recipe.erg_pts, deg=recipe.bspline_deg,
                       weight=recipe.lambda_erg, t_power=recipe.erg_t_power,
                       weighted_target=(recipe.sample_mode == 'uniform'), metric=recipe.erg_metric,
                       sinkhorn_blur=recipe.sinkhorn_blur, sinkhorn_scaling=recipe.sinkhorn_scaling,
                       sinkhorn_ratio=recipe.sinkhorn_ratio).to(device)
    # GeomLoss otherwise sets the annealing schedule from each micro-batch's bounds.
    if metric._sinkhorn is not None:
        metric._sinkhorn.diameter = recipe.sinkhorn_diameter
    if arc:
        if recipe.erg_metric != 'sinkhorn':
            raise ValueError('TR3b requires Sinkhorn')
        return ArcLoss(metric)
    return metric


class ArcLoss:
    def __init__(self, metric):
        self.metric = metric
        self.weight = metric.weight

    def __call__(self, cp, particles, t):
        curve = self.metric.render(cp).contiguous()
        ds = curve.diff(dim=1).norm(dim=-1)
        mass = torch.nn.functional.pad(ds, (1, 0)) + torch.nn.functional.pad(ds, (0, 1))
        mass = mass + 1e-10
        a = mass / mass.sum(-1, keepdim=True)
        w = particles[..., 2].clamp_min(0)
        b = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
        error = self.metric._sinkhorn(a, curve, b, particles[..., :2].contiguous())
        return (error * t.pow(self.metric.t_power)).mean()


class W8Trainer:
    """One logical update; shared by the runner and the tests."""

    def __init__(self, model, recipe: Recipe, streams: dict, ergodic=None):
        if recipe.mini_batch % recipe.micro_batch:
            raise ValueError('mini_batch must be a multiple of micro_batch')
        self.model, self.recipe, self.streams, self.ergodic = model, recipe, streams, ergodic
        self.device = next(model.parameters()).device
        self.opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr,
                                     weight_decay=recipe.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=recipe.epochs, eta_min=recipe.eta_min)
        state = model.state_dict()
        self.emas = {d: {k: v.detach().float().clone() if v.is_floating_point() else v.clone()
                         for k, v in state.items()} for d in EMA_DECAYS}
        self.cursor = dict(step=0, epoch=0, batch=0, examples=0, loss=0.0)
        model.train()

    # -- one logical update -------------------------------------------------------------
    def backward(self, x, particles) -> dict:
        r = self.recipe
        self.opt.zero_grad(set_to_none=True)
        totals = {}
        draws = formulations.draws(r.formulation, x, self.streams, r.p_drop)
        training = r.extra.get('training')
        if training == 'conditional':
            if r.erg_t_power != 2:
                raise ValueError('TR2 normalization assumes the registered quadratic time ramp')
            keep = (~draws['drop']).float()
            draws['keep_weight'] = keep * len(x) / keep.sum().clamp_min(1)
        for i in range(0, len(x), r.micro_batch):
            sl = slice(i, i + r.micro_batch)
            weight = len(x[sl]) / len(x)
            loss, parts = formulations.loss(r.formulation, self.model, x[sl], particles[sl],
                                            p_drop=r.p_drop, ergodic=self.ergodic,
                                            streams=self.streams,
                                            fp32_aux=training in ('fp32', 'arclength'),
                                            draws={k: v[sl] for k, v in draws.items()})
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError(f'nonfinite loss at update {self.cursor["step"] + 1}: {parts}')
            for k, v in dict(parts, loss=loss.detach()).items():
                totals[k] = totals.get(k, 0.0) + weight * v
            (loss * weight).backward()
        return {k: float(v) for k, v in totals.items()}

    @torch.no_grad()
    def _update_emas(self):
        trainable = {n for n, p in self.model.named_parameters() if p.requires_grad}
        for name, value in self.model.state_dict().items():
            for decay, ema in self.emas.items():
                if name in trainable:
                    ema[name].lerp_(value.float(), 1.0 - decay)
                else:
                    ema[name].copy_(value)

    def update(self, x, particles, epoch_end: bool) -> dict:
        parts = self.backward(x, particles)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.recipe.clip)
        if not torch.isfinite(norm):
            raise FloatingPointError(f'nonfinite gradient norm at update {self.cursor["step"] + 1}')
        lr = self.opt.param_groups[0]['lr']
        self.opt.step()
        if hasattr(self.model, 'invalidate_cache'):
            self.model.invalidate_cache()
        self._update_emas()
        c = self.cursor
        self.cursor = dict(step=c['step'] + 1, epoch=c['epoch'] + int(epoch_end),
                           batch=0 if epoch_end else c['batch'] + 1,
                           examples=c['examples'] + len(x), loss=parts['loss'])
        if epoch_end:
            self.scheduler.step()
        return dict(parts, grad_norm=float(norm), clipped=bool(norm > self.recipe.clip), lr=lr)

    # -- state ----------------------------------------------------------------------------
    def state(self, kind: str) -> dict:
        with_ema = kind != 'snapshot' or self.cursor['step'] in self.recipe.ema_snapshot_steps
        ck = dict(kind=kind, recipe=self.recipe.to_json(), cursor=dict(self.cursor),
                  model_state_dict=self.model.state_dict(),
                  ema_state_dicts={str(d): e for d, e in self.emas.items()} if with_ema else {})
        if kind != 'snapshot':
            ck.update(optimizer_state_dict=self.opt.state_dict(),
                      scheduler_state_dict=self.scheduler.state_dict(),
                      streams={k: g.get_state() for k, g in self.streams.items()})
        return ck

    def resume(self, ck: dict):
        # max_updates is a stopping point, not part of the run identity: the full run with
        # seed 42 continues the screening run (plan section 2, same cosine horizon).
        def ident(d):
            return {k: v for k, v in d.items() if k != 'max_updates'}
        if ident(ck['recipe']) != ident(self.recipe.to_json()):
            raise ValueError('resume refused: recipe differs from the checkpoint')
        self.model.load_state_dict(ck['model_state_dict'])
        self.opt.load_state_dict(ck['optimizer_state_dict'])
        self.scheduler.load_state_dict(ck['scheduler_state_dict'])
        self.emas = {float(d): {k: v.to(self.device) for k, v in e.items()}
                     for d, e in ck['ema_state_dicts'].items()}
        for k, g in self.streams.items():
            g.set_state(ck['streams'][k].cpu())
        self.cursor = dict(ck['cursor'])


REPLACE_ATTEMPTS = 10
REPLACE_BASE_DELAY = 0.5      # seconds; doubled per attempt, capped at 30 s (~2.5 min in total)


def _retry_on_lock(fn, *args, attempts: int | None = None, base_delay: float | None = None):
    """Call ``fn(*args)``, retrying on PermissionError.

    On Windows a freshly written multi-GB file is often held open for a moment by another
    process (virus scanner, indexer), so ``os.replace``/``os.unlink`` fail with WinError 32
    (found in the 50-update BB1 smoke, 2026-12-21). Retrying with backoff keeps a long run from
    dying at a milestone save. Any other error, or the last failed attempt, is raised."""
    attempts = REPLACE_ATTEMPTS if attempts is None else attempts
    base_delay = REPLACE_BASE_DELAY if base_delay is None else base_delay
    for k in range(attempts):
        try:
            return fn(*args)
        except PermissionError:
            if k == attempts - 1:
                raise
            time.sleep(min(30.0, base_delay * 2 ** k))


def _atomic_save(obj, path: pathlib.Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        torch.save(obj, tmp)
        _retry_on_lock(os.replace, tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                _retry_on_lock(os.unlink, tmp)
            except PermissionError:
                pass    # never mask the original error with a cleanup failure


def _publish_snapshot(trainer: W8Trainer, run_dir: pathlib.Path) -> pathlib.Path:
    """Write u{step:06d}.pt once; an existing file must hold exactly these weights."""
    target = run_dir / 'snapshots' / f"u{trainer.cursor['step']:06d}.pt"
    if target.exists():
        ck = torch.load(target, map_location='cpu', weights_only=True)
        live = trainer.model.state_dict()
        if ck['cursor']['step'] != trainer.cursor['step'] or not all(
                torch.equal(ck['model_state_dict'][k], v.detach().cpu()) for k, v in live.items()):
            raise ValueError(f'published snapshot {target} holds different weights')
        return target
    _atomic_save(trainer.state('snapshot'), target)
    return target


class _StopFlag:
    def __init__(self):
        self.signum = None

    def __call__(self, signum, frame):
        self.signum = signum


def train_loop(trainer: W8Trainer, data: tuple, run_dir, *, resume: bool = False,
               max_minutes: float = 0.0, log_every: int = 1, checkpoint_every: int = 666) -> dict:
    """Train until ``max_updates`` (or the full horizon), a signal or the time budget.

    ``data`` = (clean targets, density index, grids) from ``data.tile_copies``. The epoch
    permutation comes from the ``epoch`` stream. Unlike the worktree trainer (which restarts an
    unfinished epoch), the checkpoint stores the current permutation, the cursor and every stream
    state, so a resume continues exactly where the run stopped (tested: resume == uninterrupted).
    ``checkpoint_every``: additional crash-safety checkpoint interval in updates (0 = milestones
    only); it does not change the numerics because the resume is exact."""
    r = trainer.recipe
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_path = run_dir / 'checkpoint_last.pt'
    if resume:
        if not ck_path.exists():
            raise FileNotFoundError(f'no checkpoint to resume in {run_dir}')
        ck = torch.load(ck_path, map_location='cpu', weights_only=True)
        trainer.resume(ck)
        perm = ck.get('perm')
        if perm is not None:
            perm = perm.to(data[0].device)
        if trainer.cursor['step'] in r.milestones:
            _publish_snapshot(trainer, run_dir)
        del ck
    else:
        if ck_path.exists():
            raise FileExistsError(f'{ck_path} exists; use resume')
        perm = None
    n = len(data[0])
    per_epoch = math.ceil(n / r.mini_batch)
    horizon = r.epochs * per_epoch
    stop_at = min(r.max_updates or horizon, horizon)
    flag = _StopFlag()
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    started = time.perf_counter()
    log_path = run_dir / 'train_log.jsonl'
    reason = 'done'
    try:
        for s in handlers:
            signal.signal(s, flag)
        with log_path.open('a' if resume else 'w', encoding='utf-8') as log:
            while trainer.cursor['step'] < stop_at:
                if perm is None:
                    perm = torch.randperm(n, device=data[0].device, generator=trainer.streams['epoch'])
                i =trainer.cursor['batch'] * r.mini_batch
                idx = perm[i:i + r.mini_batch]
                epoch_end = i + r.mini_batch >= n
                t0 = time.perf_counter()
                diagnostics = {}
                x, parts = w8data.make_batch(data, idx, trainer.streams, r, diagnostics)
                metrics = trainer.update(x, parts, epoch_end)
                if trainer.device.type == 'cuda':
                    torch.cuda.synchronize()
                metrics.update(diagnostics)
                metrics.update(trainer.cursor, seconds_update=time.perf_counter() - t0,
                               seconds=time.perf_counter() - started)
                if trainer.cursor['step'] % log_every == 0:
                    print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
                if epoch_end:
                    perm = None
                step = trainer.cursor['step']
                if step in r.milestones:
                    _atomic_save(dict(trainer.state('checkpoint'), perm=perm), ck_path)
                    _publish_snapshot(trainer, run_dir)
                elif checkpoint_every and step % checkpoint_every == 0:
                    _atomic_save(dict(trainer.state('checkpoint'), perm=perm), ck_path)
                if flag.signum is not None:
                    reason = 'signal'
                    break
                if max_minutes and time.perf_counter() - started > 60 * max_minutes:
                    reason = 'time_budget'
                    break
    finally:
        for s, h in handlers.items():
            signal.signal(s, h)
    _atomic_save(dict(trainer.state('checkpoint'), perm=perm), ck_path)
    if trainer.cursor['step'] >= stop_at:
        _publish_snapshot(trainer, run_dir)
    return dict(reason=reason, step=trainer.cursor['step'], stop_at=stop_at,
                updates_per_epoch=per_epoch, horizon=horizon)


def copy_model(model):
    return copy.deepcopy(model)
