"""Stage-A-compatible comparison panels for the frozen checkpoints (06_w8_plan.md section 4.6).

Produces the external rows that ``w8_confirm.py --frozen`` reads: one row per (model, shape) for
dit630, old500 and selfsup, evaluated with exactly the W8 harness pairing and post-processing:

* targets, starts, conditioning particles and source noise from ``eval_w8.prepare_targets``
  (starts ``default_holdout_starts(seed=42)``, particles seed ``100+i``, 16 noise tensors from a
  CPU generator seeded ``1000+i``);
* E_arclen/E_param selection, Adam 25/200 refinement, best-of-M and every metric from
  ``eval_w8.evaluate_shape`` itself (not a copy), so every column means the same as in the
  harness rows.

Only the sampler differs, because the frozen checkpoints are not harness models:

* ``dit630`` and ``old500``: the Stage A deployment sampler ``sampler_variants.sample`` (Euler,
  16 steps, CFG 2.0, same ``x0``). dit630 carries ``start_inpaint`` (control point 0 held at the
  start during integration); old500 receives the start only through its FiLM start embedding,
  and control point 0 is set to the start after integration (``start_mode`` column). Before
  each shape the harness sampler ``formulations.cfm_sample`` is run untimed on the same inputs;
  ``sampler_max_diff`` is the largest difference on control points 1..24 (equivalence check) and
  ``start_err_untouched`` the largest start error before the final projection.
* ``selfsup``: a single forward pass ``model(z=x0, particles)`` with the same 16 noise tensors as
  sequence input. The registered checkpoint has no start conditioning and ignores the start, so
  control point 0 is projected onto the start (stage S1 of plan P10, like every harness
  candidate, whose control point 0 equals the start). The untouched start error is reported in
  ``start_err_untouched``; ``start_err_max`` refers to the projected candidates.

Run from ``thesis_architecture/`` (GPU, one job at a time; about 3 x 25 full-protocol shapes):
    python -m research_2026_12.w8_frozen_panel --out <new dir> [--shape_set CONF25]
The output directory is fingerprinted (checkpoints, code, pairing); finished (model, shape) rows
are skipped on resume.
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys
import time

import torch

from .w8 import eval_w8 as ev
from .w8 import formulations

FROZEN = ('dit630', 'old500', 'selfsup')
_STAGEA = ev.w8data._THESIS / 'evaluation_full_matrix' / 'stageA_model_probes'
_EVAL = ev.w8data._THESIS / 'evaluation_full_matrix'
for _p in (_STAGEA, _EVAL):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import sampler_variants as sv  # noqa: E402

FORMULATION = 'frozen_stageA'
PAIRING = 'stageA: starts seed 42, particles 100+i, x0 1000+i'
EXTRA_FIELDS = ['grid_sha256', 'start_mode', 'start_err_untouched', 'sampler_max_diff',
                'checkpoint_sha16']
FIELDS = ev.FIELDS + EXTRA_FIELDS


class FrozenArm:
    """Duck-typed stand-in for a harness model inside ``eval_w8.evaluate_shape``."""
    formulation = FORMULATION

    def __init__(self, name: str, net: torch.nn.Module):
        self.name, self.net = name, net.eval()
        self.selfsup = name == 'selfsup'
        if self.selfsup and getattr(net, 'start_cond', False):
            raise ValueError('selfsup checkpoint is start-conditioned; the projection note no longer applies')
        inpaint = bool(getattr(net, 'start_inpaint', False))
        self.start_mode = ('projected_cp0_start_ignored' if self.selfsup else
                           'inpaint_all_steps' if inpaint else 'film_start_then_projected_cp0')

    @torch.no_grad()
    def raw(self, particles, *, n, steps, cfg, start, x0):
        """Candidates before any start projection (diagnostics; selfsup only path)."""
        dev = next(self.net.parameters()).device
        parts = particles[None] if particles.ndim == 2 else particles
        parts = parts.to(dev).expand(n, -1, -1).contiguous()
        return self.net(x0.to(device=dev, dtype=torch.float32), parts)

    @torch.no_grad()
    def __call__(self, particles, *, n, steps, cfg, start, x0=None, generator=None):
        if x0 is None:          # warm-up call only
            x0 = torch.randn(n, 25, 2, generator=generator)
        if self.selfsup:
            cps = self.raw(particles, n=n, steps=steps, cfg=cfg, start=start, x0=x0).clone()
            cps[:, 0, :] = start.to(cps.device, cps.dtype).reshape(1, -1)
            return cps
        return sv.sample(self.net, particles, start, n_samples=n, nfe=steps, integrator='euler',
                         cfg_weight=cfg, x0=x0)


def _frozen_sample(model, particles, **kw):
    return model(particles, **kw)


formulations.FORMULATIONS.setdefault(FORMULATION, (None, _frozen_sample))


@torch.no_grad()
def diagnostics(arm: FrozenArm, target, steps=ev.STEPS, cfg=ev.CFG) -> dict:
    """Untimed: start error before projection and equivalence to the harness sampler."""
    name, phi, phi_k, k_idx, lam, parts, start_np, x0 = target
    start_t = torch.as_tensor(start_np, dtype=torch.float32)
    used = arm(parts, n=ev.N_CAND, steps=steps, cfg=cfg, start=start_t, x0=x0).float().cpu()
    if arm.selfsup:
        untouched = arm.raw(parts, n=ev.N_CAND, steps=steps, cfg=cfg, start=start_t, x0=x0).float().cpu()
        diff = float((used[:, 1:] - untouched[:, 1:]).abs().max())
    else:
        untouched = formulations.cfm_sample(arm.net, parts, n=ev.N_CAND, steps=steps, cfg=cfg,
                                            start=start_t, x0=x0).float().cpu()
        diff = float((used[:, 1:] - untouched[:, 1:]).abs().max())
    err = float((untouched[:, 0, :] - start_t[None]).abs().max())
    return dict(start_mode=arm.start_mode, start_err_untouched=err, sampler_max_diff=diff)


def load_arm(name: str, device) -> tuple[FrozenArm, pathlib.Path]:
    from model_registry import CHECKPOINTS_2D, load_2d_planner
    planner = load_2d_planner(name, steps=ev.STEPS, cfg_weight=ev.CFG, device=str(device))
    if int(planner.nxi) != 25:
        raise ValueError(f'{name}: nxi={planner.nxi}, expected 25')
    return FrozenArm(name, planner.model), pathlib.Path(CHECKPOINTS_2D[name])


def valid_row(row, identity):
    cfg = identity['config']
    sha = identity['checkpoints'].get(row['candidate'], '')
    return (len(sha) == 64 and row.get('checkpoint_sha16') == row.get('snapshot_sha16') == sha[:16]
            and row.get('shape_set') == cfg['shape_set']
            and row.get('grid_sha256') == cfg['grids'].get(row['shape'], '')
            and row.get('sample_steps') == str(cfg['steps'])
            and row.get('early_iters') == str(cfg['iters']['early'])
            and row.get('final_iters') == str(cfg['iters']['refine'])
            and all(row.get(k) and math.isfinite(float(row[k])) for k in
                    ('start_err_max', 'start_err_untouched', 'sampler_max_diff',
                     'q_e_arc_it200', 'qp_e_par_it200', 'q_e_arc_it25', 'qp_e_par_it25')))


def _done(csv_path: pathlib.Path, identity) -> set:
    if not csv_path.exists():
        return set()
    with csv_path.open('rb') as raw:
        if not raw.seek(0, 2):
            raise ValueError(f'empty CSV: {csv_path}')
        raw.seek(-1, 2)
        if raw.read() != b'\n':
            raise ValueError(f'unterminated CSV row: {csv_path}')
    with csv_path.open(encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f'{csv_path} has a different column layout; use a new --out')
        done = set()
        for r in reader:
            key = (r['candidate'], r['shape'])
            if key in done or None in r or not valid_row(r, identity):
                raise ValueError(f'duplicate or truncated row in {csv_path}: {key}')
            done.add(key)
        return done


def code_files() -> dict:
    files = ev.code_files()
    files['w8_frozen_panel.py'] = pathlib.Path(__file__).resolve()
    files['sampler_variants.py'] = _STAGEA / 'sampler_variants.py'
    files['selfsup_planner.py'] = _EVAL / 'selfsup_planner.py'
    files['apply_cfm_belief.py'] = ev.w8data._THESIS / 'exploration' / 'apply_cfm_belief.py'
    files['selfsup_model'] = ev.w8data._THESIS / 'flow_matching_particles_selfsupervised.py'
    return files


def run(args) -> pathlib.Path:
    from fingerprint import file_sha256, prepare_run_dir
    from research_2026_12.confirm_shapes import hashes
    from model_registry import CHECKPOINTS_2D
    models = list(args.models)
    if len(set(models)) != len(models) or not set(models) <= set(FROZEN):
        raise ValueError(f'unknown frozen model in {models}')
    shapes = ev.load_shapes(args.shape_set, args.n_shapes)
    grids = hashes(shapes)
    iters = dict(steps=ev.STEPS, refine=args.refine_iters,
                 early=min(args.refine_iters, ev.EARLY_ITERS, 5 if args.smoke else ev.EARLY_ITERS))
    config = dict(device=args.device, kind='w8_frozen_panel', grids=grids, shape_set=args.shape_set,
                  n_shapes=args.n_shapes, models=models, protocol='full', n_cand=ev.N_CAND,
                  steps=ev.STEPS, cfg=ev.CFG, iters=iters, bom_sizes=list(ev.BOM_SIZES),
                  pairing=PAIRING, smoke=bool(args.smoke))
    out = args.out.resolve()
    manifest = prepare_run_dir(out, config, checkpoints={m: CHECKPOINTS_2D[m] for m in models},
                    code_files=code_files(), resume=True, extra=dict(device=args.device))
    csv_path = out / 'rows.csv'
    done = _done(csv_path, manifest['identity'])
    device = torch.device(args.device)
    targets = ev.prepare_targets(shapes, device)
    basis = ev.sa.bspline_basis(25, 128, 5)
    basis_t = torch.as_tensor(basis)
    new = not csv_path.exists()
    with csv_path.open('a', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, restval='')
        if new:
            writer.writeheader()
        for name in models:
            pending = [t for t in targets if (name, t[0]) not in done]
            if not pending:
                continue
            arm, ckpt = load_arm(name, device)
            sha16 = file_sha256(ckpt)[:16]
            # warm-up: first-call overhead must not enter sample_ms
            arm(pending[0][5], n=ev.N_CAND, steps=ev.STEPS, cfg=ev.CFG,
                start=torch.as_tensor(pending[0][6], dtype=torch.float32))
            t_model = time.perf_counter()
            for target in pending:
                diag = diagnostics(arm, target)
                row = ev.evaluate_shape(arm, target, basis, basis_t, device, 'full', iters)
                row.update(diag, sample_steps=ev.STEPS, reference='', candidate=name, run='frozen',
                           snapshot=0, weights='frozen', shape_set=args.shape_set,
                           shape=target[0], snapshot_sha16=sha16, checkpoint_sha16=sha16,
                           grid_sha256=grids[target[0]])
                writer.writerow(row)
                fh.flush()
            print(f'[w8_frozen_panel] {name}: {len(pending)} shapes in '
                  f'{time.perf_counter() - t_model:.0f}s', flush=True)
            del arm
    return csv_path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Stage-A-compatible panels of the frozen checkpoints '
                                             'dit630, old500 and selfsup for w8_confirm --frozen.')
    ap.add_argument('--out', type=pathlib.Path, required=True, help='new or resumable output directory')
    ap.add_argument('--shape_set', choices=['VAL', 'CONF25'], default='CONF25')
    ap.add_argument('--n_shapes', type=int, default=25)
    ap.add_argument('--models', nargs='+', default=list(FROZEN), choices=FROZEN)
    ap.add_argument('--refine_iters', type=int, default=ev.REFINE_ITERS)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true', help='tiny refinement budget for tests')
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.smoke:
        args.refine_iters = min(args.refine_iters, 10)
    print(run(args))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
