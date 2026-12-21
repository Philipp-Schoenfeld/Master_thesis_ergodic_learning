"""W8 training CLI: one fingerprinted, resumable run of one candidate.

Example (screening run of the baseline, plan 06_w8_plan.md section 4):
    python -m research_2026_12.w8.train_w8 --candidate BB0 --seed 42 --max_updates 13320 \
        --max_minutes 600
(run from ``thesis_architecture/``). ``--resume`` continues a run directory with the same
fingerprint; ``max_updates`` is not part of the fingerprint, so the full run with seed 42
continues the screening run. Exit codes: 0 finished, 75 stopped by the time budget (resumable),
130 stopped by a signal (resumable).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time

import torch

from . import candidates as cands
from . import data as w8data
from . import formulations
from .trainer import Recipe, W8Trainer, build_ergodic, train_loop

DEFAULT_OUT = w8data.REPO_ROOT / 'Kontext' / '2026-12-19_autonome_forschung' / 'runs' / 'w8'
WARMUP_UPDATES = 20

# Tiny settings for CPU smokes and tests (also part of the fingerprint when used).
SMOKE = dict(limit_rows=32, mini_batch=8, micro_batch=4, copies=1, n_particles=32, erg_pts=32,
             max_updates=6)


def code_files() -> dict:
    here = pathlib.Path(__file__).resolve().parent
    thesis = w8data._THESIS
    files = {p.name: p for p in sorted(here.glob('*.py'))}
    for name in ('flow_matching_cond_particles_dit.py', 'flow_matching_cond_particles_start.py',
                 'flow_matching_cond_spectral_crossattn.py', 'ergodic_metric.py'):
        files[name] = thesis / name
    return files


def make_recipe(args) -> Recipe:
    spec = cands.resolve(args.candidate, args.reference)
    r = Recipe(seed=args.seed, max_updates=args.max_updates, formulation=spec['formulation'],
               extra={k: spec[k] for k in ('reference', 'encoder', 'training') if k in spec})
    if r.formulation in ('regression', 'wta', 'selfsup'):
        r.p_drop = 0.0
    if r.extra.get('training') == 'reject' and args.log_every != 1:
        raise ValueError('TR1 requires logging every update')
    for key in ('mini_batch', 'micro_batch', 'copies', 'n_particles', 'lambda_erg', 'erg_pts'):
        val = getattr(args, key)
        if val is not None:
            setattr(r, key, val)
    return r


def run_config(args, recipe: Recipe) -> dict:
    rj = {k: v for k, v in recipe.to_json().items() if k != 'max_updates'}
    return dict(candidate=args.candidate, spec=cands.resolve(args.candidate, args.reference), recipe=rj,
                db_sha256=w8data_db_sha(args.db), limit_rows=args.limit_rows, split='train')


def w8data_db_sha(db) -> str:
    from fingerprint import file_sha256
    return file_sha256(db)


@torch.no_grad()
def inference_ms(model, particles, *, n=16, steps=16, cfg=2.0, repeats=5) -> dict:
    """Warm GPU/CPU latency of one pool of ``n`` samples (synchronized), median over repeats."""
    if model.formulation in ('regression', 'wta', 'selfsup'):
        steps = 1
    model.eval()
    sync = torch.cuda.synchronize if particles.is_cuda else (lambda: None)
    start = particles.reshape(-1, particles.shape[-1])[0, :2].clone()   # (2,) first particle
    formulations.sample(model.formulation, model, particles, n=n, steps=steps, cfg=cfg, start=start)  # warm-up
    times = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        formulations.sample(model.formulation, model, particles, n=n, steps=steps, cfg=cfg, start=start)
        sync()
        times.append(1000 * (time.perf_counter() - t0))
    model.train()
    return dict(infer_ms_median=statistics.median(times), infer_n=n, infer_steps=steps,
                infer_repeats=repeats)


def augmentation_summary(log_path, names):
    """Report acceptance rates by generator family, counting repeated log steps once."""
    from analyze_e27 import family
    latest = {}
    with log_path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            counts = {}
            for density, tries, failed in row['augmentation']:
                name = names[density].split('#')[0].split('@')[0]
                group = 'flat' if name.startswith('flat_') else family(name)
                c = counts.setdefault(group, [0, 0, 0])
                c[0] += 1
                c[1] += tries
                c[2] += failed
            latest[row['step']] = counts
    total = {}
    for counts in latest.values():
        for group, values in counts.items():
            previous = total.setdefault(group, [0, 0, 0])
            total[group] = [a+b for a, b in zip(previous, values)]
    return {group: dict(samples=n, attempts=t, fallbacks=f, acceptance=(n-f)/t,
                        success_within_eight=(n-f)/n) for group, (n, t, f) in total.items()}


def summarize_log(log_path: pathlib.Path, warmup: int = WARMUP_UPDATES) -> dict:
    rows = []
    with log_path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows.append({k: row[k] for k in ('step', 'seconds_update', 'loss', 'clipped')})
    secs = [r['seconds_update'] for r in rows if r['step'] > warmup] or \
        [r['seconds_update'] for r in rows]
    if not secs:
        return {}
    secs_sorted = sorted(secs)
    p90 = secs_sorted[min(len(secs_sorted) - 1, int(0.9 * len(secs_sorted)))]
    return dict(updates_logged=len(rows), s_update_median=statistics.median(secs), s_update_p90=p90,
                clipped_fraction=sum(r.get('clipped', False) for r in rows) / len(rows),
                last_loss=rows[-1]['loss'], last_step=rows[-1]['step'])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Train one W8 candidate (fingerprinted, resumable).')
    ap.add_argument('--candidate', required=True, choices=sorted(cands.CANDIDATES | cands.VARIANTS))
    ap.add_argument('--reference', choices=sorted(cands.CANDIDATES))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max_updates', type=int, default=13320,
                    help='stop after this many committed updates (0 = full 119 880 horizon)')
    ap.add_argument('--max_minutes', type=float, default=0.0, help='wall-clock budget (0 = none)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--out_root', type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument('--run_name', default=None, help='default: <candidate>-s<seed>[-smoke]')
    ap.add_argument('--db', type=pathlib.Path, default=w8data.DEFAULT_DB)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit_rows', type=int, default=None, help='first N train rows only (smoke)')
    ap.add_argument('--mini_batch', type=int, default=None)
    ap.add_argument('--micro_batch', type=int, default=None)
    ap.add_argument('--copies', type=int, default=None)
    ap.add_argument('--n_particles', type=int, default=None)
    ap.add_argument('--lambda_erg', type=float, default=None)
    ap.add_argument('--erg_pts', type=int, default=None)
    ap.add_argument('--smoke', action='store_true', help='tiny CPU-sized settings: ' + json.dumps(SMOKE))
    ap.add_argument('--log_every', type=int, default=1)
    args = ap.parse_args(argv)
    if args.smoke:
        for k, v in SMOKE.items():
            if getattr(args, k) in (None, 13320):
                setattr(args, k, v)
    return args


def main(argv=None) -> int:
    from fingerprint import prepare_run_dir
    args = parse_args(argv)
    recipe = make_recipe(args)
    name = args.run_name or f"{args.candidate}-s{args.seed}" + ('-smoke' if args.smoke else '')
    run_dir = args.out_root / name
    config = run_config(args, recipe)
    sources = code_files()
    if args.candidate == 'TR1':
        sources['family'] = w8data._RESEARCH / 'analyze_e27.py'
    prepare_run_dir(run_dir, config, code_files=sources, resume=args.resume,
                    extra=dict(max_updates=args.max_updates, device=args.device))
    device = torch.device(args.device)
    split = w8data.load_split(args.db, 'train', nxi=recipe.nxi, limit=args.limit_rows)
    data = w8data.tile_copies(split, recipe.copies, device)
    model = cands.build_model(args.candidate, device, seed=recipe.seed, nxi=recipe.nxi, reference=args.reference)
    streams = w8data.make_streams(recipe.seed, device)
    trainer = W8Trainer(model, recipe, streams, build_ergodic(recipe, device))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    result = train_loop(trainer, data, run_dir, resume=args.resume, max_minutes=args.max_minutes,
                        log_every=args.log_every)
    wall = time.perf_counter() - t0
    parts = w8data.sample_particles(data[2], data[1][:1], recipe.n_particles, device,
                                    mode=recipe.sample_mode,
                                    generator=torch.Generator(device=device).manual_seed(0))
    from .variants import DENSE, pack
    if model.w8_encoder in DENSE:
        parts = pack(parts, torch.nn.functional.interpolate(
            data[2][data[1][:1], None], size=64, mode='bilinear', align_corners=True))
    if args.candidate == 'TR1':
        names = {int(i): name for i, name in zip(split.density_index, split.shape_names)}
        (run_dir / 'density_names.json').write_text(json.dumps(names), encoding='utf-8')
    summary = dict(result, candidate=args.candidate, seed=recipe.seed, params=cands.count_params(model),
                   wall_seconds_invocation=wall, device=str(device),
                   peak_mem_mb=(torch.cuda.max_memory_allocated(device) / 2**20
                                if device.type == 'cuda' else None),
                   **summarize_log(run_dir / 'train_log.jsonl'), **inference_ms(model, parts))
    if args.candidate == 'TR1':
        summary['augmentation'] = augmentation_summary(run_dir / 'train_log.jsonl', names)
    with (run_dir / 'summaries.jsonl').open('a', encoding='utf-8') as f:
        print(json.dumps(summary), file=f)
    print(json.dumps(summary, indent=1))
    if result['reason'] == 'signal':
        return 130
    return 0 if result['step'] >= result['stop_at'] else 75


if __name__ == '__main__':
    raise SystemExit(main())
