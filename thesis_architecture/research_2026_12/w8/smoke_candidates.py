"""Small CPU harness checks. No checkpoint writes and no model selection."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch

from . import candidates, data, formulations, train_w8
from .trainer import W8Trainer, build_ergodic


def check(name, reference, updates):
    extra = ['--reference', reference] if name in candidates.VARIANTS else []
    args = train_w8.parse_args(['--candidate', name, '--smoke', '--device', 'cpu',
                                '--mini_batch', '4', '--micro_batch', '4', *extra])
    r = train_w8.make_recipe(args)
    split = data.load_split(limit=32)
    dataset = data.tile_copies(split, 1, 'cpu')
    streams = data.make_streams(r.seed, 'cpu')
    model = candidates.build_model(name, 'cpu', seed=r.seed, reference=args.reference)
    trainer = W8Trainer(model, r, streams, build_ergodic(r, 'cpu'))
    start = time.perf_counter()
    for i in range(updates):
        if i % 8 == 0:
            order = torch.randperm(32, generator=streams['epoch'])
        idx = order.view(8, 4)[i % 8]
        x, p = data.make_batch(dataset, idx, streams, r)
        metrics = trainer.update(x, p, epoch_end=i % 8 == 7)
    elapsed = time.perf_counter() - start
    model.eval()
    direct = r.formulation in ('regression', 'wta', 'selfsup')
    steps = 1 if direct else 16
    for budget in ((1, 2, 4, 16) if name == 'GF2' else (steps,)):
        y = formulations.sample(r.formulation, model, p[:1], n=16, start=x[0, 0], steps=budget)
        assert y.shape == (16, 25, 2) and torch.isfinite(y).all()
        assert torch.equal(y[:, 0], x[0, 0].expand(16, 2))
    timing = train_w8.inference_ms(model, p[:1], n=1, steps=steps, repeats=3)
    return dict(candidate=name, reference=args.reference, params=candidates.count_params(model),
                updates=updates, device='cpu', batch=4, seconds=elapsed,
                final_loss=metrics['loss'], **timing)


def collect(folder, reference):
    """Seal the CPU test table against the final reproduction code, never resume smokes."""
    from fingerprint import build_identity, file_sha256, fingerprint_of, git_state

    rows = []
    for name in sorted(candidates.CANDIDATES | candidates.VARIANTS):
        with (folder / f'{name}.csv').open(encoding='utf-8', newline='') as f:
            row, = csv.DictReader(f)
        expected = reference if name in candidates.VARIANTS else ''
        if (row['candidate'], row['reference'], row['updates']) != (name, expected, '100'):
            raise ValueError(f'Unexpected smoke row for {name}')
        rows.append(row)
    config = dict(reference=reference, seed=42, updates=100, batch=4, micro_batch=4,
                  smoke=train_w8.SMOKE | dict(mini_batch=4, max_updates=100),
                  device='cpu', torch=str(torch.__version__), threads=torch.get_num_threads(),
                  db_sha256=file_sha256(data.DEFAULT_DB), candidates=[row['candidate'] for row in rows])
    identity = build_identity(config, code_files=train_w8.code_files())
    table = folder / 'timings.csv'
    with table.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (folder / 'manifest.json').open('x', encoding='utf-8') as f:
        json.dump(dict(identity=identity, fingerprint=fingerprint_of(identity), git=git_state(),
                       table_sha256=file_sha256(table), scope='post-test reproduction sources'),
                  f, indent=2)


def save(row, path):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['collect', *sorted(candidates.CANDIDATES | candidates.VARIANTS)])
    parser.add_argument('--reference', default='BB7', choices=sorted(candidates.CANDIDATES))
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.name == 'collect':
        return collect(args.out, args.reference)
    if args.out.exists():
        raise FileExistsError(args.out)
    row = check(args.name, args.reference, args.updates)
    save(row, args.out)


if __name__ == '__main__':
    main()
