"""Review #48 probe (CPU, read-only DB): TR1 acceptance, fallback strength, TR3a no-op check."""
import sys, pathlib
import torch
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'thesis_architecture'))
from research_2026_12.w8 import data as d
from research_2026_12.w8.trainer import Recipe

torch.manual_seed(0)
split = d.load_split(split='train')
from analyze_e27 import family
names = [name.split('#')[0].split('@')[0] for name in split.shape_names]
groups = ['flat' if name.startswith('flat_') else family(name) for name in names]
counts = {}
data = d.tile_copies(split, 1, 'cpu')
streams = d.make_streams(42, 'cpu')
r = Recipe(extra={'training': 'reject'})
base = Recipe()
n_items, fails, tries, shrink, clamp_frac = 0, 0, 0, [], []
g = torch.Generator().manual_seed(7)
for _ in range(30):
    idx = torch.randint(0, len(data[0]), (256,), generator=g)
    diag = {}
    x, p = d.make_batch(data, idx, streams, r, diag)
    a = torch.tensor(diag['augmentation'])
    for row, failed in zip(idx.tolist(), a[:, 2].tolist()):
        group = groups[row]
        total, rejected = counts.get(group, (0, 0))
        counts[group] = total + 1, rejected + failed
    n_items += len(a); fails += int(a[:, 2].sum()); tries += int(a[:, 1].sum())
    assert ((x >= 0) & (x <= 1)).all() and ((p[..., :2] >= 0) & (p[..., :2] <= 1)).all()
    # baseline clamp: fraction of items where clamping changed a trajectory coordinate
    st = d.make_streams(43, 'cpu')
    parts = d.sample_particles(data[2], data[1][idx], 256, 'cpu', generator=st['particles'])
    xa, _ = d.augment_batch(data[0][idx], parts, rot_range=20, scale_range=(0.75, 1.25),
                            trans_range=0.08, noise_std=0.015, geometry=st['geometry'],
                            noise=st['noise'], clamp=False)
    clamp_frac.append(((xa < 0) | (xa > 1)).any((1, 2)).float().mean().item())
    # fallback strength: bounding-box size ratio of accepted vs original trajectory for failed items
    f = a[:, 2].bool()
    if f.any():
        o = data[0][idx][f]
        ext = lambda z: (z.amax(1) - z.amin(1)).norm(dim=-1)
        moved = (x[f] - o).norm(dim=-1).mean(1)
        shrink += moved.tolist()
print(f'items {n_items}  fallback rate {fails / n_items:.4f}  mean tries {tries / n_items:.3f}')
for group, (total, rejected) in sorted(counts.items()):
    print(f'{group}: accepted {total-rejected}/{total} ({1-rejected/total:.2%})')
print(f'baseline: items with >=1 clamped trajectory coordinate {sum(clamp_frac) / len(clamp_frac):.3f}')
if shrink:
    s = torch.tensor(shrink)
    print(f'fallback items: mean displacement from original {s.mean():.4f} (median {s.median():.4f}, '
          f'frac < 1e-3: {(s < 1e-3).float().mean():.3f})')
