"""W8 harness core: accumulation equivalence, determinism, exact resume, sampler, LM data (CPU)."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from w8 import data as w8data
from w8 import formulations
from w8.trainer import Recipe, W8Trainer, train_loop, build_ergodic


class TinyModel(nn.Module):
    """Deterministic stand-in with the particle-model contract (no dropout)."""
    start_inpaint = True

    def __init__(self, nxi=25):
        super().__init__()
        self.enc = nn.Linear(3, 16)
        self.net = nn.Sequential(nn.Linear(nxi * 2 + 1 + 16 + 2, 64), nn.SiLU(), nn.Linear(64, nxi * 2))
        self.null = nn.Parameter(torch.zeros(16))
        self.nxi = nxi

    def forward(self, x, t, particles, cond_drop_mask=None, start=None):
        tok = self.enc(particles)
        w = torch.softmax(tok[..., :1], dim=1)          # attention pooling, not a plain mean
        c = (w * tok).sum(dim=1)
        if cond_drop_mask is not None:
            c = torch.where(cond_drop_mask[:, None], self.null.expand_as(c), c)
        s = start if start is not None else torch.zeros(len(x), 2)
        h = torch.cat([x.flatten(1), t[:, None], c, s], dim=1)
        return self.net(h).view(len(x), self.nxi, 2), None


def synthetic_data(n_traj=8, copies=4, res=16, seed=0):
    rng = np.random.default_rng(seed)
    targets = rng.uniform(0.1, 0.9, size=(n_traj, 25, 2)).astype(np.float32)
    grids = rng.uniform(0, 1, size=(4, res, res)).astype(np.float32)
    split = w8data.LMSplit(targets, np.arange(n_traj) % 4, grids, ['p'] * 4, ['s'] * n_traj)
    return w8data.tile_copies(split, copies, 'cpu')


def recipe(**kw):
    base = dict(epochs=3, mini_batch=8, micro_batch=8, copies=4, n_particles=16, lambda_erg=0.0,
                milestones=(3, 6), seed=7)
    base.update(kw)
    return Recipe(**base)


def make(r, seed_model=0):
    torch.manual_seed(seed_model)
    m = TinyModel()
    return W8Trainer(m, r, w8data.make_streams(r.seed, 'cpu'))


def test_accumulation_equals_large_batch():
    data = synthetic_data()
    grads = []
    for micro in (8, 2):
        tr = make(recipe(micro_batch=micro, mini_batch=8))
        idx = torch.arange(8)
        x, p = w8data.make_batch(data, idx, tr.streams, tr.recipe)
        tr.backward(x, p)
        grads.append([q.grad.clone() for q in tr.model.parameters() if q.grad is not None])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)


def test_sinkhorn_accumulation_real_batch():
    data = synthetic_data(64)
    grads = []
    for micro in (256, 64):
        tr = make(recipe(micro_batch=micro, mini_batch=256, lambda_erg=630, erg_pts=32, p_drop=0))
        tr.ergodic = build_ergodic(tr.recipe, 'cpu')
        tr.backward(*w8data.make_batch(data, torch.arange(256), tr.streams, tr.recipe))
        grads.append(torch.cat([p.grad.flatten() for p in tr.model.parameters() if p.grad is not None]))
    torch.testing.assert_close(*grads, atol=1e-6, rtol=1e-5)


def test_mini_batch_must_be_multiple():
    with pytest.raises(ValueError):
        make(recipe(mini_batch=8, micro_batch=3))


def _final_params(tr):
    return torch.cat([p.detach().flatten() for p in tr.model.parameters()])


def test_same_seed_same_run(tmp_path):
    data = synthetic_data()
    outs = []
    for k in range(2):
        tr = make(recipe(max_updates=5))
        train_loop(tr, data, tmp_path / f'r{k}')
        outs.append((_final_params(tr), (tmp_path / f'r{k}' / 'train_log.jsonl').read_text().count('\n')))
    assert torch.equal(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1] == 5


def test_screening_continues_into_longer_run(tmp_path):
    """Screening (max_updates=6, mid-epoch) resumed with a larger max_updates == one long run."""
    data = synthetic_data()   # 32 rows / 8 = 4 updates per epoch
    full = make(recipe(max_updates=10))
    train_loop(full, data, tmp_path / 'full')
    part = make(recipe(max_updates=6))
    assert train_loop(part, data, tmp_path / 'part')['step'] == 6
    cont = make(recipe(max_updates=10), seed_model=123)   # different init, overwritten by resume
    assert train_loop(cont, data, tmp_path / 'part', resume=True)['step'] == 10
    assert torch.equal(_final_params(full), _final_params(cont))


def test_resume_refuses_changed_recipe(tmp_path):
    data = synthetic_data()
    train_loop(make(recipe(max_updates=2)), data, tmp_path)
    with pytest.raises(ValueError):
        train_loop(make(recipe(max_updates=4, lr=3e-4)), data, tmp_path, resume=True)


def test_resume_exact_with_same_recipe(tmp_path):
    data = synthetic_data()
    full = make(recipe(max_updates=10))
    train_loop(full, data, tmp_path / 'full')
    part = make(recipe(max_updates=10))
    info = train_loop(part, data, tmp_path / 'part', max_minutes=1e-9)   # stop after 1 update
    assert info['reason'] == 'time_budget' and info['step'] == 1
    for _ in range(12):
        res = make(recipe(max_updates=10), seed_model=99)
        info = train_loop(res, data, tmp_path / 'part', resume=True, max_minutes=1e-9)
        if info['step'] >= 10:
            break
    assert info['step'] == 10
    assert torch.equal(_final_params(full), _final_params(res))
    for d in full.emas:
        for k in full.emas[d]:
            assert torch.equal(full.emas[d][k], res.emas[d][k])
    assert sorted(p.name for p in (tmp_path / 'part' / 'snapshots').iterdir()) == [
        'u000003.pt', 'u000006.pt', 'u000010.pt']


def test_default_milestones_cover_screening_and_full_horizon():
    r = Recipe()
    assert r.milestones[:6] == (1998, 3996, 6660, 9990, 11655, 13320)
    assert r.milestones[-1] == r.epochs * 666 == 119880
    assert all(b - a == 13320 for a, b in zip(r.milestones[5:], r.milestones[6:]))
    assert set(r.ema_snapshot_steps) <= set(r.milestones)


def test_snapshots_keep_emas_only_at_ema_steps_and_periodic_checkpoints(tmp_path, monkeypatch):
    import w8.trainer as trainer_mod   # the module object train_loop was imported from
    saved = []
    real = trainer_mod._atomic_save

    def spy(obj, path):
        saved.append((path.name, obj['cursor']['step']))
        real(obj, path)
    monkeypatch.setattr(trainer_mod, '_atomic_save', spy)
    data = synthetic_data()
    tr = make(recipe(max_updates=7, milestones=(3, 6), ema_snapshot_steps=(6,)))
    train_loop(tr, data, tmp_path, checkpoint_every=2)
    snaps = {p.name: torch.load(p, map_location='cpu', weights_only=True)
             for p in (tmp_path / 'snapshots').iterdir()}
    assert sorted(snaps) == ['u000003.pt', 'u000006.pt', 'u000007.pt']
    assert snaps['u000003.pt']['ema_state_dicts'] == {} and snaps['u000007.pt']['ema_state_dicts'] == {}
    assert set(snaps['u000006.pt']['ema_state_dicts']) == {'0.999', '0.9999'}
    ck_steps = [s for n, s in saved if n == 'checkpoint_last.pt']
    assert ck_steps == [2, 3, 4, 6, 7]   # periodic (2, 4), milestones (3, 6), final (7)
    ck = torch.load(tmp_path / 'checkpoint_last.pt', map_location='cpu', weights_only=True)
    assert set(ck['ema_state_dicts']) == {'0.999', '0.9999'}   # checkpoints always keep EMAs


def test_fresh_start_refuses_existing_checkpoint(tmp_path):
    data = synthetic_data()
    train_loop(make(recipe(max_updates=2)), data, tmp_path)
    with pytest.raises(FileExistsError):
        train_loop(make(recipe(max_updates=2)), data, tmp_path)


def test_scheduler_steps_per_epoch_and_ema(tmp_path):
    data = synthetic_data()
    tr = make(recipe(max_updates=4))
    train_loop(tr, data, tmp_path)
    assert tr.cursor['epoch'] == 1 and tr.cursor['batch'] == 0
    assert tr.scheduler.last_epoch == 1
    for d, ema in tr.emas.items():
        assert not all(torch.equal(ema[k], v) for k, v in tr.model.state_dict().items())


def test_cfm_sample_shapes_and_inpaint():
    torch.manual_seed(0)
    m = TinyModel().eval()
    parts = torch.rand(16, 3)
    start = torch.tensor([0.2, 0.3])
    g = torch.Generator().manual_seed(1)
    x = formulations.sample('cfm', m, parts, n=4, steps=4, cfg=2.0, start=start, generator=g)
    assert x.shape == (4, 25, 2)
    assert torch.allclose(x[:, 0], start.expand(4, 2))
    g = torch.Generator().manual_seed(1)
    y = formulations.sample('cfm', m, parts, n=4, steps=4, cfg=2.0, start=start, generator=g)
    assert torch.equal(x, y)


def test_streams_give_reproducible_batches():
    data = synthetic_data()
    r = recipe()
    a = w8data.make_batch(data, torch.arange(8), w8data.make_streams(3, 'cpu'), r)
    b = w8data.make_batch(data, torch.arange(8), w8data.make_streams(3, 'cpu'), r)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    assert float(a[0].min()) >= 0 and float(a[0].max()) <= 1


@pytest.mark.skipif(not w8data.DEFAULT_DB.exists(), reason='LM database not available')
def test_lm_split_loads_read_only():
    before = w8data.DEFAULT_DB.stat().st_mtime_ns
    split = w8data.load_split(split='train', limit=6, grid_res=32)
    assert split.targets.shape == (6, 25, 2) and split.grids.shape[1:] == (32, 32)
    assert split.grids.max() == pytest.approx(1.0)
    assert w8data.DEFAULT_DB.stat().st_mtime_ns == before


def test_atomic_save_retries_transient_windows_lock(tmp_path, monkeypatch):
    """A file briefly locked by another process (WinError 32) must not kill a run."""
    from w8 import trainer as tr
    real_replace = tr.os.replace
    calls = {'n': 0}

    def flaky_replace(src, dst):
        calls['n'] += 1
        if calls['n'] <= 2:
            raise PermissionError(32, 'file in use by another process')
        return real_replace(src, dst)

    monkeypatch.setattr(tr.os, 'replace', flaky_replace)
    monkeypatch.setattr(tr, 'REPLACE_BASE_DELAY', 0.0)
    target = tmp_path / 'ck.pt'
    tr._atomic_save({'a': torch.arange(3)}, target)
    assert calls['n'] == 3
    assert torch.equal(torch.load(target, weights_only=True)['a'], torch.arange(3))
    assert not list(tmp_path.glob('*.tmp'))


def test_atomic_save_gives_up_and_cleans_tmp(tmp_path, monkeypatch):
    from w8 import trainer as tr

    def locked(src, dst):
        raise PermissionError(32, 'file in use by another process')

    monkeypatch.setattr(tr.os, 'replace', locked)
    monkeypatch.setattr(tr, 'REPLACE_BASE_DELAY', 0.0)
    with pytest.raises(PermissionError):
        tr._atomic_save({'a': torch.zeros(1)}, tmp_path / 'ck.pt')
    assert not (tmp_path / 'ck.pt').exists()
    assert not list(tmp_path.glob('*.tmp'))
