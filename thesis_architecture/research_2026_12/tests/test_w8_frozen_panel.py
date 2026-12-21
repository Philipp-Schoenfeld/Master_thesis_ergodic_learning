"""Tests for the frozen-checkpoint comparison panels (w8_frozen_panel) and their use in w8_confirm."""
import csv
import json

import numpy as np
import pytest
import torch

from research_2026_12 import w8_confirm as c
from research_2026_12 import w8_frozen_panel as fp
from research_2026_12.w8 import eval_w8 as ev
from research_2026_12.w8 import formulations


class FakeSelfsup(torch.nn.Module):
    """Same call contract as SelfSupervisedParticleGenerator.forward(z, particles)."""
    start_cond = False

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, z, particles):
        assert z.shape[0] == particles.shape[0]
        return 0.5 + self.w * z + 0.0 * particles[:, :1, :2].mean()


def _target():
    shapes = ev.load_shapes('CONF25', 1)
    return ev.prepare_targets(shapes, torch.device('cpu'))[0]


def test_selfsup_projection_and_noise_pairing():
    arm = fp.FrozenArm('selfsup', FakeSelfsup())
    assert arm.start_mode == 'projected_cp0_start_ignored'
    target = _target()
    parts, start, x0 = target[5], torch.as_tensor(target[6]), target[7]
    cps = formulations.sample(fp.FORMULATION, arm, parts, n=16, steps=16, cfg=2.0, start=start, x0=x0)
    torch.testing.assert_close(cps[:, 0], start.expand(16, 2))
    torch.testing.assert_close(cps[:, 1:], 0.5 + 0.1 * x0[:, 1:])     # same 16 noise tensors
    diag = fp.diagnostics(arm, target)
    expected = float((0.5 + 0.1 * x0[:, 0] - start).abs().max())
    assert diag['sampler_max_diff'] == 0.0
    assert diag['start_err_untouched'] == pytest.approx(expected, abs=1e-6)
    net = FakeSelfsup()
    net.start_cond = True
    with pytest.raises(ValueError, match='start-conditioned'):
        fp.FrozenArm('selfsup', net)


def test_evaluate_shape_runs_harness_metrics():
    arm = fp.FrozenArm('selfsup', FakeSelfsup())
    basis = ev.sa.bspline_basis(25, 128, 5)
    row = ev.evaluate_shape(arm, _target(), basis, torch.as_tensor(basis), torch.device('cpu'),
                            'full', dict(steps=16, refine=3, early=2))
    assert row['start_err_max'] == 0.0
    assert row['final_iters'] == 3 and row['early_iters'] == 2
    # column names are fixed (it25/it200); the budgets are recorded in early_iters/final_iters
    assert all(np.isfinite(row[k]) and row[k] > 0 for k in c.METRICS)


def test_dit630_stageA_sampler_matches_harness_sampler():
    from model_registry import CHECKPOINTS_2D
    if not CHECKPOINTS_2D['dit630'].exists():
        pytest.skip('dit630 checkpoint not available')
    arm, _ = fp.load_arm('dit630', 'cpu')
    assert arm.start_mode == 'inpaint_all_steps'
    target = _target()
    start = torch.as_tensor(target[6], dtype=torch.float32)
    a = arm(target[5], n=4, steps=4, cfg=2.0, start=start, x0=target[7][:4])
    b = formulations.cfm_sample(arm.net, target[5], n=4, steps=4, cfg=2.0, start=start, x0=target[7][:4])
    torch.testing.assert_close(a, b, atol=1e-4, rtol=0)


def _write_panel(folder, grids, smoke=False, drop=0):
    folder.mkdir(parents=True)
    cfg = dict(kind='w8_frozen_panel', grids=grids, shape_set='CONF25', n_cand=16, steps=16, cfg=2.0,
               pairing=fp.PAIRING, smoke=smoke)
    from research_2026_12.fingerprint import fingerprint_of
    cfg.update(protocol='full', iters=dict(steps=16, early=25, refine=200))
    identity = dict(config=cfg, checkpoints=dict.fromkeys(c.FROZEN, 'a'*64))
    (folder / 'manifest.json').write_text(json.dumps(dict(identity=identity,
        fingerprint=fingerprint_of(identity))), 'utf-8')
    rows = [dict(candidate=m, shape=t, shape_set='CONF25', early_iters=25, final_iters=200,
                 grid_sha256=grids[t], sample_steps=16, start_err_max=0, start_err_untouched=0,
                 sampler_max_diff=0, checkpoint_sha16='a'*16, snapshot_sha16='a'*16, **{k: 1.0 + i for i, k in enumerate(c.METRICS)})
            for m in c.FROZEN for t in sorted(grids)][drop:]
    with (folder / 'rows.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return folder / 'rows.csv'


def test_load_frozen_guards(tmp_path):
    grids = {f's{i:02d}': f'h{i}' for i in range(25)}
    frozen = c.load_frozen(_write_panel(tmp_path / 'ok', grids), grids)
    assert set(frozen) == set(c.FROZEN) and frozen['dit630'].shape == (25, len(c.METRICS))
    assert c.comparisons(dict(BB0=frozen['dit630'], BB1=frozen['old500']), frozen, n_boot=20)
    with pytest.raises(ValueError, match='manifest'):
        c.load_frozen(_write_panel(tmp_path / 'smoke', grids, smoke=True), grids)
    with pytest.raises(ValueError, match='manifest'):
        c.load_frozen(_write_panel(tmp_path / 'grid', grids), dict(grids, s00='other'))
    with pytest.raises(ValueError, match='incompatible frozen panel'):
        c.load_frozen(_write_panel(tmp_path / 'short', grids, drop=1), grids)


def test_resume_and_checkpoint_binding(tmp_path):
    grids = {f's{i:02d}': f'h{i}' for i in range(25)}
    path = _write_panel(tmp_path / 'resume', grids)
    identity = json.loads((path.parent / 'manifest.json').read_text())['identity']
    with path.open() as f:
        rows = list(csv.DictReader(f))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fp.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    assert len(fp._done(path, identity)) == 75
    data = path.read_bytes()
    path.write_bytes(data.replace(b'a'*16, b'b'*16, 1))
    with pytest.raises(ValueError):
        c.load_frozen(path, grids)
    with pytest.raises(ValueError):
        fp._done(path, identity)
    path.write_bytes(data[:-5])
    with pytest.raises(ValueError, match='unterminated'):
        fp._done(path, identity)
