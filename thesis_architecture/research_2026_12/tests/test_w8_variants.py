"""W8 single-axis conditioning, training and sampler invariants."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12.w8 import candidates, data, formulations, train_w8, variants
from research_2026_12.w8.trainer import build_ergodic, W8Trainer


@pytest.mark.parametrize('name', candidates.VARIANTS)
def test_one_update_and_sample(name):
    with pytest.raises(ValueError):
        candidates.resolve(name)
    args = train_w8.parse_args(['--candidate', name, '--reference', 'BB7', '--smoke',
                                '--mini_batch', '4', '--device', 'cpu'])
    r = train_w8.make_recipe(args)
    model = candidates.build_model(name, 'cpu', seed=9, reference='BB7')
    streams = data.make_streams(4, 'cpu')
    dataset = (torch.rand(4, 25, 2), torch.arange(4), torch.rand(4, 64, 64))
    tr = W8Trainer(model, r, streams, build_ergodic(r, 'cpu'))
    info = {}
    x, p = data.make_batch(dataset, torch.arange(4), streams, r, info)
    if name == 'TR1':
        assert all(1 <= row[1] <= 8 for row in info['augmentation'])
        assert x.min() >= 0 and x.max() <= 1 and p.min() >= 0 and p.max() <= 1
    metrics = tr.update(x, p, False)
    assert math.isfinite(metrics['loss']) and metrics['grad_norm'] > 0
    model.eval()
    y = formulations.sample(r.formulation, model, p[:1], n=2, start=x[0, 0], steps=2)
    assert y.shape == (2, 25, 2) and torch.equal(y[:, 0], x[0, 0].expand(2, 2))
    if name == 'GF3':
        torch.testing.assert_close(y[0], y[1])
    if name == 'GF4':
        assert not torch.equal(y[0], y[1])


def _tr1_case(edge_value, **extra):
    """Central trajectory, a 2x2 heavy blob in the centre and one boundary pixel at x = 0."""
    from research_2026_12.w8.trainer import Recipe
    grid = torch.zeros(1, 64, 64)
    grid[0, 31:33, 31:33] = 1.0
    grid[0, 32, 0] = edge_value
    traj = 0.4 + 0.2 * torch.rand(1, 25, 2, generator=torch.Generator().manual_seed(3))
    r = Recipe(extra={'training': 'reject', **extra}, n_particles=64, rot_range=0.0,
               scale_range=(1.2, 1.2), trans_range=0.0, noise_std=0.0)
    return (traj, torch.zeros(1, dtype=torch.long), grid), r


def test_tr1_ignores_negligible_mass_boundary_particles():
    # Review #48 G5: a fixed 1.2x scale pushes the boundary pixel's particles outside the domain.
    dataset, r = _tr1_case(1e-4)
    info = {}
    x, p = data.make_batch(dataset, torch.tensor([0]), data.make_streams(5, 'cpu'), r, info)
    assert info['augmentation'] == [[0, 1, 0]]          # accepted on the first try, no fallback
    assert info['augmentation_light_clamped'] > 0      # the light particle left and was clamped
    torch.testing.assert_close(x - x.mean(1, keepdim=True),
                               1.2 * (dataset[0] - dataset[0].mean(1, keepdim=True)))
    assert p[..., :2].min() >= 0 and p[..., :2].max() <= 1 and x.min() >= 0 and x.max() <= 1
    # The same pixel with non-negligible mass still vetoes every proposal -> identity fallback.
    dataset, r = _tr1_case(1.0)
    info = {}
    x, _ = data.make_batch(dataset, torch.tensor([0]), data.make_streams(5, 'cpu'), r, info)
    assert info['augmentation'] == [[0, 8, 1]]
    torch.testing.assert_close(x, dataset[0])


@pytest.mark.parametrize("success", [7, 8])
def test_tr1_late_proposals(monkeypatch, success):
    dataset, recipe = _tr1_case(1.)
    recipe.scale_range, recipe.rot_range, recipe.trans_range = (.75, 1.25), 20., .08
    calls = []

    def propose(x, particles, **kw):
        calls.append((kw["scale_range"], kw["rot_range"], kw["trans_range"]))
        assert not kw["clamp"]
        # Only the last proposal fits after translating the entire cloud.
        cloud = particles.clone()
        cloud[..., :2] = .5
        cloud[:, 0, 0] = -.04 if len(calls) == success else -.12
        return x, cloud

    monkeypatch.setattr(data, "augment_batch", propose)
    info = {}
    x, p = data.make_batch(dataset, torch.tensor([0]), data.make_streams(5, "cpu"), recipe, info)
    assert calls[:6] == [((.75, 1.25), 20., .08)] * 6
    assert calls[6:] == [((.75, .8), 5., 0.)] * (success - 6)
    assert info["augmentation"] == [[0, success, 0]]
    shift = p[:, 1:2, :2] - .5
    assert .04 <= shift[0, 0, 0] <= .08
    torch.testing.assert_close(x, dataset[0] + shift)
    torch.testing.assert_close(p[:, 0, 0], shift[:, 0, 0] - .04)


def test_tr1_shift_preserves_geometry_and_respects_limits():
    points = torch.tensor([[[-.04, .2], [.91, 1.03], [1.4, .4]],
                           [[-.12, .2], [.71, .8], [.5, .5]]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    out = data._bounded_shift(points, mask, .08, torch.Generator().manual_seed(7))
    diff = out - points
    torch.testing.assert_close(diff, diff[:, :1].expand_as(diff))
    assert diff.abs().max() <= .08
    assert ((out[0, :2] >= 0) & (out[0, :2] <= 1)).all()
    torch.testing.assert_close(out[1], points[1])  # insufficient translation budget


def test_tr1_and_tr3b_guards():
    dataset, r = _tr1_case(1e-4)
    r.p_flip = 0.2
    with pytest.raises(ValueError, match='p_flip'):
        data.make_batch(dataset, torch.tensor([0]), data.make_streams(5, 'cpu'), r)
    dataset, r = _tr1_case(1e-4, encoder='patch')
    with pytest.raises(ValueError, match='dense'):
        data.make_batch(dataset, torch.tensor([0]), data.make_streams(5, 'cpu'), r)
    from research_2026_12.w8.trainer import Recipe
    with pytest.raises(ValueError, match='uniform'):
        build_ergodic(Recipe(extra={'training': 'arclength'}, sample_mode='importance'), 'cpu')


def test_spectral_axes_and_flip():
    grid = torch.zeros(1, 64, 64)
    grid[0, 0, -1] = 1
    basis = variants.Cosines(2)
    torch.testing.assert_close(basis(grid), torch.tensor([[1., 1., -1., -1.]]))
    x = torch.rand(1, 25, 2)
    _, packed = data.augment_batch(x, torch.rand(1, 8, 3), p_flip=1., rot_range=0.,
                                   scale_range=(1., 1.), trans_range=0., noise_std=0., grids=grid)
    torch.testing.assert_close(variants.unpack(packed)[1], grid.flip(-1), atol=1e-5, rtol=0)


class Oracle(torch.nn.Module):
    start_inpaint = True
    formulation = 'diffusion'

    def __init__(self, x0, x1):
        super().__init__()
        self.x0 = torch.nn.Parameter(x0)
        self.x1 = x1

    def forward(self, x, t, particles, **kw):
        angle = t[:, None, None] * math.pi/2
        n = len(t) // len(self.x0)
        return angle.cos()*self.x1.repeat(n, 1, 1) - angle.sin()*self.x0.repeat(n, 1, 1), None


def test_ddim_rotation_and_target():
    x0, x1 = torch.randn(2, 25, 2), torch.rand(2, 25, 2)
    p = torch.rand(2, 8, 3)
    model = Oracle(x0, x1)
    draws = formulations.cfm_draws(x1)
    draws['x0'] = x0
    loss, _ = formulations.loss('diffusion', model, x1, p, draws=draws)
    assert loss.item() < 1e-10
    for steps in (1, 2, 16):
        out = formulations.sample('diffusion', model, p, n=2, x0=x0, start=x1[:, 0], steps=steps)
        torch.testing.assert_close(out, x1, atol=1e-6, rtol=1e-5)


def test_shortcut_grid():
    d = formulations.shortcut_draws(torch.rand(256, 25, 2))
    assert (d['step'] > 1/16).sum() == 64
    assert (d['t'] + d['step'] <= 1).all()
    assert (d['t'] % d['step'] == 0).all()


def test_hybrid_null_does_not_leak():
    model = candidates.build_model('CE3', 'cpu', seed=9, reference='BB3')
    with torch.no_grad():
        model.base.final_layer.linear.weight.normal_()
        model.base.final_layer.adaLN_modulation[-1].weight.normal_()
        p = variants.pack(torch.rand(2, 8, 3), torch.rand(2, 64, 64))
        x = torch.rand(1, 25, 2).expand(2, -1, -1)
        def run(drop):
            return model(x, torch.ones(2), p, torch.full((2,), drop), x[:, 0])[0]
        a, b = run(True)
        torch.testing.assert_close(a, b)
        a, b = run(False)
        assert not torch.allclose(a, b)


def test_family_acceptance_replayed_step(tmp_path):
    import json
    log = tmp_path / 'log.jsonl'
    rows = [dict(step=1, augmentation=[[0, 1, 0]]),
            dict(step=1, augmentation=[[0, 8, 1], [1, 2, 0]]),
            dict(step=2, augmentation=[[0, 1, 0], [2, 1, 0]])]
    log.write_text(''.join(json.dumps(row) + chr(10) for row in rows), encoding='utf-8')
    counts = train_w8.augmentation_summary(log, {0: 'rand_gmm_3#unk0@s1', 1: 'flat_blur_10', 2: 'A'})
    assert counts['gmm']['acceptance'] == pytest.approx(1/9)
    assert counts['gmm']['success_within_eight'] == .5
    assert counts['flat']['acceptance'] == .5
    assert counts['glyph']['samples'] == 1


def test_gf5_never_uses_teacher_after_start():
    model = candidates.build_model('GF5', 'cpu', seed=5, reference='BB7')
    recipe = train_w8.make_recipe(train_w8.parse_args(
        ['--candidate', 'GF5', '--reference', 'BB7', '--smoke', '--device', 'cpu']))
    x = torch.rand(3, 25, 2)
    particles = torch.rand(3, 16, 3)
    draws = formulations.cfm_draws(x)
    aux = build_ergodic(recipe, 'cpu')
    with torch.no_grad():
        def measure():
            return formulations.loss('selfsup', model, x, particles, draws=draws, ergodic=aux)[0]
        before = measure()
        x[:, 1:] += 10
        assert torch.equal(before, measure())


def test_ce1_permutation_equivariance():
    enc = candidates.build_model('CE1', 'cpu', seed=2, reference='BB7').particle_tokenizer
    # Exercise nonconstant attention after the zero-initialized first update.
    with torch.no_grad():
        for block in [*enc.blocks, enc.pool]:
            block.attn.proj.weight.normal_(std=0.01)
    p = torch.rand(2, 23, 3)
    with torch.no_grad():
        torch.testing.assert_close(enc(p.flip(1)), enc(p).flip(1), atol=1e-5, rtol=1e-5)


def test_tr2_conditional_weighting():
    class Ramp:
        weight = 1

        def __call__(self, x, p, t):
            return (t.square() * p[:, 0, 0]).mean()

    x = torch.rand(4, 25, 2)
    p = torch.rand(4, 8, 3)
    model = candidates.build_model('TR2', 'cpu', seed=2, reference='BB7')
    dr = formulations.cfm_draws(x)
    dr['keep_weight'] = torch.tensor([2., 0., 0., 2.])
    dr['drop'] = dr['keep_weight'] == 0
    _, parts = formulations.cfm_loss(model, x, p, draws=dr, ergodic=Ramp())
    torch.testing.assert_close(parts['erg'], (dr['t'].square()*p[:, 0, 0])[[0, 3]].mean())


def test_arc_loss_masses():
    from research_2026_12.w8.trainer import ArcLoss

    class Probe:
        weight = t_power = 1

        @staticmethod
        def render(cp):
            return cp

        @staticmethod
        def _sinkhorn(a, x, b, y):
            torch.testing.assert_close(a, torch.tensor([[.125, .5, .375]]))
            torch.testing.assert_close(b, torch.tensor([[.25, .75]]))
            return x.new_ones(1)

    cp = torch.tensor([[[0., 0.], [.25, 0.], [1., 0.]]])
    p = torch.tensor([[[0., 0., .1], [1., 0., .3]]])
    assert ArcLoss(Probe())(cp, p, torch.ones(1)) == 1


@pytest.mark.parametrize('name', ['BB6', 'BB7', 'CE1'])
def test_new_encoder_projections_are_zero(name):
    model = candidates.build_model(name, 'cpu', seed=9, reference='BB7' if name == 'CE1' else None)
    if name == 'BB6':
        layers = model.encoder
    elif name == 'BB7':
        layers = [model.pool]
    else:
        enc = model.particle_tokenizer
        layers = [*enc.blocks, enc.pool]
    for layer in layers:
        assert not layer.attn.proj.weight.count_nonzero()
        assert not layer.attn.proj.bias.count_nonzero()


@pytest.mark.parametrize('name', ['CE2', 'CE3', 'GF2', 'GF4'])
def test_non_mlp_reference_contract(name):
    model = candidates.build_model(name, 'cpu', seed=9, reference='BB2').eval()
    p = torch.rand(1, 16, 3)
    if name.startswith('CE'):
        p = variants.pack(p, torch.rand(64, 64))
    start = torch.tensor([.1, .2])
    sample = formulations.sample(model.formulation, model, p, n=2, steps=2, start=start)
    assert sample.shape == (2, 25, 2)
    torch.testing.assert_close(sample[:, 0], start.expand(2, 2))
