"""Tests for the W8 downstream planner adapter (w8_planner.py) on the CPU."""
import json
import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from research_2026_12.w8 import candidates as cands  # noqa: E402
from research_2026_12.w8 import eval_w8, formulations, variants  # noqa: E402
from research_2026_12.w8.trainer import Recipe  # noqa: E402
from research_2026_12 import w8_planner  # noqa: E402


def _fake_run(tmp_path: pathlib.Path, candidate: str = 'BB2', reference: str | None = None) -> pathlib.Path:
    run = tmp_path / f'{candidate}-fake'
    (run / 'snapshots').mkdir(parents=True)
    extra = {}
    if reference is not None:
        extra['reference'] = reference
    spec = cands.resolve(candidate, reference)
    if 'encoder' in spec:
        extra['encoder'] = spec['encoder']
    recipe = Recipe(seed=3, extra=extra).to_json()
    (run / 'manifest.json').write_text(json.dumps(dict(
        fingerprint='f' * 64, identity=dict(config=dict(candidate=candidate, recipe=recipe)))), 'utf-8')
    model = cands.build_model(candidate, 'cpu', seed=3, reference=reference)
    with torch.no_grad():                     # non-trivial output layers (zero-init would give 0)
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    sd = model.state_dict()
    torch.save(dict(kind='snapshot', recipe=recipe, cursor=dict(step=6), model_state_dict=sd,
                    ema_state_dicts={'0.999': sd, '0.9999': sd}), run / 'snapshots' / 'u000006.pt')
    return run / 'snapshots' / 'u000006.pt'


def test_plan_matches_screening_sampler_and_basis(tmp_path):
    snap = _fake_run(tmp_path)
    planner = w8_planner.W8Planner(snap, weights='ema0.9999')
    assert planner.start_cond and planner.step == 6 and planner.nxi == 25
    model, _ = eval_w8.load_weights('BB2', Recipe(seed=3).to_json(), snap, 'ema0.9999', 'cpu')
    parts, start = torch.rand(64, 3), torch.tensor([0.3, 0.4])
    x0 = torch.randn(4, 25, 2)
    ref = formulations.sample(model.formulation, model, parts, n=4, steps=eval_w8.STEPS,
                              cfg=eval_w8.CFG, start=start, x0=x0)
    cps = planner.plan(parts, n_candidates=4, start=start, x0=x0.clone())
    assert torch.equal(cps, ref)                          # same sampler, same weights, no overwrite
    basis = torch.as_tensor(eval_w8.sa.bspline_basis(25, 128, 5)).float()
    assert torch.allclose(planner.B, basis, atol=1e-6)    # registry basis == stage A basis
    curves = planner.render(cps)
    assert curves.shape == (4, 128, 2)
    assert torch.allclose(curves, torch.einsum('ti,kid->ktd', basis, cps), atol=1e-5)
    assert planner.last_wallclock > 0


def test_global_rng_and_generator_reproducible(tmp_path):
    planner = w8_planner.W8Planner(_fake_run(tmp_path))
    parts, start = torch.rand(64, 3), torch.tensor([0.5, 0.5])
    torch.manual_seed(7)
    a = planner.plan(parts, n_candidates=3, start=start)
    torch.manual_seed(7)
    b = planner.plan(parts, n_candidates=3, start=start)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    c = planner.plan(parts, n_candidates=3, start=start, generator=g1)
    d = planner.plan(parts, n_candidates=3, start=start, generator=g2)
    assert torch.equal(a, b) and torch.equal(c, d)


def test_guards_and_mission_probe(tmp_path):
    snap = _fake_run(tmp_path)
    planner = w8_planner.W8Planner(snap)
    parts, start = torch.rand(64, 3), torch.tensor([0.2, 0.7])
    with pytest.raises(NotImplementedError):
        planner.plan(parts, n_candidates=2, start=start, obstacle=object(), obstacle_weight=20.0)
    with pytest.raises(ValueError):
        planner.plan(parts, n_candidates=2)
    with pytest.raises(ValueError):
        w8_planner.W8Planner(snap, weights='ema0.5')
    # The RQ1 runner wraps planners in StartErrorProbe and sets cfg_weight (run_mission).
    from research_2026_12.run_blind_missions import StartErrorProbe
    probe = StartErrorProbe(planner)
    probe.cfg_weight = 2.0
    curves = probe.render(probe.plan(parts, n_candidates=2, start=start))
    assert curves.shape == (2, 128, 2) and len(probe.errors) == 1
    assert np.asarray(probe.errors[0]).shape == (2,)
    ident = w8_planner.snapshot_identity(snap, 'raw')
    assert ident['candidate'] == 'BB2' and ident['run_fingerprint'] == 'f' * 64
    assert len(ident['snapshot_sha256']) == 64


@pytest.mark.parametrize('cand', ['CE2', 'CE3', 'CE4'])
def test_dense_encoders_require_and_pack_phi(tmp_path, cand):
    snap = _fake_run(tmp_path, candidate=cand, reference='BB2')
    planner = w8_planner.W8Planner(snap, weights='raw')
    assert planner.wants_density
    parts = torch.rand(256, 3)
    phi = np.ones((64, 64), dtype=np.float32)
    start = torch.tensor([0.3, 0.6])
    x0 = torch.randn(2, 25, 2)
    with pytest.raises(ValueError, match='density grid'):
        planner.plan(parts, n_candidates=2, start=start, x0=x0)
    cps = planner.plan(parts, n_candidates=2, start=start, x0=x0.clone(), phi=phi)
    packed = variants.pack(parts, phi)
    ref = formulations.sample(planner.formulation, planner.model, packed, n=2, steps=eval_w8.STEPS,
                              cfg=eval_w8.CFG, start=start, x0=x0.clone())
    assert torch.equal(cps, ref)
    # Pre-packed inputs (e.g. from eval_w8) also pass without phi.
    cps_pre = planner.plan(packed, n_candidates=2, start=start, x0=x0.clone())
    assert torch.equal(cps_pre, ref)


@pytest.mark.parametrize('cand', ['GF3', 'GF4', 'GF5'])
def test_direct_formulations_report_one_step(tmp_path, cand):
    snap = _fake_run(tmp_path, candidate=cand, reference='BB2')
    planner = w8_planner.W8Planner(snap, weights='raw')
    assert planner.steps == 1 and not planner.wants_density
    parts = torch.rand(64, 3)
    start = torch.tensor([0.4, 0.5])
    x0 = torch.randn(3, 25, 2)
    cps = planner.plan(parts, n_candidates=3, start=start, x0=x0.clone())
    ref = formulations.sample(planner.formulation, planner.model, parts, n=3, steps=1,
                              cfg=eval_w8.CFG, start=start, x0=x0.clone())
    assert torch.equal(cps, ref)
