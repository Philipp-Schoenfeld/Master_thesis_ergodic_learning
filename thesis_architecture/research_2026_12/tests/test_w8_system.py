"""Regression tests for the GF4 sampler and unsupported system combinations."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12.w8 import candidates, formulations, variants


def test_head_order():
    model = candidates.build_model('GF4', 'cpu', seed=9, reference='BB7').eval()
    cloud = torch.rand(256, 3)
    start = torch.tensor([0.3, 0.4])

    def draw(n, seed=None, source=None):
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        return formulations.sample('wta', model, cloud, n=n, start=start,
                                   generator=generator, x0=source)

    with pytest.raises(ValueError, match='shared start'):
        formulations.sample('wta', model, cloud)
    # Identify hypotheses by index: zero the head weights and give head k the constant bias k.
    with torch.no_grad():
        variants.wta_head(model).linear.weight.zero_()
        variants.wta_head(model).linear.bias.copy_(torch.arange(16).repeat_interleave(50))
    pool = draw(16, 5)
    assert sorted(pool[:, 1, 0].tolist()) == list(range(16))
    torch.testing.assert_close(draw(1, 5), pool[:1])
    assert not torch.equal(draw(1, 5), draw(1, 6))
    source = torch.randn(16, 25, 2)
    torch.testing.assert_close(draw(1, source=source[:1]), draw(16, source=source)[:1])
    assert pool[0, 1, 0] == torch.randperm(16, generator=torch.Generator().manual_seed(5))[0]


def test_system_guards():
    for spec in (dict(formulation='shortcut', encoder='isab'),
                 dict(formulation='shortcut', encoder='hybrid'),
                 dict(formulation='wta', encoder='patch'),
                 dict(formulation='diffusion', encoder='particle_tokens', training='conditional')):
        with pytest.raises(ValueError, match='require'):
            variants.adapt(None, spec, 384, 25, 2)
    with pytest.raises(ValueError, match='TR2'):
        formulations.variant_loss(None, None, None, draws={'keep_weight': 1})
