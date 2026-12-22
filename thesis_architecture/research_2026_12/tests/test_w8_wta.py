"""GF4 heads on the hidden features of the backbone (#52, review #48 G1)."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_2026_12.w8 import candidates, formulations, variants

NXI, ND = 25, 2
# One reference per output-layer type: DiT final_layer (also BB4-BB6, BB8), unet2 head,
# residual-MLP flat out_proj, old U-Net flow_head.
SLOTS = {'BB3': 'token', 'BB2': 'token', 'BB7': 'flat', 'BB1': 'token'}


def _build(reference, seed=0):
    torch.set_num_threads(1)
    return candidates.build_model('GF4', 'cpu', seed=seed, reference=reference)


@pytest.mark.parametrize('reference', [f'BB{i}' for i in range(9)])
def test_paired_head_layout(reference):
    model = _build(reference).eval()
    head = variants.wta_head(model)
    assert head.layout == ('flat' if reference == 'BB7' else 'token')
    source = torch.randn(16, NXI, ND, generator=torch.Generator().manual_seed(1000))
    order = source[0].flatten()[:16].argsort()
    cloud = torch.rand(256, 3)
    start = torch.tensor([0.3, 0.4])
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.copy_(torch.arange(16 * head.out))
        pool = formulations.sample('wta', model, cloud, n=16, start=start, x0=source)
    expected = torch.arange(16 * head.out).float().view(16, -1, ND)[order]
    torch.testing.assert_close(pool[:, 1:], expected.expand(-1, NXI, -1)[:, 1:])
    torch.testing.assert_close(pool[:, 0], start.expand(16, -1))
    assert head.hypotheses is None


def _perturb(model, std=0.05, seed=1):
    """Leave the zero-init regime so the hidden features depend on the condition."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * std)


def _conditions(n, seed=2):
    g = torch.Generator().manual_seed(seed)
    clouds = torch.rand(n, 64, 3, generator=g)
    starts = torch.rand(n, ND, generator=g)
    x = torch.zeros(n, NXI, ND)
    x[:, 0] = starts
    return x, clouds, starts


@pytest.mark.parametrize('reference', sorted(SLOTS))
def test_head_replaces_output_layer(reference):
    model = _build(reference).eval()
    head = variants.wta_head(model)
    assert head.layout == SLOTS[reference]
    assert not hasattr(model, 'heads')
    x, clouds, starts = _conditions(3)
    with torch.no_grad():
        out, _ = model(x, torch.zeros(3), clouds, start=starts)
    hyp = variants.wta_hypotheses(model)
    assert out.shape == (3, NXI, ND) and hyp.shape == (3, 16, NXI, ND)
    torch.testing.assert_close(out, hyp[:, 0])
    # Distinct heads at initialization (the old zero-init layer made all heads equal).
    assert (hyp[:, 1:] - hyp[:, :1]).abs().amax() > 1e-3
    with pytest.raises(RuntimeError):
        variants.wta_hypotheses(model)


@pytest.mark.parametrize('reference', ['BB3', 'BB7'])
def test_hypotheses_not_affine_in_a_common_50d_code(reference):
    """G1: with heads on the 50-d output, all 16 hypotheses are affine maps of one 50-d code, so
    the centered stack over conditions has rank <= 50. Heads on hidden features exceed that."""
    model = _build(reference).eval()
    _perturb(model)
    x, clouds, starts = _conditions(96)
    with torch.no_grad():
        out, _ = model(x, torch.zeros(96), clouds, start=starts)
        hyp = variants.wta_hypotheses(model).flatten(1).double()
        legacy = nn.Linear(NXI * ND, 16 * NXI * ND)(out.flatten(1)).double()
    rank = lambda m: int(torch.linalg.matrix_rank(m - m.mean(0), rtol=1e-6))
    assert rank(legacy) <= NXI * ND
    assert rank(hyp) > NXI * ND + 10


def test_heads_are_independent():
    model = _build('BB3').eval()
    _perturb(model)
    x, clouds, starts = _conditions(4)
    head = variants.wta_head(model)
    with torch.no_grad():
        model(x, torch.zeros(4), clouds, start=starts)
        before = variants.wta_hypotheses(model)
        head.linear.weight[5 * ND:6 * ND].add_(0.5)
        model(x, torch.zeros(4), clouds, start=starts)
        after = variants.wta_hypotheses(model)
    changed = (after - before).abs().flatten(2).amax(-1).amax(0)
    assert changed[5] > 1e-2
    assert torch.all(changed[torch.arange(16) != 5] == 0)


def test_wta_loss_trains_hidden_heads():
    model = _build('BB3').train()
    g = torch.Generator().manual_seed(3)
    x1 = torch.rand(4, NXI, ND, generator=g)
    clouds = torch.rand(4, 64, 3, generator=g)
    loss, parts = formulations.loss('wta', model, x1, clouds,
                                    streams={'source': torch.Generator().manual_seed(4)})
    loss.backward()
    head = variants.wta_head(model)
    assert torch.isfinite(loss) and 'wta' in parts
    assert head.linear.weight.grad.abs().sum() > 0
    # The backbone receives gradient through the heads (cross-attention output is zero-init, so
    # check the final adaLN modulation, which multiplies the head input).
    assert model.final_layer.adaLN_modulation[-1].weight.grad.abs().sum() > 0


def test_sampler_returns_random_head_for_n1():
    model = _build('BB3').eval()
    cloud = torch.rand(64, 3)
    start = torch.tensor([0.2, 0.7])
    pool = formulations.sample('wta', model, cloud, n=16, start=start,
                               generator=torch.Generator().manual_seed(7))
    single = [formulations.sample('wta', model, cloud, n=1, start=start,
                                  generator=torch.Generator().manual_seed(s)) for s in range(6)]
    assert pool.shape == (16, NXI, ND)
    torch.testing.assert_close(pool[:, 0], start.expand(16, -1))
    assert len({tuple(s[0, 1].tolist()) for s in single}) > 1
