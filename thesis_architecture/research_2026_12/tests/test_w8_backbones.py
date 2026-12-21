"""Tests for the W8.2 backbones BB4-BB8 (research_2026_12/w8/backbones_extra.py)."""
from __future__ import annotations

import pathlib
import sys

import pytest
import torch

ARCH = pathlib.Path(__file__).resolve().parents[2]
if str(ARCH) not in sys.path:
    sys.path.insert(0, str(ARCH))

from research_2026_12.w8 import backbones_extra as bx  # noqa: E402
from research_2026_12.w8 import candidates as cands  # noqa: E402
from research_2026_12.w8 import formulations  # noqa: E402

NEW = ['BB4', 'BB5', 'BB6', 'BB7', 'BB8']


def _inputs(b=3, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 25, 2, generator=g)
    return x, torch.rand(b, generator=g), torch.rand(b, n, 3, generator=g), g


def _perturb(model, seed=1, scale=0.05):
    """Give every parameter a nonzero random value (zero-init heads would hide wiring bugs)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return model


@pytest.mark.parametrize('name', NEW)
def test_new_backbones_zero_velocity_at_init_and_inpaint_flag(name):
    m = cands.build_model(name, 'cpu', seed=0).eval()
    assert m.start_inpaint
    x, t, parts, _ = _inputs()
    with torch.no_grad():
        v, lam = m(x, t, parts, start=x[:, 0])
    assert v.shape == (3, 25, 2) and lam is None
    assert v.abs().max().item() == 0.0


@pytest.mark.parametrize('name', NEW)
def test_null_token_removes_particle_dependence(name):
    """CFG contract: a dropped condition ignores the particles; a kept one depends on them."""
    m = _perturb(cands.build_model(name, 'cpu', seed=0)).eval()
    x, t, p1, g = _inputs()
    p2 = torch.rand(p1.shape, generator=g)
    drop = torch.ones(3, dtype=torch.bool)
    keep = torch.zeros(3, dtype=torch.bool)
    with torch.no_grad():
        a, _ = m(x, t, p1, cond_drop_mask=drop, start=x[:, 0])
        b, _ = m(x, t, p2, cond_drop_mask=drop, start=x[:, 0])
        c, _ = m(x, t, p1, cond_drop_mask=keep, start=x[:, 0])
        d, _ = m(x, t, p2, cond_drop_mask=keep, start=x[:, 0])
    assert torch.allclose(a, b, atol=1e-5)
    assert (c - d).abs().max().item() > 1e-4
    # The time and the start must also reach the output.
    with torch.no_grad():
        e, _ = m(x, t.flip(0) * 0.5, p1, cond_drop_mask=keep, start=x[:, 0])
        f, _ = m(x, t, p1, cond_drop_mask=keep, start=x[:, 0] + 0.3)
    assert (c - e).abs().max().item() > 1e-4 and (c - f).abs().max().item() > 1e-4


@pytest.mark.parametrize('name', NEW)
def test_batch_rows_are_independent(name):
    """No coupling across the batch (e.g. a wrong reshape in MM-DiT or the scan)."""
    m = _perturb(cands.build_model(name, 'cpu', seed=0)).eval()
    x, t, p, _ = _inputs(b=4)
    with torch.no_grad():
        full, _ = m(x, t, p, start=x[:, 0])
        single, _ = m(x[1:2], t[1:2], p[1:2], start=x[1:2, 0])
    assert torch.allclose(full[1:2], single, atol=1e-5)


def test_selective_scan_is_causal_and_mixer_is_bidirectional():
    torch.manual_seed(0)
    scan = bx.SelectiveScan(8, d_state=4)
    scan.reset_dt()
    u = torch.randn(2, 25, 8)
    u2 = u.clone()
    u2[:, -1] += 1.0
    with torch.no_grad():
        y, y2 = scan(u), scan(u2)
    assert torch.equal(y[:, :-1], y2[:, :-1])          # causal: the past ignores the last token
    assert (y[:, -1] - y2[:, -1]).abs().max() > 0
    mixer = bx.BiMambaMixer(8, d_state=4)
    mixer.fwd.reset_dt()
    mixer.bwd.reset_dt()
    with torch.no_grad():
        z, z2 = mixer(u), mixer(u2)
    assert (z[:, 0] - z2[:, 0]).abs().max() > 0         # backward scan carries token 24 to token 0


def test_selective_scan_matches_closed_form():
    """h_t = sum_s exp(A * sum_{r=s+1..t} dt_r) dt_s u_s B_s, y_t = C_t h_t + D u_t (review #47)."""
    torch.manual_seed(3)
    scan = bx.SelectiveScan(6, d_state=3)
    scan.reset_dt()
    with torch.no_grad():
        scan.dt_proj.bias.add_(2.0)            # larger dt, so the state part is not negligible
        u = torch.randn(2, 7, 6)
        y = scan(u)
        L = u.shape[1]
        uc = torch.nn.functional.silu(scan.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        dt, Bm, Cm = scan.x_proj(uc).split([scan.dt_rank, 3, 3], dim=-1)
        dt = torch.nn.functional.softplus(scan.dt_proj(dt))
        A = -torch.exp(scan.A_log)
        ref = torch.empty_like(y)
        for b in range(2):
            for t in range(L):
                h = torch.zeros(6, 3)
                for s in range(t + 1):
                    decay = torch.exp(A * dt[b, s + 1:t + 1].sum(0).unsqueeze(-1))
                    h += decay * (dt[b, s] * uc[b, s]).unsqueeze(-1) * Bm[b, s].unsqueeze(0)
                ref[b, t] = h @ Cm[b, t] + uc[b, t] * scan.D
    assert (y - uc * scan.D).abs().max() > 1e-2
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('name', ['BB4', 'BB6', 'BB7', 'BB8'])
def test_cross_attention_backbones_ignore_particle_multiplicity(name):
    """Cross-attention / PMA read the particle set as a distribution: duplicating every particle
    and changing the count of null tokens leave the velocity unchanged (review #47)."""
    m = _perturb(cands.build_model(name, 'cpu', seed=0)).eval()
    x, t, p, _ = _inputs(b=2, n=16)
    drop = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        a, _ = m(x, t, p, start=x[:, 0])
        b, _ = m(x, t, torch.cat([p, p], dim=1), start=x[:, 0])
        u16, _ = m(x, t, p, cond_drop_mask=drop, start=x[:, 0])
        u48, _ = m(x, t, torch.rand(2, 48, 3), cond_drop_mask=drop, start=x[:, 0])
    assert torch.allclose(a, b, atol=1e-4)
    assert torch.allclose(u16, u48, atol=1e-4)


def test_mmdit_depends_on_particle_count_usage_constraint():
    """Known property, not a bug (review #47): in MM-DiT joint attention the S particle tokens share
    one softmax with the 25 trajectory tokens, so the output (also the unconditional CFG branch)
    depends on S. BB5 is only valid at the training count (256, as in every runner)."""
    m = _perturb(cands.build_model('BB5', 'cpu', seed=0)).eval()
    x, t, p, _ = _inputs(b=2, n=16)
    drop = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        u16, _ = m(x, t, p, cond_drop_mask=drop, start=x[:, 0])
        u48, _ = m(x, t, torch.rand(2, 48, 3), cond_drop_mask=drop, start=x[:, 0])
    assert (u16 - u48).abs().max() > 1e-3


def test_perceiver_latents_do_not_grow_with_particle_count():
    m = cands.build_model('BB6', 'cpu', seed=0).eval()
    for n in (16, 300):
        tok = m.particle_tokenizer(torch.rand(2, n, 3))
        assert m.encode(tok).shape == (2, 32, cands.D_MODEL)


def test_resmlp_pool_is_attention_not_average():
    """Distinguish PMA from averaging even after per-token normalization."""
    torch.manual_seed(47)
    pool = bx.AttentionPool(16, 4, 2).eval()
    _perturb(pool)
    eye = torch.eye(16)
    pairs = torch.stack([eye[:2], -eye[:2]], dim=1)
    with torch.no_grad():
        means = pool.norm(pairs).mean(dim=1)
        torch.testing.assert_close(means[0], means[1], atol=1e-6, rtol=0)
        first, second = pool(pairs)
        assert (first - second).abs().max() > 1e-4
    tok = torch.randn(1, 10, 16)
    tok2 = torch.cat([tok, tok], dim=1)        # duplicating every token leaves a mean unchanged
    with torch.no_grad():
        a, b = pool(tok), pool(tok2)
    assert a.shape == (1, 32)
    assert torch.allclose(a, b, atol=1e-5)     # attention is also invariant to exact duplication
    tok3 = tok.clone()
    tok3[0, 0] += 3.0 * torch.randn(16, generator=torch.Generator().manual_seed(5))  # not a shift
    with torch.no_grad():
        assert (pool(tok3) - a).abs().max() > 1e-4


@pytest.mark.parametrize('name', NEW)
def test_cfm_overfits_a_tiny_batch(name):
    """Gradients reach the whole network through the zero-initialized heads: the CFM loss on a
    fixed tiny batch with fixed draws drops clearly within 60 Adam steps."""
    # Use the same small CPU batch as the successful 100-update smoke. Keep the
    # GPU free for experiment chains and avoid the Windows batch-8 backward crash.
    device = 'cpu'
    torch.manual_seed(0)
    m = cands.build_model(name, device, seed=0).train()
    x1 = torch.rand(4, 25, 2)
    parts = torch.rand(4, 32, 3).to(device)
    dr = formulations.cfm_draws(x1, {'source': torch.Generator().manual_seed(1),
                                     'time': torch.Generator().manual_seed(2),
                                     'dropout': torch.Generator().manual_seed(3)}, 0.0)
    x1 = x1.to(device)
    dr = {k: v.to(device) for k, v in dr.items()}
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    losses = []
    for _ in range(60):
        loss, _ = formulations.cfm_loss(m, x1, parts, draws=dr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0], losses[::5]
    # Every parameter tensor received a gradient path (no dead branch).
    loss, _ = formulations.cfm_loss(m, x1, parts, draws=dr)
    opt.zero_grad()
    loss.backward()
    dead = [n for n, p in m.named_parameters()
            if p.requires_grad and (p.grad is None or p.grad.abs().max() == 0)]
    allowed = {'null_particle_token'}          # unused without condition dropout
    assert set(dead) <= allowed, dead
