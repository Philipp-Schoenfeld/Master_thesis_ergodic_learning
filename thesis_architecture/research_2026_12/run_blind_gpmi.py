"""GP-consistent greedy information baseline for the blind missions (E1.8, plan section 1).

`igreedy` removes the variance inside a disc of fixed radius, whatever the GP says. The methods here use the
live belief instead. A step candidate is a straight segment of m = 1..M sensor spacings in one of 32 headings,
its value is the joint information gain of its measurements,
    I(y_new; f | y_old) = 1/2 log det(I + K_new|old / noise^2)      (nats, entropy criterion)
divided by its length. The first spacing of the best segment is driven, its measurement is added to the
posterior covariance (one Cholesky row; the covariance does not depend on measured values), and so on until
the round's budget is used up. This is not the criterion I(X_A; X_V\\A) of Krause et al. (2008).

Additional methods:
    gpmi1    M = 1, purely myopic: the next measurement with the largest posterior variance (primary baseline)
    gpmi4    M = 4, the same rule with straight-line look-ahead (exploratory; both choices: decisions.md, #96)

Protocol, streams and CLI are those of `run_blind_missions.py` (unchanged), so missions pair with E1.1.

    python research_2026_12/run_blind_gpmi.py design --out <new csv>
    python research_2026_12/run_blind_gpmi.py missions --exp_id e1_8_gpmi_val --methods gpmi1,gpmi4
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys
from unittest.mock import patch

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
from research_2026_12 import run_blind_missions as rbm  # noqa: E402  (also sets sys.path)
from research_2026_12.run_w6 import BeliefCapture  # noqa: E402

HEADINGS = 32                     # as mission_baselines.GREEDY_HEADINGS
METHODS = dict(gpmi1=1, gpmi4=4)              # name -> look-ahead in sensor spacings
_base_parse, _base_sources = rbm.parse_method, rbm.method_sources
_base_code, _base_config = rbm.code_files, rbm.protocol_config


def gpmi_path_fn(walk_len, seed, get_belief, step, lookahead, n_headings=HEADINGS):
    """path_fn(r, start, phi) of `run_mission`. `get_belief()` returns the live GPBelief / AKBelief.
    `fn.planned` collects the planned joint information gain per round (nats)."""
    n_steps = int(math.floor(walk_len / step + 1e-9))

    @torch.no_grad()
    def fn(r, start, phi=None):
        b = get_belief()
        kw = dict(device=b.device, dtype=b.dtype)
        n0, s2 = len(b.X), b.noise ** 2
        P, L = torch.zeros((n0 + n_steps, 2), **kw), torch.zeros((n0 + n_steps,) * 2, **kw)
        if n0:
            P[:n0] = b.X
            L[:n0, :n0] = torch.linalg.cholesky(b._k(b.X, b.X) + s2 * torch.eye(n0, **kw))
        ang = torch.arange(n_headings, **kw) * (2.0 * math.pi / n_headings)
        m = torch.arange(1, lookahead + 1, **kw)
        offsets = step * m[None, :, None] * torch.stack([ang.cos(), ang.sin()], -1)[:, None]        # (H, M, 2)
        gen = torch.Generator().manual_seed(int(seed) * 1000 + int(r))
        cur = start.detach().to(**kw).reshape(2)
        poly, h_idx = [cur], torch.arange(n_headings, device=b.device)
        for n in range(n0, n0 + n_steps):
            cand = cur + offsets
            ok = ((cand >= 0.0) & (cand <= 1.0)).all(-1).long().cumprod(1).bool()
            C = cand.reshape(-1, 2)
            cov = b._k(C, C).reshape(n_headings, lookahead, n_headings, lookahead)[h_idx, :, h_idx]  # (H, M, M)
            if n:
                V = torch.linalg.solve_triangular(L[:n, :n], b._k(P[:n], C), upper=False)
                Vh = V.reshape(n, n_headings, lookahead).permute(1, 0, 2)
                cov = cov - Vh.transpose(1, 2) @ Vh
            chol = torch.linalg.cholesky(cov + s2 * torch.eye(lookahead, **kw))
            gain = chol.diagonal(dim1=1, dim2=2).log().cumsum(1) - m * math.log(b.noise)
            jitter = 1.0 + 1e-6 * torch.rand(gain.shape, generator=gen, dtype=gain.dtype).to(b.device)
            rate = torch.where(ok, gain / m * jitter, -math.inf)
            h = int(rate.argmax()) // lookahead
            cur = cand[h, 0]
            if n:
                L[n, :n] = V[:, h * lookahead]
            L[n, n], P[n] = chol[h, 0, 0], cur
            poly.append(cur)
        fn.planned.append(float(L.diagonal()[n0:].log().sum()) - n_steps * math.log(b.noise))
        return torch.stack(poly).float().cpu()

    fn.planned = []
    return fn


def parse_method(name, refine_iters=25):
    if name in METHODS:
        return dict(kind=name, model=None, iters=0)
    return _base_parse(name, refine_iters)


def gpmi_sources(capture):
    def method_sources(method, ctx, pseed):
        if method not in METHODS:
            return _base_sources(method, ctx, pseed)
        if ctx.obst is not None:
            raise NotImplementedError(f'{method} has no obstacle avoidance')
        L = float(ctx.a.seg_budget)
        return dict(planner=None, bs=None, n_iters=0, seg_budget=L, path_fn=gpmi_path_fn(
            L, pseed, lambda: capture.belief, float(ctx.a.ds), METHODS[method]))
    return method_sources


def code_files():
    return dict(_base_code(), **{'run_blind_gpmi.py': pathlib.Path(__file__).resolve(), 'run_w6.py': _HERE / 'run_w6.py'})


def protocol_config(a):
    return dict(_base_config(a), extension=dict(version='gpmi_v1', methods=METHODS, headings=HEADINGS))


def mission_patches():
    import variant_runner
    capture = BeliefCapture(variant_runner.build_belief)
    return (patch.object(variant_runner, 'build_belief', capture),
            patch.multiple(rbm, parse_method=parse_method, method_sources=gpmi_sources(capture),
                           code_files=code_files, protocol_config=protocol_config))


def run_missions(argv):
    a, b = mission_patches()
    with a, b:
        return rbm.main(argv)


def design(argv):
    """Truth-free choice of the look-ahead: RBF information gain depends on measurement locations only."""
    p = argparse.ArgumentParser(prog='run_blind_gpmi.py design', description=design.__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--starts', type=int, default=10)
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--lookaheads', default='1,4,8,16')
    a = p.parse_args(argv)
    import csv

    import mission_baselines as mb
    from common.metrics import trim_to_length
    out = pathlib.Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    L, ds, noise = 5.0, 5.0 / 64, 0.05
    arms = {f'gpmi_{m}': int(m) for m in a.lookaheads.split(',')}
    rows = []
    for i in range(a.starts):
        rs = rbm.rng_streams.RngStreams('GPMI_DESIGN', 'none', i)
        seed = int(rs.seed_of('planner') % (2 ** 31 - 1))
        for arm in (*arms, 'igreedy', 'lawn'):
            b = rbm.make_belief('rbf', noise, 0.08)
            sensor = rbm.SpacedSensor(torch.zeros(8, 8), ds, rs.noise(0.0))
            fn = (gpmi_path_fn(L, seed, lambda: b, ds, arms[arm]) if arm in arms else rbm.lawn_fn(L, a.rounds)
                  if arm == 'lawn' else mb.greedy_gain_path_fn(L, seed, source='var', sensor_radius=0.06))
            cur = torch.as_tensor(rs.start(), dtype=torch.float32)
            for r in range(a.rounds):
                sd = b.posterior_grid()[1]
                path = fn(r, cur, sd, mu=sd, sd=sd) if arm == 'igreedy' else fn(r, cur, sd)
                path = path if arm == 'lawn' else trim_to_length(path, L)
                b.observe(*sensor(r, path))
                cur = path[-1]
                sd = b.posterior_grid()[1]
                gain = float(b._factor()[0].diagonal().log().sum()) - b.n_obs * math.log(noise)
                rows.append(dict(arm=arm, start=i, round=r, D=sensor.d_total, n_obs=b.n_obs, info_nats=gain,
                                 mean_var=float((sd ** 2).mean()), max_sd=float(sd.max())))
        print(f'[gpmi design] start {i} done', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for arm in dict.fromkeys(r['arm'] for r in rows):
        sel = [r for r in rows if r['arm'] == arm]
        print(f'{arm:8s} mean info {np.mean([r["info_nats"] for r in sel]):8.1f} nats, mean variance per round '
              + ' '.join(f'{np.mean([r["mean_var"] for r in sel if r["round"] == k]):.4f}' for k in range(a.rounds)))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                epilog='Options after the command are passed on.')
    p.add_argument('command', choices=['missions', 'design'])
    a = p.parse_args(argv[:1] or ['--help'])
    return (run_missions if a.command == 'missions' else design)(argv[1:])


if __name__ == '__main__':
    raise SystemExit(main())
