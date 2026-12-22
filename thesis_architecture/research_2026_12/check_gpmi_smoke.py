"""Read-only E1.8 diagnostic on the stored digit_5 CPU smokes, with one no-resampling control."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_2026_12 import run_blind_gpmi as gpmi, run_blind_missions as rbm
import mission_baselines
import sample_annealed_mission as sam

ROOT = rbm.DEFAULT_OUT_ROOT
DS = 5 / 64


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(rec, info):
    """Reconstruct the first twelve planned paths, each conditional on actual earlier measurements."""
    kernel = info['kernel']
    gains = []
    for j in range(min(12, info['n_rounds'])):
        state = rbm.ak_state_of_round(rec, j - 1 if j else 'init') if kernel == 'ak' else None
        b = rbm.make_belief(kernel, 0.05, 0.08, ak_state=state)
        old = rec['obs_round'] < j
        if old.any():
            b.observe(torch.tensor(rec['obs_xy'][old]), torch.tensor(rec['obs_val'][old]))
        fn = gpmi.gpmi_path_fn(5, info['planner_seed'], lambda: b, DS, gpmi.METHODS[info['method']])
        path = rec['path_xy'][rec['path_round'] == j]
        poly = fn(j, torch.tensor(path[0]))
        seg = sam.resample_arclength(sam.trim_to_length(poly, 5.), len(path))
        np.testing.assert_allclose(seg.numpy(), path, atol=1e-6, rtol=0)
        new = rec['obs_xy'][rec['obs_round'] == j]
        gain = rbm.belief_metrics.joint_info_gain(b._k, b.X.numpy(), new, b.noise)
        gains.append([fn.planned[-1], gain])
    print("Sum of planned / executed conditional gains (nats)", np.sum(gains, axis=0))


def control(info, rec):
    """RBF covariance only. Replan on the alternate history without the mission's final resampling."""
    b = rbm.make_belief('rbf', 0.05, 0.08)
    seed, method = info['planner_seed'], info['method']
    sensor = rbm.SpacedSensor(torch.zeros(8, 8), DS, rbm.rng_streams.RngStreams('E1', 'digit_5', 0).noise(0.))
    if method == 'igreedy':
        fn = mission_baselines.greedy_gain_path_fn(5., seed, source='var', sensor_radius=0.06)
    else:
        fn = gpmi.gpmi_path_fn(5., seed, lambda: b, DS, gpmi.METHODS[method])
    cur = torch.tensor(info['start'], dtype=torch.float32)
    for j in range(12):
        if method == 'igreedy':
            sd = b.posterior_grid()[1]
            raw = fn(j, cur, sd, mu=sd, sd=sd)
        else:
            raw = fn(j, cur)
        path = sam.trim_to_length(raw, 5.)
        b.observe(*sensor(j, path))
        cur = path[-1]
    actual = rec['obs_xy'][rec['obs_round'] < 12]
    for label, xy in [('alternate', b.X.numpy()), ('executed', actual)]:
        gain = rbm.belief_metrics.joint_info_gain(b._k, np.empty((0, 2)), xy, b.noise)
        print(label, len(xy), "measurements,", gain, "nats")


def main():
    for name, kernel in [('e1_8_smoke_cpu', 'rbf'), ('e1_8_smoke_cpu_ak', 'ak')]:
        target = Path('missions') / kernel / 'digit_5'
        ref = ROOT / 'e1_1_main_val' / target / 's0__igreedy.npz'
        with np.load(ref) as base:
            for p in sorted((ROOT / name / target).glob('*.npz')):
                info = load(p.with_suffix('.json'))
                assert info['planner_seed'] == load(ref.with_suffix('.json'))['planner_seed']
                with np.load(p) as rec:
                    np.testing.assert_array_equal(rec['start'], base['start'])
                    n = min(len(rec['obs_val']), len(base['obs_val']))
                    np.testing.assert_allclose((rec['obs_val'] - rec['obs_clean'])[:n],
                                               (base['obs_val'] - base['obs_clean'])[:n], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(rec['obs_cum_dist'], np.arange(1, len(rec['obs_val']) + 1) * DS)
                    print(kernel, p.stem, 'round lengths', rec['realized_len'].min(), rec['realized_len'].max())
                    if info['method'] in gpmi.METHODS:
                        replay(rec, info)
                    if kernel == 'rbf':
                        control(info, rec)


if __name__ == '__main__':
    main()
