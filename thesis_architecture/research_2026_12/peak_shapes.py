"""E2.7-P peak test targets (decisions.md 20.12.2026 04:34): a main mode and a small far side mode.

Two isotropic Gaussians (sigma 0.055) with centres (0.5, 0.5) -/+ 0.35 * u for 12 equally spaced
unit directions u (from angle 0), side-mode weights 0.05/0.10/0.20 (36 configurations).
The start sits on the main centre, 0.70 from the side centre. Rotations of the same weight are
not independent shapes; they only average out grid and boundary effects.
"""
import numpy as np

SIGMA = 0.055
OFFSET = 0.35
ANGLES = tuple(range(0, 360, 30))
WEIGHTS = (0.05, 0.10, 0.20)
MAIN, SIDE = 0, 1


def name_of(angle, weight):
    return f"peak_a{int(angle):03d}_w{int(round(weight * 100)):02d}"


def definitions():
    """Yield (name, angle_deg, side_weight, params, start) for all 36 configurations."""
    cov = [[SIGMA**2, 0.], [0., SIGMA**2]]
    for weight in WEIGHTS:
        for angle in ANGLES:
            u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            main, side = 0.5 - OFFSET * u, 0.5 + OFFSET * u
            params = dict(means=[main.tolist(), side.tolist()], covs=[cov, cov],
                          weights=[1. - weight, weight])
            yield name_of(angle, weight), angle, weight, params, main.astype(np.float32)


def load_peak36(resolution=64):
    from research_2026_12 import confirm_shapes
    return [(name, confirm_shapes.grid(params, resolution)) for name, _, _, params, _ in definitions()]


def start_of(name):
    for n, _, _, _, start in definitions():
        if n == name:
            return start.copy()
    raise KeyError(name)


def gmm_parameters():
    """{name: (means, covs, weights)} in the format of analyze_e27.gmm_parameters."""
    return {n: (p["means"], p["covs"], p["weights"]) for n, _, _, p, _ in definitions()}


def info(name):
    """(angle, side weight) of a target name."""
    for n, angle, weight, _, _ in definitions():
        if n == name:
            return angle, weight
    raise KeyError(name)
