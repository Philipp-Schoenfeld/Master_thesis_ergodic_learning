"""Frozen 3-model registry for Phase 0-3 multi-solver experiments.

Locks ongoing experiments to one representative per learned paradigm:
  - DiT Flow Matching:      2D ``dit630``   | 3D ``lm630dit``
  - U-Net Flow Matching:    2D ``old500`` (user's recorded best U-Net, ``best_models.json``;
                            ``unet630`` (1:1 lambda=630 counterpart) and ``lm1300`` stay
                            registered for ablations)
                            | 3D ``lm630unet``
  - Self-Supervised:        2D ``selfsup``  | 3D ``selfsup_3d``

Baseline initializers reuse the repository's canonical billiard-reflected ray
generator (``init_baselines.linear_ray_path`` / ``workspace_obstacles.ray_init_fn``)
so comparisons are never confounded by short-ray strawmen.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _THIS_DIR.parent
_ARCH_DIR = _EVAL_DIR.parent
_REPO_ROOT = _ARCH_DIR.parent

for _p in (
    str(_EVAL_DIR),
    str(_ARCH_DIR / "exploration"),
    str(_ARCH_DIR),
    str(_ARCH_DIR / "ergodic_dataset_generator"),
    str(_REPO_ROOT / "bsplinax-main"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


TRANSFER_DIR = _REPO_ROOT / "transfer"

#: Default 3-model lineup; pass ``--unet_model old500|unet630|lm1300`` in runners to switch U-Net.
FROZEN_2D: tuple[str, ...] = ("dit630", "old500", "selfsup")
FROZEN_3D: tuple[str, ...] = ("lm630dit", "lm630unet", "selfsup_3d")

#: Canonical billiard-ray walk length from ``run_exploration_comparison.py`` (lintsvec/linadam).
DEFAULT_WALK_LEN = 6.1

CHECKPOINTS_2D: dict[str, Path] = {
    "dit630": (
        TRANSFER_DIR
        / "2026-10-28"
        / "cond_particles_crossattn_flow_matching_particle_ergodic_date_10_28_08h23min_"
          "nxi25_D384_N256_C25_flip0.0_START_FLAT2400_CPS_INPAINT_DIT-d12-h6_"
          "LAMERG50_ERGLOSS-SINKHORN-w630-blur0.05-tp2_final.pt"
    ),
    "unet630": (
        TRANSFER_DIR
        / "2026-10-28"
        / "cond_particles_crossattn_flow_matching_particle_ergodic_date_10_27_10h43min_"
          "nxi25_D384_N256_C25_flip0.0_START_FLAT2400_CPS_INPAINT_"
          "LAMERG50_ERGLOSS-SINKHORN-w630-blur0.05-tp2_final.pt"
    ),
    "old500": TRANSFER_DIR / "netz2d_startpunkt.pt",
    "lm1300": (
        TRANSFER_DIR
        / "2026-10-28"
        / "cond_particles_crossattn_flow_matching_particle_ergodic_date_10_24_21h47min_"
          "nxi25_D384_N256_C25_flip0.0_START_FLAT2400_CPS_INPAINT_"
          "LMTEACHER_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_final.pt"
    ),
    "selfsup": (
        TRANSFER_DIR
        / "selfsup_selfsup_particles_date_08_12_10h13min_nxi25_D384_N256_K8_div10_final.pt"
    ),
}

CHECKPOINTS_3D: dict[str, Path] = {
    "lm630dit": (
        TRANSFER_DIR
        / "lm3d_flow3d_particle_ergodic_lm630dit_nxi25_D768_N512_R64_C1_flip0.0_"
          "SURF_START-pd0_CPS_INPAINT_DIT-d12-h12_SO3_SE3-lookat_"
          "ERGLOSS-SINKHORN-w630-blur0.05-tp2-onfootprint_"
          "ORILOSS-w0.012-pt0.1-so0.12-cfmrot0.5_ep0750.pt"
    ),
    "lm630unet": (
        TRANSFER_DIR
        / "lm3d_flow3d_particle_ergodic_lm630unet_nxi25_D512_N512_R64_C1_flip0.0_"
          "SURF_START-pd0_CPS_INPAINT_SO3_SE3-lookat_"
          "ERGLOSS-SINKHORN-w630-blur0.05-tp2-onfootprint_"
          "ORILOSS-w0.012-pt0.1-so0.12-cfmrot0.5_ep0750.pt"
    ),
    # Synced from cluster via rsync when running 3D experiments (matches mission_plane3d.NETS3D pattern).
    "selfsup_3d": TRANSFER_DIR / "selfsup_3d_selfsup3d_date_08_18_15h57min_final.pt",
}

METHOD_LABELS: dict[str, str] = {
    "dit630": "DiT Flow (dit630)",
    "unet630": "U-Net Flow (unet630)",
    "old500": "U-Net Flow (old500)",
    "lm1300": "U-Net Flow (lm1300)",
    "selfsup": "Self-Supervised (selfsup)",
    "linear": "Billiard Linear Rays",
    "linear_L35": "Billiard Rays (L=3.5)",
    "random_walk": "Random Walk",
}

METHOD_COLORS: dict[str, str] = {
    "dit630": "#6A1B9A",
    "unet630": "#1565C0",
    "old500": "#00838F",
    "lm1300": "#0277BD",
    "selfsup": "#00C853",
    "linear": "#E65100",
    "linear_L35": "#FB8C00",
    "random_walk": "#757575",
}


def load_2d_planner(
    name: str,
    *,
    steps: int = 16,
    cfg_weight: float = 2.0,
    pts: int = 128,
    deg: int = 5,
    device: str = "cpu",
) -> Any:
    """Instantiate one of the registered 2D learned planners with a unified API."""
    if name not in CHECKPOINTS_2D:
        raise KeyError(f"Unknown 2D model {name!r}; expected one of {list(CHECKPOINTS_2D)}")
    ckpt = CHECKPOINTS_2D[name]
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found for {name}: {ckpt}")
    if name == "selfsup":
        from selfsup_planner import SelfsupPlanner

        return SelfsupPlanner(ckpt=str(ckpt), device=device, pts=pts, deg=deg)

    from apply_cfm_belief import CfmPlanner

    return CfmPlanner(
        ckpt=str(ckpt),
        pts=pts,
        deg=deg,
        steps=int(steps),
        cfg_weight=float(cfg_weight),
        device=device,
    )


def make_linear_rays(
    start: np.ndarray,
    n_candidates: int,
    n_points: int = 128,
    *,
    walk_len: float = DEFAULT_WALK_LEN,
    obstacle: Any = None,
    margin: float = 0.04,
) -> np.ndarray:
    """Generate ``n_candidates`` billiard-reflected rays matching the main benchmark
    (``run_exploration_comparison.py`` / ``lintsvec`` / ``linadam``).

    When ``obstacle`` is provided, delegates to ``workspace_obstacles.ray_init_fn``
    so rays reflect off obstacles instead of piercing them.
    """
    s = np.asarray(start, dtype=np.float32).reshape(2)
    if obstacle is not None:
        import workspace_obstacles as wo

        fn = wo.ray_init_fn(n_candidates, float(walk_len), n_points, obstacle)
        curves_t = fn(0, torch.from_numpy(s), None)
        return curves_t.detach().cpu().numpy().astype(np.float32)

    from init_baselines import linear_ray_path

    curves = [
        linear_ray_path(s, 360.0 * i / max(n_candidates, 1), float(walk_len), n_points, margin=margin)
        for i in range(n_candidates)
    ]
    return torch.stack(curves, dim=0).detach().cpu().numpy().astype(np.float32)


def make_random_walks(
    start: np.ndarray,
    n_candidates: int,
    n_points: int = 128,
    *,
    rng: np.random.Generator | None = None,
    walk_len: float = 3.5,
    margin: float = 0.04,
) -> np.ndarray:
    """Generate ``n_candidates`` smooth random walks starting at ``start`` with
    approximate arc length ``walk_len`` (matching learned trajectory scale)."""
    rng = rng or np.random.default_rng(0)
    s = np.asarray(start, dtype=np.float64).reshape(2)
    step_len = float(walk_len) / max(n_points - 1, 1)
    curves = np.empty((n_candidates, n_points, 2), dtype=np.float64)
    for i in range(n_candidates):
        pts = np.empty((n_points, 2), dtype=np.float64)
        pts[0] = s
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        for t in range(1, n_points):
            ang += float(rng.normal(scale=0.35))
            nxt = pts[t - 1] + step_len * np.array([np.cos(ang), np.sin(ang)])
            # Reflect cleanly inside [margin, 1 - margin]^2
            for ax in (0, 1):
                if nxt[ax] < margin:
                    nxt[ax] = margin + (margin - nxt[ax])
                    ang = np.pi - ang if ax == 0 else -ang
                elif nxt[ax] > 1.0 - margin:
                    nxt[ax] = (1.0 - margin) - (nxt[ax] - (1.0 - margin))
                    ang = np.pi - ang if ax == 0 else -ang
            pts[t] = np.clip(nxt, margin, 1.0 - margin)
        curves[i] = pts
    return curves.astype(np.float32)


def sample_particles_from_grid(
    phi: np.ndarray,
    n_particles: int = 256,
    *,
    seed: int = 0,
    device: str = "cpu",
) -> torch.Tensor:
    """Sample max-normalized (N, 3) conditioning particles matching CFM training convention."""
    from apply_cfm_belief import phi_particles

    # Sample on the CPU with a CPU generator (identical particles on every device), then move.
    # A CPU generator with CUDA tensors raises "Expected a 'cuda' device type for generator".
    phi_t = torch.as_tensor(np.asarray(phi, dtype=np.float32), device="cpu")
    mx = float(phi_t.max())
    if mx > 0:
        phi_t = phi_t / mx
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    parts = phi_particles(phi_t, n_particles=n_particles, mode="uniform", device="cpu", generator=gen)
    return parts.to(device)


def load_holdout_shapes(n_shapes: int = 25, resolution: int = 64, split: str = "val") -> list[tuple[str, np.ndarray]]:
    """Load ``n_shapes`` distinct held-out 2D density grids normalized to max=1."""
    from common.data import load_truth

    names, grids = load_truth(n=int(n_shapes), split=split, resolution=resolution)
    arr = grids.detach().cpu().numpy().astype(np.float32)
    return [(str(names[i]), arr[i]) for i in range(len(names))]


def default_holdout_starts(shapes: list[tuple[str, Any]], seed: int = 42) -> dict[str, np.ndarray]:
    """Deterministic per-shape start points inside the target density support."""
    rng = np.random.default_rng(seed)
    starts: dict[str, np.ndarray] = {}
    for name, truth in shapes:
        arr = truth.detach().cpu().numpy() if torch.is_tensor(truth) else np.asarray(truth)
        R = arr.shape[-1]
        flat = np.clip(arr.reshape(-1), 0.0, None)
        probs = flat / flat.sum() if flat.sum() > 0 else np.full_like(flat, 1.0 / flat.size)
        idx = int(rng.choice(flat.size, p=probs))
        iy, ix = divmod(idx, R)
        x = np.clip((ix + 0.5) / R, 0.05, 0.95)
        y = np.clip((iy + 0.5) / R, 0.05, 0.95)
        starts[name] = np.array([x, y], dtype=np.float32)
    return starts
