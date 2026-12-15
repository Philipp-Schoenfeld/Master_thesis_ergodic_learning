"""Tests of the obstacle extension of the 3D exploration comparison (plane_obstacles.py, the hinge
term of plane3d.TsvecSvgd3D, the obstacle-aware sources of mission_plane3d.py).

    python -m pytest test_plane_obstacles.py -q
"""
import numpy as np
import torch

import mission_plane3d as mp   # noqa: F401  (3D import path first)
import plane3d as p3
import plane_obstacles as po

OBST = po.make_obstacles('dice6')


def _phys_world_clear(plane, world_pts, margin_ok=0.0):
    """Distance in 3D world coordinates to the sphere centres >= physical radius (units: plane)."""
    pts = np.asarray(world_pts, dtype=np.float64)
    cen = plane.to_world(OBST.centers)
    d = np.linalg.norm(pts[:, None] - cen[None], axis=-1) / plane.s
    return float(d.min()) >= OBST.radius - margin_ok


def test_hinge_jacobian_matches_finite_differences():
    torch.manual_seed(0)
    for key in ('flat', 'diagonal'):
        pl = p3.Plane(key)
        T, nxi = 30, 7
        B = np.random.default_rng(0).random((T, nxi)).astype(np.float32)
        B /= B.sum(1, keepdims=True)
        s = p3.TsvecSvgd3D(B, pl, K=3, dtype=torch.float64, obstacles=OBST, w_obstacle=1000.0)
        uv = torch.as_tensor(OBST.centers[:3], dtype=torch.float64).repeat(3, 1)[:nxi] \
            + 0.04 * torch.randn(nxi, 2, dtype=torch.float64)          # control points inside / near circles
        P = pl.to_world(uv)[None].repeat(2, 1, 1) + 0.02 * torch.randn(2, nxi, 3, dtype=torch.float64)
        phi = torch.rand(27, dtype=torch.float64) * 0.1
        r, J, _ = s.residual_and_J(P, phi)
        assert r.shape[1] == J.shape[1] and r.shape[1] > 0
        assert float(r[:, -T * len(OBST):].abs().max()) > 0.0          # the hinge is active
        Pf, eps = P.reshape(2, -1), 1e-6
        for d in range(Pf.shape[1]):
            Pp, Pm = Pf.clone(), Pf.clone()
            Pp[:, d] += eps
            Pm[:, d] -= eps
            rp = s.residual_and_J(Pp.reshape(P.shape), phi)[0]
            rm = s.residual_and_J(Pm.reshape(P.shape), phi)[0]
            assert torch.allclose(J[:, :, d], (rp - rm) / (2 * eps), atol=1e-5)


def test_obstacle_off_is_bit_identical():
    pl = p3.Plane('flat')
    B = np.random.default_rng(1).random((20, 6)).astype(np.float32)
    B /= B.sum(1, keepdims=True)
    a, b = p3.TsvecSvgd3D(B, pl, K=3), p3.TsvecSvgd3D(B, pl, K=3, obstacles=OBST, w_obstacle=0.0)
    P = pl.to_world(torch.rand(2, 6, 2))
    phi = torch.rand(27) * 0.1
    ra, Ja, _ = a.residual_and_J(P, phi)
    rb, Jb, _ = b.residual_and_J(P, phi)
    assert torch.equal(ra, rb) and torch.equal(Ja, Jb)


def test_detours_and_rays_avoid_the_circles():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.random(2), rng.random(2)
        poly = po.detour_segment(a, b, OBST)
        assert po.penetration(po.densify(poly, 0.002)[1:-1], OBST, inflated=False).max() == 0.0
    for ang in range(0, 360, 30):
        ray = po.reflect_ray_uv(np.array([0.5, 0.5]), ang, 6.0, OBST)
        assert abs(po.polyline_length(ray) - 6.0) < 1e-6
        assert po.penetration(po.densify(ray, 0.002), OBST, inflated=False).max() == 0.0


def test_clear_obstacles_removes_a_violation_through_a_centre():
    Bd = torch.as_tensor(mp.bspline_basis_matrix(mp.NXI, po.DENSE_PTS, mp.DEGREE))
    # control polygon straight through the middle obstacle (0.27, 0.5), start on the left, free
    x = torch.stack([torch.linspace(0.05, 0.6, mp.NXI), torch.full((mp.NXI,), 0.5)], -1)[None]
    assert float(po.curve_violation(torch.einsum('pi,bid->bpd', Bd, x).float(), OBST).max()) > 0.05
    y = po.clear_obstacles(x, OBST, Bd, start=x[0, 0])
    curve = torch.einsum('pi,bid->bpd', Bd.float(), y)
    assert float(po.curve_violation(curve[:, 1:], OBST).max()) <= 1e-4
    assert torch.allclose(y[0, 0], x[0, 0].float())
    # the detour fallback alone is collision free by construction
    fixed, used = po.guarantee_clear(torch.einsum('pi,bid->bpd', Bd.float(), x.float())[0], OBST)
    assert used == 1.0 and po.penetration(fixed[1:], OBST, inflated=True).max() <= 1e-4


def test_sources_stay_on_plane_avoid_spheres_and_keep_the_budget():
    for key in ('flat', 'tilted'):
        pl = p3.Plane(key)
        start = pl.to_world(torch.tensor([0.5, 0.5]))
        torch.manual_seed(0)
        mu = torch.rand(mp.GP_RES, mp.GP_RES)
        budget = 5.2
        fns = {'rw': mp.random_walk_fn(pl, budget, 0, obst=OBST),
               'lawn': mp.lawnmower_fn(pl, budget, 3, obst=OBST),
               'gpgoal': mp.gp_goal_fn(pl, budget, 0, obst=OBST),
               'tsp': mp.tsp_fn(pl, budget, 0, 12, obst=OBST),
               'tsp_fill': mp.tsp_fn(pl, budget, 0, 12, fill=True, obst=OBST)}
        for name, fn in fns.items():
            st = pl.to_world(torch.tensor([0.06, 0.06])) if name == 'lawn' else start
            for r in range(2):
                st_r = st if r == 0 else path[-1]
                path = fn(r, st_r, mu, mu=mu, sd=None) if getattr(fn, 'wants_belief', False) else fn(r, st_r, mu)
                assert float(pl.sdf(path).abs().max()) < 1e-4, name
                uv = pl.to_uv(path.double()).numpy()
                assert po.path_stats(uv, OBST)['pen_max'] == 0.0, (key, name, r)
                assert _phys_world_clear(pl, path.double().numpy()), (key, name, r)
                if name in ('rw', 'gpgoal', 'tsp_fill'):
                    assert mp.path_length(path) <= budget * pl.s + 1e-4, name
        rays = mp.ray_curves(pl, start, 8, budget, obst=OBST)
        assert all(po.path_stats(pl.to_uv(c.double()).numpy(), OBST)['pen_max'] == 0.0 for c in rays)


def test_tsp_picks_only_free_maxima():
    pl = p3.Plane('flat')
    mu = torch.zeros(mp.GP_RES, mp.GP_RES)
    c = OBST.centers[1]                                    # a maximum inside an obstacle is skipped
    mu[int(c[1] * (mp.GP_RES - 1)), int(c[0] * (mp.GP_RES - 1))] = 5.0
    mu[10, 50] = 1.0
    pts = mp.top_points(mu, pl, 1, 0.1, 0, OBST)
    assert po.penetration(pl.to_uv(pts), OBST, inflated=True).max() == 0.0


def test_mission_with_obstacles_is_collision_free():
    pl = p3.Plane('flat')
    truth = torch.zeros(96, 96)
    truth[60:80, 20:40] = 1.0
    a = mp.default_settings(ak_fit_iters=5)
    ee = p3.Ergodic3D(4)
    evl = mp.Evaluator3D(truth, pl, ee, 'cpu', OBST)
    rows = []

    def on_round(r, belief, segments, diag):
        rows.append(evl.round_metrics(torch.cat(segments), segments[-1], None, belief, diag)[0])

    segs, _ = mp.run_mission('t', truth, pl, 'rbf', None, None, ee, None, a, 'cpu', 2, 2, 0, [1.0, 0.05],
                             (0.5, 0.5), 0, on_round=on_round, obstacles=OBST,
                             path_fn=mp.gp_goal_fn(pl, 3.0, 0, obst=OBST))
    assert len(segs) == 2 and all(r['obs_pen_max'] == 0.0 and r['seg_obs_pen_max'] == 0.0 for r in rows)
    assert all(k in rows[0] for k in ('E_truth_free', 'swept06_free', 'obs_in_frac', 'seg_obs_len_in_frac'))
