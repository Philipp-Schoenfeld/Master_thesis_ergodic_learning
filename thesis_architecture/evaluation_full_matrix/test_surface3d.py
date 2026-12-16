"""Tests of the surface comparison building blocks (figure_obstacles3d.py, surface_solver3d.py,
mission_surface3d.py, figures_cache3d.py) on a synthetic figure: the upper hemisphere of a sphere.

    python -m pytest test_surface3d.py -q
"""
import numpy as np
import torch
import trimesh

import mission_plane3d as mp   # noqa: F401  (3D import path first)
import plane3d as p3
import figure_obstacles3d as fo
import figures_cache3d as fc
import mission_surface3d as ms
import surface_solver3d as ss


def make_fig(n=2500, seed=0):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.34)
    mesh.apply_translation([0.5, 0.5, 0.5])
    pts, fid = trimesh.sample.sample_surface(mesh, n, seed=seed)
    nrm = mesh.face_normals[fid]
    view = np.array([0.0, 0.0, -1.0])
    lit = nrm @ (-view) > 1e-6
    c = np.array([0.5, 0.62, 0.84])
    w = np.exp(-((pts - c) ** 2).sum(1) / (2 * 0.1 ** 2)) * lit
    start = pts[lit][np.argmin(np.linalg.norm(pts[lit] - pts[lit].mean(0), axis=1))]
    return fc.make_figure_stub(pts, nrm, w / w.max(), lit, start, view, mesh)


FIG = make_fig()
OBST = None


def world(with_spheres):
    fw0 = ms.FigureWorld(FIG, 'cpu')
    if not with_spheres:
        return fw0
    sph = fo.place_spheres(fw0.lit.pts, FIG.start)
    return ms.FigureWorld(FIG, 'cpu', sph)


def on_surface(fw, curve, tol=0.012):
    d = fw.lit.tree.query(np.asarray(curve, dtype=np.float64))[0]
    return float(d.max()) < tol


def test_place_spheres_is_deterministic_interior_and_separated():
    fw = ms.FigureWorld(FIG, 'cpu')
    a, b = (fo.place_spheres(fw.lit.pts, FIG.start) for _ in range(2))
    assert len(a) == 6 and np.allclose(a.centers, b.centers)
    r = a.r_eff
    d = np.linalg.norm(a.centers[:, None] - a.centers[None], axis=-1) + np.eye(6) * 9
    assert d.min() >= fo.MIN_SEP * r - 1e-9
    assert np.linalg.norm(a.centers - FIG.start, axis=1).min() >= fo.MIN_SEP * r - 1e-9
    assert abs(a.radius - 0.08 * ss.S_UNIT) < 1e-12 and abs(a.margin - 0.01 * ss.S_UNIT) < 1e-12


def test_surface_solver_jacobian_matches_finite_differences():
    torch.manual_seed(0)
    fw = world(True)
    surf = ss.SurfaceIndex(fw.lit.pts, fw.lit.nrm, 'cpu')
    T, nxi = 24, 6
    B = np.random.default_rng(0).random((T, nxi)).astype(np.float32)
    B /= B.sum(1, keepdims=True)
    s = ss.TsvecSurfaceSvgd(B, surf, K=3, dtype=torch.float64, sphere_centers=fw.spheres.centers,
                            sphere_r_eff=fw.spheres.r_eff, w_obstacle=1000.0)
    s.surface.pts, s.surface.nrm = s.surface.pts.double(), s.surface.nrm.double()
    cps = torch.as_tensor(np.stack([fw.lit.pts[i] for i in np.random.default_rng(1).integers(0, 3000, nxi)]))
    P = (cps + 0.01 * torch.randn(nxi, 3, dtype=torch.float64))[None].repeat(2, 1, 1)
    P[1] += 0.003 * torch.randn(nxi, 3, dtype=torch.float64)
    phi = torch.rand(27, dtype=torch.float64) * 0.1
    r, J, _ = s.residual_and_J(P, phi)
    assert r.shape[1] == J.shape[1]
    Pf, eps = P.reshape(2, -1), 1e-7
    for d in range(Pf.shape[1]):
        Pp, Pm = Pf.clone(), Pf.clone()
        Pp[:, d] += eps
        Pm[:, d] -= eps
        fd = (s.residual_and_J(Pp.reshape(P.shape), phi)[0] - s.residual_and_J(Pm.reshape(P.shape), phi)[0]) / (2 * eps)
        assert torch.allclose(J[:, :, d], fd, atol=2e-3, rtol=2e-3)


def test_sources_stay_on_the_surface_avoid_the_spheres_and_keep_the_budget():
    for with_obst in (False, True):
        fw = world(with_obst)
        a = mp.default_settings()
        start = torch.as_tensor(fw.start, dtype=torch.float32)
        mu = torch.rand(len(FIG.pts))
        budget = 5.2
        fns = {'rw': ms.random_walk_fn(fw, budget, 0, n_points=256),
               'lawn': ms.lawnmower_fn(fw, budget, 3),
               'gpgoal': ms.gp_goal_fn(fw, budget, 0),
               'tsp': ms.tsp_fn(fw, budget, 0, 12),
               'tsp_fill': ms.tsp_fn(fw, budget, 0, 12, fill=True)}
        for name, fn in fns.items():
            st = torch.as_tensor(fn.start, dtype=torch.float32) if hasattr(fn, 'start') else start
            path = None
            for r in range(2):
                st_r = st if r == 0 else path[-1]
                path = fn(r, st_r, mu, mu=mu, sd=None) if getattr(fn, 'wants_belief', False) else fn(r, st_r, mu)
                assert on_surface(fw, path), (with_obst, name)
                if with_obst:
                    assert fo.path_stats(path.double().numpy(), fw.spheres)['pen_max'] == 0.0, (name, r)
                if name in ('rw', 'gpgoal', 'tsp_fill'):
                    assert mp.path_length(path) <= budget * ss.S_UNIT * 1.02, (name, mp.path_length(path))
        rays = ms.ray_curves(fw, start, 8, budget)
        assert rays.shape == (8, mp.N_POINTS, 3) and all(on_surface(fw, c) for c in rays)
        if with_obst:
            assert all(fo.path_stats(c.double().numpy(), fw.spheres)['pen_max'] == 0.0 for c in rays)


def test_guarantee_clear_moves_a_path_through_a_sphere():
    fw = world(True)
    c = fw.spheres.centers[0]
    a, b = c - 0.2 * np.array([1.0, 0.0, 0.0]), c + 0.2 * np.array([1.0, 0.0, 0.0])
    path = torch.as_tensor(fw.project(fo.densify(np.stack([a, b]), 0.004))[0], dtype=torch.float32)
    # the straight chord through the middle of the sphere is not collision free ...
    fw2 = ms.FigureWorld(FIG, 'cpu')            # (a world without the cut-out projects through the sphere)
    path = torch.as_tensor(fw2.project(fo.densify(np.stack([a, b]), 0.004))[0], dtype=torch.float32)
    assert fo.path_stats(path.numpy(), fw.spheres)['pen_max'] > 0.01
    fixed, used = ms.guarantee_clear_surface(fw, path)
    assert used == 1.0 and fo.path_stats(fixed.numpy(), fw.spheres)['pen_max'] == 0.0
    assert on_surface(fw, fixed)


def test_mission_on_a_figure_with_and_without_obstacles():
    for with_obst in (False, True):
        fw = world(with_obst)
        ee = p3.Ergodic3D(4)
        a = mp.default_settings(ak_fit_iters=3)
        evl = ms.EvaluatorFigure(fw, ee, 'cpu', fw.spheres)
        rows = []

        def on_round(r, belief, segments, diag):
            rows.append(evl.round_metrics(torch.cat(segments), segments[-1], None, belief, diag)[0])

        B = torch.as_tensor(mp.bspline_basis_matrix(mp.NXI, mp.N_POINTS, mp.DEGREE), dtype=torch.float32)
        segs, _ = ms.run_mission_surface(
            't', fw, 'rbf', None, None, ee, B, a, 'cpu', 2, 2, 0, [1.0, 0.05], 0, on_round=on_round,
            path_fn=ms.gp_goal_fn(fw, 3.0, 0))
        assert len(segs) == 2 and np.isfinite(rows[-1]['E_truth']) and rows[-1]['n_obs'] > 0
        assert on_surface(fw, torch.cat(segs))
        if with_obst:
            assert all(r['obs_pen_max'] == 0.0 and r['seg_obs_pen_max'] == 0.0 for r in rows)
            assert all(k in rows[0] for k in ('E_truth_free', 'swept06_free', 'obs_in_frac'))
        # SVGD-refined candidates (rays + TSVEC surface solver, 3 iterations): selection, snap, clearance
        surf = fw.surface_index
        sph = {} if fw.spheres is None else dict(sphere_centers=fw.spheres.centers, sphere_r_eff=fw.spheres.r_eff,
                                                 w_obstacle=1000.0)
        bs = p3.SolverBatch3D(ss.TsvecSurfaceSvgd(B.numpy(), surf, K=4, device='cpu', **sph))
        rows.clear()
        segs, _ = ms.run_mission_surface(
            't', fw, 'rbf', None, bs, ee, B, a, 'cpu', 2, 3, 3, [1.0, 0.05], 0, on_round=on_round,
            init_fn=ms.ray_init_fn(fw, 3, 4.0))
        assert on_surface(fw, torch.cat(segs))
        if with_obst:
            assert all(r['obs_pen_max'] == 0.0 for r in rows)
            assert all(k in rows[0] for k in ('obs_viol_ref', 'obs_fallback'))
