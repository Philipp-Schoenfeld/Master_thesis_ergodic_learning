"""Unit tests for phase01_multisolver metrics, canonical baselines, analytic Jacobian,
and strict physical + topological obstacle checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from model_registry import (
    CHECKPOINTS_2D,
    DEFAULT_WALK_LEN,
    FROZEN_2D,
    make_linear_rays,
    make_random_walks,
)
from run_phase1_init_sensitivity import build_hard_obstacle_scenarios
from solver_adapters import (
    CANONICAL_BETA,
    compute_phi_k,
    ergodic_arclen_batch,
    ergodic_param_batch,
    obstacle_violation_batch,
    out_of_domain_frac_batch,
    path_length_batch,
    wall_crossing_batch,
)


class Phase01Tests(unittest.TestCase):
    def test_2d_checkpoints_exist(self):
        for name in ("dit630", "unet630", "old500", "lm1300", "selfsup"):
            self.assertTrue(CHECKPOINTS_2D[name].exists(), f"Missing checkpoint for {name}: {CHECKPOINTS_2D[name]}")

    def test_canonical_betas_match_benchmarks(self):
        self.assertEqual(CANONICAL_BETA["tsvec"], 1.0)
        self.assertEqual(CANONICAL_BETA["adam"], 100.0)

    def test_arclen_invariance_vs_param_sensitivity(self):
        """Non-uniform reparameterization of the same geometric path must leave E_arclen
        nearly invariant while shifting E_param significantly."""
        phi = np.zeros((64, 64), dtype=np.float32)
        phi[16:48, 16:48] = 1.0
        phi_k, k_idx, Lam = compute_phi_k(phi, K=10)

        t_unif = np.linspace(0.0, 1.0, 128)
        t_skew = t_unif ** 3
        c_unif = np.stack([0.1 + 0.8 * t_unif, 0.2 + 0.6 * t_unif], axis=-1)[None, :, :]
        c_skew = np.stack([0.1 + 0.8 * t_skew, 0.2 + 0.6 * t_skew], axis=-1)[None, :, :]

        ep_u = float(ergodic_param_batch(c_unif, phi_k, k_idx, Lam)[0])
        ep_s = float(ergodic_param_batch(c_skew, phi_k, k_idx, Lam)[0])
        ea_u = float(ergodic_arclen_batch(c_unif, phi_k, k_idx, Lam)[0])
        ea_s = float(ergodic_arclen_batch(c_skew, phi_k, k_idx, Lam)[0])

        self.assertAlmostEqual(ea_u, ea_s, delta=0.05)
        self.assertGreater(abs(ep_u - ep_s), 5.0)

    def test_ergodic_param_matches_torch_reference(self):
        from ergodic_energy_torch import W_ERGODIC, coeffs_from_points, make_k_grid, target_coeffs_from_grid

        rng = np.random.default_rng(7)
        phi = rng.random((32, 32)).astype(np.float32)
        curves = rng.uniform(0.05, 0.95, size=(4, 64, 2)).astype(np.float32)

        phi_k, k_idx, Lam = compute_phi_k(phi, K=10)
        got = ergodic_param_batch(curves, phi_k, k_idx, Lam)

        k_np, l_np = make_k_grid(10)
        kt = torch.as_tensor(k_np, dtype=torch.float64)
        lt = torch.as_tensor(l_np, dtype=torch.float64)
        pt = target_coeffs_from_grid(torch.as_tensor(phi, dtype=torch.float64), kt)
        ct = coeffs_from_points(torch.as_tensor(curves, dtype=torch.float64), kt)
        ref = (0.5 * W_ERGODIC * (lt * (ct - pt) ** 2).sum(dim=-1)).numpy()
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    def test_billiard_linear_rays_and_random_walk_lengths(self):
        start = np.array([0.25, 0.35], dtype=np.float32)
        rays = make_linear_rays(start, 6, 128, walk_len=DEFAULT_WALK_LEN)
        walks = make_random_walks(start, 6, 128, rng=np.random.default_rng(2), walk_len=3.5)
        np.testing.assert_allclose(rays[:, 0, :], np.broadcast_to(start, (6, 2)), atol=1e-5)
        np.testing.assert_allclose(walks[:, 0, :], np.broadcast_to(start, (6, 2)), atol=1e-5)
        # Billiard rays must achieve canonical walk_len (not short 0.75 stubs)
        ray_lens = path_length_batch(rays)
        self.assertGreater(float(ray_lens.min()), 5.0)
        walk_lens = path_length_batch(walks)
        self.assertGreater(float(walk_lens.min()), 2.8)

    def test_closed_obstacle_walls_detect_seam_and_topological_crossing(self):
        for sc in build_hard_obstacle_scenarios():
            pt = sc["start"].reshape(1, 1, 2)
            pen, _ = obstacle_violation_batch(pt, sc["obstacle"], use_physical_radius=True)
            self.assertEqual(float(pen[0]), 0.0, f"Start inside obstacle in {sc['name']}")

        # Direct straight crossing across narrow_gate wall (x=0.50, y=0.35) MUST be flagged by both checks
        sc_gate = build_hard_obstacle_scenarios()[0]
        t = np.linspace(0.0, 1.0, 128)
        cross_curve = np.stack([0.20 + 0.60 * t, np.full_like(t, 0.35)], axis=-1)[None, :, :]
        pen_phys, _ = obstacle_violation_batch(cross_curve, sc_gate["obstacle"], use_physical_radius=True)
        crossed = wall_crossing_batch(cross_curve, sc_gate["wall_segments"])
        self.assertGreater(float(pen_phys[0]), 0.03)
        self.assertTrue(bool(crossed[0]))

        # Detour through top gate (y=0.90) MUST be strictly feasible
        detour = np.array([[0.20, 0.30], [0.20, 0.90], [0.80, 0.90], [0.80, 0.30]], dtype=np.float32)[None, :, :]
        pen_det, _ = obstacle_violation_batch(detour, sc_gate["obstacle"], use_physical_radius=True)
        crossed_det = wall_crossing_batch(detour, sc_gate["wall_segments"])
        self.assertLessEqual(float(pen_det[0]), 1e-3)
        self.assertFalse(bool(crossed_det[0]))

    def test_out_of_domain_fraction(self):
        c = np.array([[[0.5, 0.5], [1.1, 0.5], [-0.1, 0.5], [0.5, 0.5]]], dtype=np.float32)
        self.assertAlmostEqual(float(out_of_domain_frac_batch(c)[0]), 0.5, places=6)

    def test_lawnmower_round_fn_obstacle_free(self):
        import sample_annealed_mission_overview as ov

        fn = ov.lawnmower_round_fn(5.0, 3)
        start = torch.tensor([0.06, 0.06], dtype=torch.float32)
        for r in range(3):
            seg = fn(r, start, None)
            self.assertEqual(seg.ndim, 2)
            self.assertEqual(seg.shape[1], 2)
            plen = float(path_length_batch(seg.detach().cpu().numpy()[None, :, :])[0])
            self.assertGreater(plen, 4.5)

    def test_tsvec_arclen_analytic_jacobian_and_residual_fn_parity(self):
        from common.tsvec_svgd import TsvecSvgd

        rng = np.random.default_rng(123)
        T = 12
        X0 = torch.tensor(rng.uniform(0.15, 0.85, size=(1, T, 2)), dtype=torch.float64)
        phi_k = torch.tensor(rng.uniform(-0.2, 0.2, size=(16,)), dtype=torch.float64)
        solver = TsvecSvgd(B=None, K=4, device="cpu", dtype=torch.float64, beta=1.0, arclen_weights=True)
        r0, J_analytic = solver._residual_and_dX(X0, phi_k)

        # Verify _residual_fn matches _residual_and_dX when arclen_weights=True
        r_fn = solver._residual_fn(phi_k)(X0[0].reshape(-1))
        torch.testing.assert_close(r0[0], r_fn, rtol=1e-6, atol=1e-6)

        eps = 1e-6
        J_fd = torch.zeros_like(J_analytic)
        for idx in range(T * 2):
            t_i, d_i = divmod(idx, 2)
            Xp, Xm = X0.clone(), X0.clone()
            Xp[0, t_i, d_i] += eps
            Xm[0, t_i, d_i] -= eps
            rp, _ = solver._residual_and_dX(Xp, phi_k)
            rm, _ = solver._residual_and_dX(Xm, phi_k)
            J_fd[0, :, idx] = (rp[0] - rm[0]) / (2.0 * eps)

        max_err = float((J_analytic - J_fd).abs().max())
        self.assertLess(max_err, 1e-5, f"Analytic arclen Jacobian mismatch: max_err={max_err}")

    def test_coeffs_arclen_torch_matches_tsvec_and_adapter(self):
        from common.tsvec_svgd import TsvecSvgd
        from ergodic_energy_torch import W_ERGODIC
        import sample_annealed_mission as sam

        rng = np.random.default_rng(42)
        T = 48
        curves_np = rng.uniform(0.05, 0.95, size=(4, T, 2)).astype(np.float64)
        phi = np.ones((32, 32), dtype=np.float32)
        phi_k, k_idx, Lam = compute_phi_k(phi, K=6)

        curves_t = torch.tensor(curves_np, dtype=torch.float64)
        k_t = torch.tensor(k_idx, dtype=torch.float64)
        c_sam = sam._coeffs_arclen_torch(curves_t, k_t)

        # Compare against TsvecSvgd._residual_and_dX(arclen_weights=True) with phi_k=0:
        # residual layout is [smooth ((T-2)*2), ergodic (len(Lam)), boundary (4*T)]
        solver = TsvecSvgd(B=None, K=6, device="cpu", dtype=torch.float64, beta=1.0, arclen_weights=True)
        r_zero, _ = solver._residual_and_dX(curves_t, torch.zeros_like(torch.tensor(phi_k, dtype=torch.float64)))
        off = (T - 2) * 2
        w_erg = torch.sqrt(solver.w_ergodic * solver.Lambda).unsqueeze(0)
        c_tsvec = r_zero[:, off : off + len(Lam)] / w_erg
        torch.testing.assert_close(c_sam, c_tsvec, rtol=1e-5, atol=1e-5)

        # Also check energy parity with solver_adapters.ergodic_arclen_batch
        Lam_t = torch.tensor(Lam, dtype=torch.float64)
        phi_t = torch.tensor(phi_k, dtype=torch.float64)
        e_sam = (0.5 * W_ERGODIC * (Lam_t * (c_sam - phi_t) ** 2).sum(dim=-1)).numpy()
        e_adapter = ergodic_arclen_batch(curves_np, phi_k, k_idx, Lam)
        np.testing.assert_allclose(e_sam, e_adapter, rtol=1e-5, atol=1e-5)

    def test_arclen_weights_passthrough_adam_and_batched_tsvec(self):
        from common.adam_svgd import AdamSvgd
        from obstacles import basis_torch
        from svgd_batched import BatchedTsvecSvgdTorch

        B = basis_torch(12, 32, 3, device="cpu")
        adam_on = AdamSvgd(B=None, K=4, device="cpu", dtype=torch.float64, arclen_weights=True)
        adam_off = AdamSvgd(B=None, K=4, device="cpu", dtype=torch.float64, arclen_weights=False)
        self.assertTrue(adam_on.energy.arclen_weights)
        self.assertFalse(adam_off.energy.arclen_weights)

        batched_on = BatchedTsvecSvgdTorch(B.numpy(), device="cpu", K=4, arclen_weights=True)
        batched_off = BatchedTsvecSvgdTorch(B.numpy(), device="cpu", K=4, arclen_weights=False)
        self.assertTrue(batched_on.arclen_weights)
        self.assertFalse(batched_off.arclen_weights)

        # Skewed-speed trajectory must produce different energies under arclen_weights on vs off
        t = torch.linspace(0.0, 1.0, 32, dtype=torch.float64)
        c_skew = torch.stack([0.1 + 0.8 * (t ** 3), 0.2 + 0.6 * (t ** 3)], dim=-1).unsqueeze(0)
        phi_k = torch.zeros(16, dtype=torch.float64)
        e_on, _ = adam_on.grad_energy(c_skew, phi_k)
        e_off, _ = adam_off.grad_energy(c_skew, phi_k)
        self.assertGreater(abs(float(e_on.item()) - float(e_off.item())), 1.0)

        # Verify BatchedTsvecSvgdTorch forwards arclen_weights=True vs False to different outputs
        out_on = batched_on.run(c_skew.numpy(), phi_k.numpy(), np.array([0.1, 0.2]), [0], n_iters=2, record=False)
        out_off = batched_off.run(c_skew.numpy(), phi_k.numpy(), np.array([0.1, 0.2]), [0], n_iters=2, record=False)
        self.assertGreater(float(np.abs(out_on["final_cps"] - out_off["final_cps"]).max()), 1e-4)

    def test_seg_budget_prefix_trimming_and_run_mission_cap(self):
        import sample_annealed_mission as sam
        from common.metrics import path_length
        from metrics_explore_exploit import ExploreExploitErgodic
        from obstacles import basis_torch
        from run_phase2_pilot import _mission_args
        from svgd_batched import BatchedTsvecSvgdTorch

        # 1. _trim_batch_for_selection caps every candidate to <= seg_budget and anchors start
        start = torch.tensor([0.15, 0.20], dtype=torch.float32)
        rays = torch.from_numpy(make_linear_rays(start.numpy(), 4, 64, walk_len=6.1))
        trimmed = sam._trim_batch_for_selection(rays, start, seg_budget=2.0)
        self.assertEqual(tuple(trimmed.shape), (4, 64, 2))
        for i in range(4):
            torch.testing.assert_close(trimmed[i, 0], start, atol=1e-4, rtol=1e-4)
            self.assertLessEqual(float(path_length(trimmed[i])), 2.0 + 1e-2)

        # 2. run_mission with seg_budget + select_arclen keeps every executed segment <= seg_budget + eps
        truth = torch.zeros((32, 32), dtype=torch.float32)
        truth[8:24, 8:24] = 1.0
        ee = ExploreExploitErgodic(K=10, device="cpu")
        B32 = basis_torch(25, 64, 5, device="cpu")
        bs = BatchedTsvecSvgdTorch(B32.numpy(), device="cpu", K=10, arclen_weights=True)
        args = _mission_args("rbf", "cpu")

        def init_fn(r, st, phi):
            return torch.from_numpy(make_linear_rays(st.detach().cpu().numpy(), 3, 64, walk_len=6.1))

        segs, _, _ = sam.run_mission(
            "test_budget", truth, planner=None, bs=bs, ee=ee, B32=B32, args=args,
            device="cpu", n_rounds=2, n_init=3, n_iters=2, kappas=[1.0, 0.5],
            start_pos=[0.2, 0.2], seed=0, init_fn=init_fn, seg_budget=2.0,
            select_arclen=True, select_prefix=True,
        )
        self.assertEqual(len(segs), 2)
        for seg in segs:
            self.assertLessEqual(float(path_length(seg)), 2.0 + 2e-2)

        # 3. With select_prefix=True and select_arclen=False, both init and final selection
        #    go through prefix trimming (2 calls/round = 4 total).
        from unittest import mock
        bs_plain = BatchedTsvecSvgdTorch(B32.numpy(), device="cpu", K=10, arclen_weights=False)
        with mock.patch.object(sam, "_trim_batch_for_selection",
                               wraps=sam._trim_batch_for_selection) as spy:
            segs, _, _ = sam.run_mission(
                "test_budget_plain", truth, planner=None, bs=bs_plain, ee=ee, B32=B32, args=args,
                device="cpu", n_rounds=2, n_init=3, n_iters=2, kappas=[1.0, 0.5],
                start_pos=[0.2, 0.2], seed=0, init_fn=init_fn, seg_budget=2.0,
                select_arclen=False, select_prefix=True,
            )
        self.assertEqual(spy.call_count, 4)
        for seg in segs:
            self.assertLessEqual(float(path_length(seg)), 2.0 + 2e-2)

        # 4. Degenerate zero-length candidate must still return shape (1, T, 2), and
        #    default run_mission (select_prefix=False) must bypass prefix trimming (preserving legacy budget5).
        degen = start.view(1, 1, 2).expand(1, 64, 2).clone()
        degen_trim = sam._trim_batch_for_selection(degen, start, seg_budget=2.0)
        self.assertEqual(tuple(degen_trim.shape), (1, 64, 2))
        with mock.patch.object(sam, "_trim_batch_for_selection",
                               wraps=sam._trim_batch_for_selection) as spy_off:
            sam.run_mission(
                "test_budget_legacy_sel", truth, planner=None, bs=bs_plain, ee=ee, B32=B32, args=args,
                device="cpu", n_rounds=1, n_init=3, n_iters=2, kappas=[1.0],
                start_pos=[0.2, 0.2], seed=0, init_fn=init_fn, seg_budget=2.0,
                select_arclen=False,
            )
        self.assertEqual(spy_off.call_count, 0)

        # 5. _place_scatter_labels must skip non-finite points cleanly without crashing matplotlib.
        import matplotlib.pyplot as plt
        from build_wp1_thesis_stats import _place_scatter_labels
        fig, ax = plt.subplots()
        _place_scatter_labels(ax, [(0.1, 2.0, "ok"), (float("nan"), 3.0, "bad_x"), (0.2, float("inf"), "bad_y")])
        _place_scatter_labels(ax, [(float("nan"), float("nan"), "all_bad")])
        plt.close(fig)

    def test_start_inpaint_auto_detected_without_flag(self):
        import torch.nn as nn
        from flow_matching_cond_particles_start import generate_particle_trajectories

        class _SpyInpaintModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("start_inpaint_flag", torch.ones(()))
                self.seen_x0 = []

            @property
            def start_inpaint(self) -> bool:
                return "start_inpaint_flag" in self._buffers

            def forward(self, x, t, particles, cond_drop_mask=None, start=None):
                self.seen_x0.append(x[:, 0, :].detach().clone())
                return torch.ones_like(x), None

        spy = _SpyInpaintModel()
        start = torch.tensor([0.23, 0.77], dtype=torch.float32)
        parts = torch.zeros((8, 3), dtype=torch.float32)
        # Do NOT pass inpaint_start=True — auto-detection from model.start_inpaint must engage!
        out, _ = generate_particle_trajectories(
            spy, parts, num_samples=2, nxi=6, nd=2, steps=4, device="cpu",
            cfg_weight=1.0, start=start,
        )
        self.assertEqual(len(spy.seen_x0), 4)
        for seen in spy.seen_x0:
            torch.testing.assert_close(seen, start.unsqueeze(0).expand_as(seen), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out[:, 0, :], start.unsqueeze(0).expand(2, 2), atol=1e-6, rtol=1e-6)

    def test_linear_L35_isolated_and_reference_stays_canonical(self):
        from run_phase1_init_sensitivity import (
            _build_reference_inits,
            _curves_sha1,
            _generate_init_curves,
            _projected_path_length_mean,
        )
        from solver_adapters import bspline_basis

        start = np.array([0.25, 0.35], dtype=np.float32)
        rng = np.random.default_rng(0)
        c35, _ = _generate_init_curves(
            "linear_L35", particles=torch.zeros((8, 3)), start=start, n_candidates=6,
            rng=rng, planners={}, device="cpu", walk_len=DEFAULT_WALK_LEN,
        )
        l35 = path_length_batch(c35)
        self.assertLess(float(l35.max()), 3.7)
        self.assertGreater(float(l35.min()), 3.0)

        # Reference rays MUST stay at DEFAULT_WALK_LEN (6.1), independent of linear_L35
        ref_inits = _build_reference_inits(start, 6, shape_idx=0, walk_len=DEFAULT_WALK_LEN)
        ref_ray_lens = path_length_batch(ref_inits[:12])
        self.assertGreater(float(ref_ray_lens.min()), 5.0)

        # Determinism of _curves_sha1 & projected length helper
        self.assertEqual(_curves_sha1(c35), _curves_sha1(c35.copy()))
        B = bspline_basis(25, 128, 5)
        proj_len = _projected_path_length_mean(c35, start, B)
        self.assertGreater(proj_len, 2.0)

    def test_phase2_panel_grid_and_wp1_helpers(self):
        import sqlite3
        import tempfile
        from build_wp1_thesis_stats import (
            holm_bonferroni,
            open_sqlite_ro_wal_safe,
            paired_wilcoxon_summary,
        )
        from run_phase2_pilot import _save_phase2_panels

        # 1. Holm-Bonferroni exact step-down check
        adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
        np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-9)

        # 2. Paired Wilcoxon drops unmatched keys and counts them
        ma = {("A", 0, 0): 1.0, ("B", 0, 0): 2.0, ("C", 0, 0): 3.0, ("ONLY_A", 0, 0): 9.0}
        mb = {("A", 0, 0): 2.0, ("B", 0, 0): 4.0, ("C", 0, 0): 6.0, ("ONLY_B", 0, 0): 8.0}
        st = paired_wilcoxon_summary(ma, mb)
        self.assertEqual(st["n_pairs"], 3)
        self.assertEqual(st["dropped_a"], 1)
        self.assertEqual(st["dropped_b"], 1)
        self.assertAlmostEqual(st["med_diff"], -2.0, places=6)

        # 3. WAL-safe read-only DB reads uncheckpointed WAL rows without mutating original
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "wal_test.db"
            wconn = sqlite3.connect(str(dbp))
            wconn.execute("PRAGMA journal_mode=WAL")
            wconn.execute("CREATE TABLE t (x INT)")
            wconn.execute("INSERT INTO t VALUES (1), (2), (3)")
            wconn.commit()
            # Keep writer connection open so rows stay in WAL sidecar
            with open_sqlite_ro_wal_safe(dbp) as rconn:
                got = [r[0] for r in rconn.execute("SELECT x FROM t ORDER BY x").fetchall()]
            wconn.close()
            self.assertEqual(got, [1, 2, 3])

            # 4. Panel grid helper writes a PNG cleanly
            shapes = [("A", np.ones((16, 16), dtype=np.float32)), ("B", np.ones((16, 16), dtype=np.float32))]
            pths = {
                ("A", "dit630"): np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32),
                ("A", "linear"): np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float32),
            }
            out_png = _save_phase2_panels(shapes, pths, ["linear", "dit630"], "Test", Path(td) / "panels.png")
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)

    def test_phase2_progress_checkpoint_and_resume_guards(self):
        import tempfile
        from run_phase2_pilot import (
            _load_progress_checkpoint,
            _pilot_config_fingerprint,
            _progress_path,
            _save_progress_checkpoint,
        )

        solvers = ["tsvec", "adam"]
        iters = {"tsvec": 40, "adam": 100}
        h1 = _pilot_config_fingerprint(
            n_rounds=5, n_init=10, cfm_steps=16, unet_model="old500",
            seg_budget=4.0, walk_len=6.1, solvers=solvers, iters_map=iters,
            arclen_weights=True, device="cuda",
        )
        h2 = _pilot_config_fingerprint(
            n_rounds=5, n_init=10, cfm_steps=16, unet_model="old500",
            seg_budget=5.0, walk_len=6.1, solvers=solvers, iters_map=iters,
            arclen_weights=True, device="cuda",
        )
        self.assertNotEqual(h1, h2)

        start = np.array([0.25, 0.75], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            ckpt = _progress_path(Path(td), "rbf", "A", 0)
            payload = {
                "config_hash": h1,
                "kernel": "rbf",
                "shape": "A",
                "variant": 0,
                "seed": 2000,
                "default_start": [0.25, 0.75],
                "rows": [{"m": i} for i in range(1 + len(solvers) * 4)],
                "per_round_rows": [{"r": i} for i in range((1 + len(solvers) * 4) * 5)],
                "panel_paths": {
                    f"{s}||{m}": [[0.1, 0.2], [0.3, 0.4]]
                    for s in solvers
                    for m in ("linear", "dit630", "old500", "selfsup")
                },
            }
            _save_progress_checkpoint(ckpt, payload)
            loaded = _load_progress_checkpoint(
                ckpt, cfg_hash=h1, kernel="rbf", sh_name="A", seed=2000,
                default_start=start, solvers=solvers, unet_model="old500", n_rounds=5, var=0,
            )
            self.assertIsNotNone(loaded)
            # Mismatched config hash, seed, start, shape, or corrupt JSON must return None
            self.assertIsNone(
                _load_progress_checkpoint(
                    ckpt, cfg_hash=h2, kernel="rbf", sh_name="A", seed=2000,
                    default_start=start, solvers=solvers, unet_model="old500", n_rounds=5, var=0,
                )
            )
            self.assertIsNone(
                _load_progress_checkpoint(
                    ckpt, cfg_hash=h1, kernel="rbf", sh_name="B", seed=2000,
                    default_start=start, solvers=solvers, unet_model="old500", n_rounds=5, var=0,
                )
            )
            self.assertIsNone(
                _load_progress_checkpoint(
                    ckpt, cfg_hash=h1, kernel="rbf", sh_name="A", seed=2001,
                    default_start=start, solvers=solvers, unet_model="old500", n_rounds=5, var=0,
                )
            )
            ckpt.write_text("{corrupt", encoding="utf-8")
            self.assertIsNone(
                _load_progress_checkpoint(
                    ckpt, cfg_hash=h1, kernel="rbf", sh_name="A", seed=2000,
                    default_start=start, solvers=solvers, unet_model="old500", n_rounds=5, var=0,
                )
            )


if __name__ == "__main__":
    unittest.main()
