r"""
surface_solver3d.py
===================
The TSVEC-SVGD and Adam-SVGD of `plane3d.py` on an ARBITRARY triangle-mesh surface (the figures of
`run_exploration_comparison_3d_figures.py`) instead of a plane. Everything except the domain terms
is inherited unchanged from `plane3d.TsvecSvgd3D` (smoothness, 3D cube Fourier ergodic residual with
its analytic Jacobian, relative Levenberg-Marquardt damping, per-timestep RBF kernel, plane units
= world / `S_UNIT`):

  * Surface attachment (Li et al.'s V_f for a mesh): r = sqrt(w_surface) * ((X_t - p_t) . n_t) / s with
    p_t the nearest point of the dense lit-surface samples and n_t its outward normal (the nearest
    point is a frozen reference, so dr/dX = sqrt(w_surface) n_t / s -- the same trick as
    `mesh_alignment.TrimeshSDF`). For a plane this is exactly the plane SDF residual.
  * No patch-edge boundary term and no parameter clip: the lit surface is a point set, the
    attachment keeps the curve on it.
  * Optional obstacle hinge on 3D SPHERES (centres on the surface): r = sqrt(w_obstacle) *
    max(R_eff - |X_t - c|, 0) / s per curve point and sphere (same hinge-squared penalty as the 2D
    and the plane versions).
"""
import types

import numpy as np
import torch

import plane3d as p3

#: length unit of the comparison: the side of the plane patch (plane units = world / S_UNIT)
S_UNIT = p3.Plane('flat').s


class SurfaceIndex:
    """Dense samples of the lit side of a figure on the solver's device: nearest-point queries
    (chunked brute force on the GPU) returning the nearest sample and its outward normal."""

    def __init__(self, pts, nrm, device, chunk=2048):
        self.device = torch.device(device)
        self.pts = torch.as_tensor(np.asarray(pts), dtype=torch.float32, device=self.device)
        self.nrm = torch.as_tensor(np.asarray(nrm), dtype=torch.float32, device=self.device)
        self.chunk = chunk

    @torch.no_grad()
    def nearest(self, X):
        """X (..., 3) -> (nearest point (..., 3), its normal (..., 3)), no gradient."""
        shape = X.shape
        q = X.detach().reshape(-1, 3).to(self.pts.dtype)
        idx = torch.cat([torch.cdist(q[i:i + self.chunk], self.pts).argmin(dim=1)
                         for i in range(0, q.shape[0], self.chunk)])
        return self.pts[idx].reshape(shape).to(X.dtype), self.nrm[idx].reshape(shape).to(X.dtype)


def _shim_plane():
    """Stand-in for the `Plane` the parent constructor wants (only its shape-independent fields)."""
    return types.SimpleNamespace(s=S_UNIT, o=np.zeros(3), c=np.zeros(3), n=np.array([0.0, 0.0, 1.0]),
                                 E=np.eye(2, 3))


class TsvecSurfaceSvgd(p3.TsvecSvgd3D):
    """`plane3d.TsvecSvgd3D` with the attachment to a mesh surface (`SurfaceIndex`) and optional
    obstacle spheres `(centers (M, 3) world, r_eff world)` instead of the plane / patch terms."""

    def __init__(self, B, surface, K=p3.K_DEFAULT, device='cpu', dtype=torch.float32,
                 w_smooth=p3.W_SMOOTH, w_ergodic=p3.W_ERGODIC, w_surface=p3.W_PLANE, beta=1.0,
                 damping=p3.LM_DAMPING, sphere_centers=None, sphere_r_eff=0.0, w_obstacle=0.0):
        super().__init__(B, _shim_plane(), K=K, device=device, dtype=dtype, w_smooth=w_smooth,
                         w_ergodic=w_ergodic, w_boundary=0.0, w_plane=w_surface, beta=beta,
                         damping=damping)
        self.surface = surface
        self.w_obstacle, self.sph_c, self.sph_r = 0.0, None, float(sphere_r_eff)
        if sphere_centers is not None and len(sphere_centers) > 0 and w_obstacle > 0.0:
            self.w_obstacle = float(w_obstacle) * beta
            self.sph_c = torch.as_tensor(np.asarray(sphere_centers), dtype=dtype, device=self.device)

    def clip(self, P):
        return P

    def residual_and_J(self, P, phi_k):
        """P (N, nxi, 3) -> r (N, R), J = dr/dP (N, R, nxi*3)."""
        import math
        N = P.shape[0]
        X = self.render(P)
        T = X.shape[1]
        r_s = (self.w_smooth ** 0.5 / self.s) * torch.einsum('ts,nsd->ntd', self.A, X).reshape(N, -1)
        J_s = self.J_s.unsqueeze(0).expand(N, -1, -1)
        arg = math.pi * X.unsqueeze(1) * self.k_idx.view(1, -1, 1, 3)
        cs, sn = torch.cos(arg), torch.sin(arg)
        c = cs.prod(-1).mean(-1)
        w_e = torch.sqrt(self.w_ergodic * self.Lambda)
        r_e = w_e * (c - phi_k)
        others = torch.stack([cs[..., 1] * cs[..., 2], cs[..., 0] * cs[..., 2],
                              cs[..., 0] * cs[..., 1]], dim=-1)
        dc = (-math.pi / T) * self.k_idx.view(1, -1, 1, 3) * sn * others
        J_e = w_e.view(1, -1, 1) * torch.einsum('nstd,ti->nsid', dc, self.B).reshape(N, -1, self.nxi * 3)
        # attachment to the nearest lit-surface sample (frozen reference point and normal)
        near_p, near_n = self.surface.nearest(X)
        sp = self.w_plane ** 0.5 / self.s
        r_p = sp * ((X - near_p) * near_n).sum(-1)
        J_p = self._pointwise_J((sp * near_n).unsqueeze(2))
        r_parts, J_parts = [r_s, r_e, r_p], [J_s, J_e, J_p]
        if self.w_obstacle > 0.0:
            so = self.w_obstacle ** 0.5
            d = X.unsqueeze(2) - self.sph_c.view(1, 1, -1, 3)                  # (N, T, M, 3)
            dist = d.norm(dim=-1).clamp(min=1e-9)
            viol = torch.clamp(self.sph_r - dist, min=0.0)
            r_parts.append((so / self.s) * viol.reshape(N, -1))
            g = -((so / self.s) * (viol > 0).to(X.dtype) / dist).unsqueeze(-1) * d
            J_parts.append(self._pointwise_J(g))
        return torch.cat(r_parts, dim=1), torch.cat(J_parts, dim=1), X


class AdamSurfaceSvgd(p3.AdamSvgd3D):
    """`plane3d.AdamSvgd3D` (Liu & Wang's SVGD with Adam, energy of `TsvecSurfaceSvgd`)."""

    def __init__(self, B, surface, K=p3.K_DEFAULT, device='cpu', beta=p3.ADAM_BETA, lr=p3.ADAM_LR,
                 sphere_centers=None, sphere_r_eff=0.0, w_obstacle=0.0):
        self.energy = TsvecSurfaceSvgd(B, surface, K=K, device=device, beta=beta,
                                       sphere_centers=sphere_centers, sphere_r_eff=sphere_r_eff,
                                       w_obstacle=w_obstacle)
        self.device, self.lr, self.s = self.energy.device, lr, S_UNIT
