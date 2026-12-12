# -*- coding: utf-8 -*-
"""
deformation.py - non-rigid deformation of an ATLAS head surface onto the subject points.

Stage A: affine ICP (head size / shape).
Stage B: Laplacian (bending-energy) non-rigid ICP, coarse to fine.
The resulting warp can also be applied to the atlas tetra volume (harmonic interpolation).

@author: Anis Meysami
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, cg, LinearOperator
from scipy.spatial import cKDTree


# Mesh helpers
def vertex_areas(V, F):
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    w = np.zeros(len(V))
    for k in range(3):
        np.add.at(w, F[:, k], a / 3.0)
    return np.maximum(w, 1e-12)


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def voxel_downsample(pts, voxel):
    """Average the points in each voxel ."""
    keys = np.floor((pts - pts.min(0)) / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    out = np.zeros((n, 3))
    np.add.at(out, inv, pts)
    return out / np.bincount(inv, minlength=n)[:, None]


def graph_adjacency(edges, n):
    e = np.vstack([edges, edges[:, ::-1]])
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A.data[:] = 1.0
    return A


def cotangent_laplacian(V, F):
    """Cotangent Laplacian C; with M = vertex areas, U^T C^T M^-1 C U is the bending energy."""
    n = len(V)
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u = V[F[:, a]] - V[F[:, c]]
        v = V[F[:, b]] - V[F[:, c]]
        cot = np.sum(u * v, axis=1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12)
        cot = np.clip(cot, -10.0, 10.0)
        rows += [F[:, a], F[:, b]]
        cols += [F[:, b], F[:, a]]
        vals += [0.5 * cot, 0.5 * cot]
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()


class SurfaceSampler:

    def __init__(self, V, F, n=150000, seed=0):
        rng = np.random.default_rng(seed)
        tri = V[F]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        self.fi = rng.choice(len(F), n, p=area / area.sum())
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        self.bary = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
        self.F = F

    def positions(self, V):
        return np.einsum("nk,nkj->nj", self.bary, V[self.F[self.fi]])


def flipped_triangles(V0, V1, F):
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
    return int(np.sum(np.einsum("ij,ij->i", n0, n1) <= 0))


def inverted_tets(X0, X1, T, min_quality=1e-3):
    """Tetrahedra whose orientation flips (degenerate slivers ignored)."""
    def vol(X):
        a, b, c, d = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]], X[T[:, 3]]
        return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    v0, v1 = vol(X0), vol(X1)
    e = np.max([np.linalg.norm(X0[T[:, i]] - X0[T[:, j]], axis=1)
                for i in range(4) for j in range(i + 1, 4)], axis=0)
    ok = np.abs(v0) / np.maximum(e, 1e-12) ** 3 > min_quality
    return int(np.sum((np.sign(v0) != np.sign(v1)) & ok))


# Warp

class LaplacianWarp:
    """Affine map followed by a displacement U of every atlas surface vertex.
    Volume nodes: affine map, then U spread inside the head by harmonic interpolation."""

    def __init__(self, V_ref, A, t, U):
        self.V_ref, self.A, self.t, self.U = V_ref, A, t, U

    def apply(self, X, tets=None):
        X = np.asarray(X, dtype=np.float64)
        X_aff = X @ self.A.T + self.t
        tree = cKDTree(self.V_ref)
        d, idx = tree.query(X)
        on_surf = d < 1e-6 * (1.0 + np.abs(self.V_ref).max())
        U = np.zeros_like(X)
        U[on_surf] = self.U[idx[on_surf]]
        inner = np.where(~on_surf)[0]
        if len(inner) == 0:
            return X_aff + U

        # first guess inside: inverse-distance average of the nearest surface displacements
        dd, nn = tree.query(X[inner], k=8)
        w = 1.0 / np.maximum(dd, 1e-6) ** 2
        U[inner] = np.einsum("ik,ikj->ij", w, self.U[nn]) / w.sum(axis=1, keepdims=True)
        if tets is None:
            return X_aff + U

        # harmonic interpolation on the tetra graph: L_ii U_i = -L_ib U_b
        T = np.asarray(tets, int)
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        A = graph_adjacency(np.vstack([T[:, list(p)] for p in pairs]), len(X))
        Lg = (sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsr()
        bnd = np.where(on_surf)[0]
        L_ii = Lg[inner][:, inner].tocsr()
        rhs = -(Lg[inner][:, bnd] @ U[bnd])
        jacobi = sp.diags(1.0 / np.maximum(L_ii.diagonal(), 1e-12))
        for c in range(3):
            U[inner, c], _ = cg(L_ii, rhs[:, c], x0=U[inner, c], M=jacobi, maxiter=3000)
        return X_aff + U


def _solve_similarity(Q, P, s_min=0.85, s_max=1.15):
    """Rotation + ONE uniform scale + translation mapping Q onto P (Umeyama)."""
    qc, pc = Q.mean(0), P.mean(0)
    Qc, Pc = Q - qc, P - pc
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.clip(np.trace(np.diag(S) @ D) / np.sum(Qc ** 2), s_min, s_max))
    A = s * R
    return A, pc - A @ qc


def offset_points_inward(P, V, F, offsets):
    """Move each point `offsets[i]` mm inward along the surface normal of (V, F) at its
    closest point: from the top of a marker holder down to the scalp."""
    sampler = SurfaceSampler(V, F, n=150000, seed=2)
    S = sampler.positions(V)
    N = face_normals(V, F)[sampler.fi]
    N *= np.sign(np.einsum("ij,ij->i", N, S - V.mean(0)))[:, None]       # make them point outward
    _, idx = cKDTree(S).query(P)
    return P - np.asarray(offsets, float)[:, None] * N[idx]


def _solve_affine(Q, P, mu):
    qc, pc = Q.mean(0), P.mean(0)
    Qc, Pc = Q - qc, P - pc
    lam = mu * np.trace(Qc.T @ Qc) / 3.0
    A = np.linalg.solve(Qc.T @ Qc + lam * np.eye(3), Qc.T @ Pc + lam * np.eye(3)).T
    U, s, Vt = np.linalg.svd(A)
    A = U @ np.diag(np.clip(s, 0.75, 1.33)) @ Vt          
    return A, pc - A @ qc



# Main entry

def deform_atlas_to_points(V, F, target_pts, use_affine=True, affine_reg=1.0,
                           sigma=30.0, stiffness=0.05, max_disp=20.0,
                           n_levels=3, iters_per_level=6, reject_dist=40.0, progress=None,
                           scale_mode=None, point_offsets=None):
    say = progress or (lambda s: None)
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    V0 = V.copy()

    if scale_mode is None:
        scale_mode = "affine" if use_affine else "none"
    P = np.asarray(target_pts, float)
    if point_offsets is not None and np.any(np.asarray(point_offsets) != 0):
        P = offset_points_inward(P, V, F, point_offsets)
        say(f"Points moved inward by {np.median(point_offsets):.1f} mm (median) to the scalp")
    vox = 2.0
    Pd = voxel_downsample(P, vox)
    while len(Pd) > 4000:
        vox *= 1.3
        Pd = voxel_downsample(P, vox)

    sampler = SurfaceSampler(V, F)

    def residuals(Vc):
        return cKDTree(sampler.positions(Vc)).query(P)[0]

    def rms(d):
        return float(np.sqrt(np.mean(d ** 2)))

    d0 = residuals(V)
    if np.mean(d0 < reject_dist) < 0.5:
        raise ValueError(
            f"Only {100 * np.mean(d0 < reject_dist):.0f}% of the points are within {reject_dist:.0f} mm "
            f"of the atlas (median {np.median(d0):.0f} mm). The atlas alignment failed.")
    stats = {"rmse_rigid": rms(d0), "mean_rigid": float(d0.mean())}
    say(f"Atlas rigid start: RMSE {stats['rmse_rigid']:.2f} mm")

    # ---------------- Stage A: affine ICP ----------------
    A_tot, t_tot = np.eye(3), np.zeros(3)
    if scale_mode in ("affine", "uniform"):
        for _ in range(25):
            S = sampler.positions(V)
            d, idx = cKDTree(S).query(Pd)
            Q = S[idx]
            k = (d <= np.quantile(d, 0.9)) & (d < reject_dist)
            if scale_mode == "uniform":
                A, t = _solve_similarity(Q[k], Pd[k])
            else:
                A, t = _solve_affine(Q[k], Pd[k], affine_reg)
            V = V @ A.T + t
            A_tot, t_tot = A @ A_tot, A @ t_tot + t
            if np.abs(A - np.eye(3)).max() < 1e-4 and np.linalg.norm(t) < 1e-3:
                break
        stats["rmse_affine"] = rms(residuals(V))
        stats["affine_scales"] = np.linalg.svd(A_tot, compute_uv=False).tolist()
        stats["scale_mode"] = scale_mode
        say(f"{scale_mode.capitalize()} stage: RMSE {stats['rmse_affine']:.2f} mm, scales {np.round(stats['affine_scales'], 3)}")

    # ---------------- Stage B: Laplacian non-rigid ICP ----------------
    #   sum_i |b_i (V_aff + U) - p_i|^2  +  alpha * bending(U)  +  beta * |U|^2
    V_aff = V.copy()
    n = len(V)
    C = cotangent_laplacian(V_aff, F)
    area = vertex_areas(V_aff, F)
    K_bend = (C.T @ sp.diags(1.0 / area) @ C).tocsr()
    rho = len(Pd) / area.sum()
    beta = stiffness * rho

    lengths = [sigma * (2.0 ** ((n_levels - 1 - l) / max(1, n_levels - 1))) for l in range(n_levels)]
    U = np.zeros_like(V)
    for li, ell in enumerate(lengths):
        R = (beta * ell ** 4 * K_bend + beta * sp.diags(area)).tocsr()
        lu = None
        for _ in range(iters_per_level):
            S = sampler.positions(V_aff + U)
            d, idx = cKDTree(S).query(Pd)
            k = (d <= np.quantile(d, 0.95)) & (d < reject_dist)
            idx = idx[k]
            D = Pd[k] - S[idx]
            mag = np.linalg.norm(D, axis=1, keepdims=True)
            D = D * np.minimum(1.0, max_disp / np.maximum(mag, 1e-9))
            target = S[idx] + D
            rows = np.repeat(np.arange(len(idx)), 3)
            B = sp.csr_matrix((sampler.bary[idx].ravel(), (rows, F[sampler.fi[idx]].ravel())),
                              shape=(len(idx), n))
            M = (B.T @ B + R).tocsc()
            rhs = np.asarray(B.T @ (target - B @ V_aff))
            if lu is None:
                lu = splu(M)                         # factorize once per level
                U = lu.solve(rhs)
            else:                                    # then PCG warm-started from U
                pre = LinearOperator(M.shape, matvec=lu.solve)
                for c in range(3):
                    U[:, c], _ = cg(M, rhs[:, c], x0=U[:, c], M=pre, maxiter=200)
            if float(np.median(np.linalg.norm(D, axis=1))) < 0.05:
                break
        say(f"Non-rigid level {li + 1}/{len(lengths)} (length {ell:.0f} mm): "
            f"RMSE {rms(residuals(V_aff + U)):.2f} mm")

    V = V_aff + U
    stats["target_points"] = P                       # what the atlas was fitted to
    d2 = residuals(V)
    disp = np.linalg.norm(V - V0, axis=1)
    stats.update(rmse_final=rms(d2), mean_final=float(d2.mean()), p95_final=float(np.quantile(d2, 0.95)),
                 max_vertex_disp=float(disp.max()), flipped_triangles=flipped_triangles(V0, V, F))
    return V, LaplacianWarp(V0, A_tot, t_tot, U), stats
