# -*- coding: utf-8 -*-
"""
alignment.py - fully automatic rigid alignment of the reconstructed points to a head mesh.
@author: Anis Meysami
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation



# Transform  x -> x @ A.T + t   (A is a rotation, possibly times a reflection)

@dataclass
class Transform:
    A: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, X):
        return np.asarray(X, float) @ self.A.T + self.t

    def inverse(self):
        Ai = np.linalg.inv(self.A)
        return Transform(Ai, -Ai @ self.t)

    def then(self, other):
        """First self, then other."""
        return Transform(other.A @ self.A, other.A @ self.t + other.t)

    @property
    def is_reflection(self):
        return np.linalg.det(self.A) < 0

    def matrix4(self):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = self.A, self.t
        return M

    @staticmethod
    def mirror_x(center):
        """Reflection X -> -X about `center` (left-handed point clouds, e.g. from SfM)."""
        A = np.diag([-1.0, 1.0, 1.0])
        return Transform(A, np.asarray(center, float) - A @ np.asarray(center, float))


@dataclass
class AlignmentResult:
    transform: Transform            # original points -> mesh frame (includes mirror if any)
    rmse: float                     # trimmed RMSE of point-to-surface distances (90 % closest), mm
    history: list                   # RMSE of every iteration of the winning start
    n_coarse: int                   # iterations spent in the global search (sub-sampled points)
    n_refine: int                   # iterations spent in the refinement (all points)
    refine_start: int               # index in `history` where the refinement starts
    converged: bool
    tol: float
    mirrored: bool = False
    hint_ok: bool = True
    used_hints: bool = False
    n_starts: int = 0

    @property
    def n_iter(self):
        return self.n_coarse + self.n_refine

    def summary(self):
        s = (f"RMSE {self.rmse:.3f} mm | {self.n_iter} iterations "
             f"({self.n_coarse} coarse + {self.n_refine} fine) | ")
        s += (f"converged (dRMSE < {self.tol:g} mm)" if self.converged
              else f"NOT converged to {self.tol:g} mm")
        return s



# Geometry helpers
def fit_sphere(pts):
    """Least-squares sphere through the points -> center, radius."""
    A = np.hstack([2.0 * pts, np.ones((len(pts), 1))])
    b = np.sum(pts ** 2, axis=1)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    center = x[:3]
    return center, float(np.sqrt(max(x[3] + np.sum(center ** 2), 1e-6)))


def find_symmetry_normal(pts, center, n_samples=400):
    """Normal of the best mirror plane through `center` (points left <-> right)."""
    P = pts - center
    tree = cKDTree(P)
    idx = np.arange(n_samples, dtype=float)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - (idx / float(n_samples - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    normals = np.column_stack([np.cos(phi * idx) * r, y, np.sin(phi * idx) * r])
    best_err, best_n = np.inf, np.array([1.0, 0.0, 0.0])
    for n in normals:
        d, _ = tree.query(P - 2.0 * np.outer(P @ n, n))
        err = np.mean(np.sort(d)[: max(4, int(0.85 * len(d)))] ** 2)
        if err < best_err:
            best_err, best_n = err, n
    return best_n


def estimate_cap_basis(points):
    """Local frame of the cap: columns = (left-right normal, front-back, dome direction)."""
    c_cap, _ = fit_sphere(points)
    dome = points.mean(axis=0) - c_cap
    nd = np.linalg.norm(dome)
    dome = dome / nd if nd > 1e-8 else np.array([0.0, 0.0, 1.0])
    sym_n = find_symmetry_normal(points, c_cap)
    dome = dome - np.dot(dome, sym_n) * sym_n          # Gram-Schmidt
    dome /= np.linalg.norm(dome)
    y_dir = np.cross(dome, sym_n)
    y_dir /= np.linalg.norm(y_dir)
    return c_cap, np.column_stack([sym_n, y_dir, dome])


class ScalpSurface:
    """Dense samples (+ normals) of the whole mesh surface, and a mask of the cranium part
    (top + back; face, jaw and neck dropped) used for the coarse search."""

    def __init__(self, S, N, crop):
        self.S, self.N, self.crop = S, N, crop

    def cranium(self):
        return self.S[self.crop], self.N[self.crop]

    def near(self, P, radius):
        """Surface samples within `radius` mm of the points P (for the fine stage)."""
        d, _ = cKDTree(P).query(self.S, distance_upper_bound=radius)
        m = np.isfinite(d)
        if m.sum() < 100:
            return self.cranium()
        return self.S[m], self.N[m]


def extract_scalp_surface(V, F, n_samples=120000, seed=0):
    """Sample the mesh surface. Assumes the mesh frame: +X right, +Y front (nose), +Z up."""
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)),
                                  o3d.utility.Vector3iVector(np.asarray(F, np.int32)))
    m.compute_vertex_normals()
    o3d.utility.random.seed(seed)
    pcd = m.sample_points_uniformly(number_of_points=n_samples)
    verts, normals = np.asarray(pcd.points), np.asarray(pcd.normals)
    z_min, z_max = verts[:, 2].min(), verts[:, 2].max()
    y_min, y_max = verts[:, 1].min(), verts[:, 1].max()
    z_mid, y_mid = 0.5 * (z_min + z_max), 0.5 * (y_min + y_max)
    crop = (verts[:, 2] > z_mid) | ((verts[:, 1] < y_mid) & (verts[:, 2] > z_min + 0.25 * (z_max - z_min)))
    return ScalpSurface(verts, normals, crop)


def rotation_to_euler_deg(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return tuple(float(a) for a in Rotation.from_matrix(R).as_euler("XYZ", degrees=True))



# Point-to-plane ICP with convergence tracking
class _Start:
    """State of one start orientation: P = pts @ R.T + t."""

    def __init__(self, R, t):
        self.R, self.t = R, t
        self.history = []
        self.converged = False
        self.n_coarse = 0
        self.n_refine = 0
        self.hint_ok = True
        self.refine_start = 0


def _icp(start, pts, tree, S, N, n_iter, tol, trim=0.90, max_deg=5.0, max_mm=10.0, patience=3):
    """Run up to n_iter point-to-plane iterations on `start` (in place).

    Every step must LOWER the trimmed RMSE: a step that would increase it is halved
    (up to 8 times). The run stops when the RMSE drops by less than `tol` in
    `patience` iterations in a row, or when no step can lower it any more (a minimum). This makes the
    RMSE curve monotone, so it cannot oscillate. Returns the number of steps taken."""

    def evaluate(R, t):
        # distance to the SURFACE: offset along the normal of the closest surface sample
        # (distance to the sample itself would add the sampling spacing as noise)
        P = pts @ R.T + t
        _, ii = tree.query(P)
        d = np.abs(np.einsum("ij,ij->i", P - S[ii], N[ii]))
        k = d <= np.quantile(d, trim)
        return P, ii, k, float(np.sqrt(np.mean(d[k] ** 2)))

    P, ii, k, rmse = evaluate(start.R, start.t)
    start.history.append(rmse)
    steps = 0
    small = 0                                   # consecutive iterations with a drop < tol
    while steps < n_iter:
        # linearised residual r = w . ((a - p) x n) + t . n - (q - a) . n
        A, Q, Nk = P[k], S[ii[k]], N[ii[k]]
        b = np.sum((Q - A) * Nk, axis=1)
        pivot = A.mean(axis=0)
        J = np.hstack([np.cross(A - pivot, Nk), Nk])
        H = J.T @ J
        H += 1e-3 * np.trace(H) / 6.0 * np.eye(6)          # damping: no wild steps along flat directions
        x = np.linalg.solve(H, J.T @ b)
        ang = np.linalg.norm(x[:3])
        if ang > np.deg2rad(max_deg):
            x[:3] *= np.deg2rad(max_deg) / ang
        tn = np.linalg.norm(x[3:])
        if tn > max_mm:
            x[3:] *= max_mm / tn

        accepted = False
        for _ in range(9):                                   # backtracking line search
            dR = Rotation.from_rotvec(x[:3]).as_matrix()
            R_new = dR @ start.R
            t_new = (start.t - pivot) @ dR.T + pivot + x[3:]
            P_new, ii_new, k_new, rmse_new = evaluate(R_new, t_new)
            if rmse_new <= rmse:
                accepted = True
                break
            x = 0.5 * x
        if not accepted:                                     # no step lowers the RMSE: minimum
            start.converged = True
            break
        start.R, start.t = R_new, t_new
        P, ii, k = P_new, ii_new, k_new
        steps += 1
        start.history.append(rmse_new)
        drop, rmse = rmse - rmse_new, rmse_new
        small = small + 1 if drop < tol else 0
        if small >= patience:
            start.converged = True
            break
    return steps



# Main entry
def _search(pts, scalp, front_mask, back_mask, right_mask, tol, max_iter,
            n_starts=60, max_tilt_deg=35.0, max_ap_angle_deg=60.0,
            coarse_iters=30, n_refine_starts=3, coarse_points=2000, fine_radius=30.0, progress=None):
    say = progress or (lambda *_: None)
    pts = np.asarray(pts, np.float64)
    c_cap, B_cap = estimate_cap_basis(pts)
    sym_n, dome = B_cap[:, 0], B_cap[:, 2]
    has_front = front_mask is not None and np.any(front_mask)
    has_back = back_mask is not None and np.any(back_mask)
    has_right = right_mask is not None and np.any(right_mask)
    info = {"mirrored": False, "used_hints": bool(has_front or has_back or has_right)}

    # sign of the left-right axis from the hints
    signs = (1.0, -1.0)
    if has_right:
        s_r = np.sign((pts[right_mask].mean(0) - c_cap) @ sym_n) or 1.0
        signs = (s_r,)
        if has_front and (pts[front_mask].mean(0) - c_cap) @ np.cross(dome, s_r * sym_n) < 0:
            info["mirrored"] = True
    elif has_front:
        signs = (np.sign((pts[front_mask].mean(0) - c_cap) @ np.cross(dome, sym_n)) or 1.0,)

    S, N = scalp.cranium()                         # coarse search: cranium only (no face / neck)
    tree = cKDTree(S)
    cranium_center = S.mean(axis=0)

    # mesh axes: crown tilted ~25 deg backwards
    mesh_dome = np.array([0.0, -0.42, 0.91]); mesh_dome /= np.linalg.norm(mesh_dome)
    B_mesh = np.column_stack([[1.0, 0, 0], np.cross(mesh_dome, [1.0, 0, 0]), mesh_dome])

    rng = np.random.default_rng(42)
    axes = rng.normal(size=(n_starts, 3)); axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = np.deg2rad(max_tilt_deg) * (rng.random(n_starts) ** (1.0 / 3.0))
    perturbs = [np.eye(3)] + [Rotation.from_rotvec(a * g).as_matrix() for a, g in zip(axes, angles)]

    B_inits = []
    if has_front and has_back:
        ap = pts[front_mask].mean(0) - pts[back_mask].mean(0)
        y_p = ap - (ap @ dome) * dome
        y_p /= np.linalg.norm(y_p)
        x_p = np.cross(y_p, dome)
        B_inits.append(np.column_stack([x_p, y_p, dome]))
        info["mirrored"] = bool(has_right and (pts[right_mask].mean(0) - c_cap) @ x_p < 0)
    else:
        for sign in signs:
            x_p = sign * sym_n
            B_inits.append(np.column_stack([x_p, np.cross(dome, x_p), dome]))
    rots = [dR @ (B_mesh @ B.T) for B in B_inits for dR in perturbs]
    if has_front and has_back:                     # also try the crown straight up
        rots += [dR @ B_inits[0].T for dR in perturbs]

    # sub-sample for the global search; hint centroids move rigidly with the points
    if len(pts) > coarse_points:
        sub = pts[np.random.default_rng(0).choice(len(pts), coarse_points, replace=False)]
    else:
        sub = pts
    cen = {"all": pts.mean(0)}
    for name, m, ok in (("front", front_mask, has_front), ("back", back_mask, has_back),
                        ("right", right_mask, has_right)):
        if ok:
            cen[name] = pts[m].mean(0)
    cos_max = np.cos(np.deg2rad(max_ap_angle_deg))

    def hints_ok(st):
        c = {k: v @ st.R.T + st.t for k, v in cen.items()}
        ok = True
        if has_front and has_back:
            v = c["front"] - c["back"]
            ok &= v[1] / max(np.hypot(v[0], v[1]), 1e-9) > cos_max   # back -> front ~ +Y
        elif has_front:
            ok &= (c["front"] - c["all"])[1] > 0
        elif has_back:
            ok &= (c["back"] - c["all"])[1] < 0
        if has_right:
            ok &= (c["right"] - c["all"])[0] > 0                        # right fid at +X
        return bool(ok)

    # ---- stage 1: global search ----
    starts = []
    for i, R0 in enumerate(rots):
        t0 = cranium_center - c_cap @ R0.T
        t0[2] += S[:, 2].max() - (pts @ R0.T + t0)[:, 2].max()       # cap sits on the crown
        st = _Start(R0.copy(), t0)
        st.n_coarse = _icp(st, sub, tree, S, N, coarse_iters, tol)
        st.hint_ok = hints_ok(st)
        starts.append(st)
        if i % 10 == 0:
            say(f"Search: start {i + 1}/{len(rots)}")

    good = [s for s in starts if s.hint_ok]
    info["hint_ok"] = bool(good)
    pool = sorted(good or starts, key=lambda s: s.history[-1])[:n_refine_starts]

    # ---- stage 2: refinement with all points until the threshold ----
    best = None
    for j, st in enumerate(pool):
        say(f"Refining best start {j + 1}/{len(pool)} (threshold {tol:g} mm)")
        st.converged = False
        st.refine_start = len(st.history)
        # fine stage: the WHOLE surface near the points (a fixed crop can cut away the part
        # of the mesh under the lowest fiducials, e.g. on an atlas that is already cut)
        S_f, N_f = scalp.near(pts @ st.R.T + st.t, fine_radius)
        st.n_refine = _icp(st, pts, cKDTree(S_f), S_f, N_f, max(1, max_iter - st.n_coarse), tol)
        if info["hint_ok"] and not hints_ok(st):
            continue
        if best is None or st.history[-1] < best.history[-1]:
            best = st
    if best is None:                               # refinement drifted away from the hints
        best = pool[0]
    info["n_starts"] = len(rots)
    return best, info


def align_points_to_mesh(points, scalp, front_mask=None, back_mask=None, right_mask=None,
                         tol=1e-3, max_iter=500, allow_mirror=True, progress=None):
    """
    points : (N, 3) reconstructed points (any frame)
    scalp  : ScalpSurface of the target mesh (extract_scalp_surface)
    Returns AlignmentResult whose transform maps the ORIGINAL points into the mesh frame.
    If the hints are only satisfiable by a reflection (left-handed cloud), the points
    are mirrored automatically and the search is rerun.
    """
    pts = np.asarray(points, np.float64)
    pre = Transform()
    best, info = _search(pts, scalp, front_mask, back_mask, right_mask, tol, max_iter, progress=progress)
    mirrored = False
    if info["mirrored"] and allow_mirror:
        pre = Transform.mirror_x(pts.mean(0))
        mirrored = True
        if progress:
            progress("Points are a mirror image -> reflecting and searching again")
        best, info = _search(pre.apply(pts), scalp, front_mask, back_mask, right_mask, tol, max_iter,
                             progress=progress)
    T = pre.then(Transform(best.R, best.t))
    return AlignmentResult(transform=T, rmse=float(best.history[-1]), history=list(best.history),
                           n_coarse=best.n_coarse, n_refine=best.n_refine,
                           refine_start=best.refine_start, converged=best.converged,
                           tol=tol, mirrored=mirrored, hint_ok=info["hint_ok"],
                           used_hints=info["used_hints"], n_starts=info["n_starts"])
