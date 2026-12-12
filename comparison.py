# -*- coding: utf-8 -*-
"""
comparison.py - distances between the (deformed) atlas and the subject head mesh, colormaps.

@author: Anis Meysami
"""
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from deformation import SurfaceSampler, face_normals, vertex_areas


def surface_distance(Q, V, F):
    """Signed distance from points Q to the surface (V, F): + outside, - inside."""
    Q = np.asarray(Q, float)
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)),
                            o3d.core.Tensor(np.asarray(F, np.uint32)))
        r = scene.compute_closest_points(o3d.core.Tensor(Q.astype(np.float32)))
        C = r["points"].numpy().astype(float)
        N = r["primitive_normals"].numpy().astype(float)
    except Exception:
        sampler = SurfaceSampler(V, F, n=400000, seed=1)
        S = sampler.positions(V)
        fn = face_normals(V, F)[sampler.fi]
        _, idx = cKDTree(S).query(Q)
        C, N = S[idx], fn[idx]
    d = np.linalg.norm(Q - C, axis=1)
    sgn = np.sign(np.einsum("ij,ij->i", Q - C, N))
    sgn[sgn == 0] = 1.0
    return d * sgn


def crop_mesh_near(V, F, ref_pts, max_dist):
    """Keep the triangles whose 3 vertices are within max_dist of ref_pts."""
    d, _ = cKDTree(ref_pts).query(V, distance_upper_bound=max_dist)
    keep_f = np.isfinite(d)[F].all(axis=1)
    F2 = F[keep_f]
    used = np.unique(F2)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    return V[used], remap[F2]


def distance_stats(d, w=None):
    """Area-weighted statistics of a signed distance field."""
    a = np.abs(d)
    w = np.ones_like(a) if w is None else w
    w = w / w.sum()
    order = np.argsort(a)
    cw = np.cumsum(w[order])
    q = lambda p: float(a[order][min(np.searchsorted(cw, p), len(a) - 1)])
    return dict(mean_abs=float(np.sum(w * a)), rms=float(np.sqrt(np.sum(w * a ** 2))),
                median=q(0.5), p95=q(0.95), max=float(a.max()), mean_signed=float(np.sum(w * d)))


def compare_atlas_with_head(atlas_rigid_V, atlas_def_V, F, head_V, head_F, points, region_mm=40.0):
    """Distances FROM the atlas TO the head mesh (the head's face / neck never enter),
    for the rigid and the deformed atlas, near the points and over the whole atlas."""
    d_rig = surface_distance(atlas_rigid_V, head_V, head_F)
    d_def = surface_distance(atlas_def_V, head_V, head_F)
    near = cKDTree(points).query(atlas_def_V)[0] <= region_mm
    w = vertex_areas(atlas_def_V, F)
    out = {"d_rigid": d_rig, "d_def": d_def, "near_mask": near, "near_frac": float(w[near].sum() / w.sum())}
    for name, m in (("near", near), ("all", np.ones(len(near), bool))):
        if m.sum() > 0:
            out[f"rigid_{name}"] = distance_stats(d_rig[m], w[m])
            out[f"def_{name}"] = distance_stats(d_def[m], w[m])
    return out


def colormap(t):
    """blue -> cyan -> yellow -> red, t in [0, 1]."""
    t = np.clip(t, 0, 1)[:, None]
    c0, c1, c2, c3 = (np.array(c) for c in ([0.15, 0.3, 0.9], [0.1, 0.85, 0.9], [0.95, 0.9, 0.15], [0.9, 0.15, 0.1]))
    return np.where(t < 1 / 3, c0 + (c1 - c0) * (t * 3),
           np.where(t < 2 / 3, c1 + (c2 - c1) * (t * 3 - 1), c2 + (c3 - c2) * (t * 3 - 2)))


def diverging_colormap(d, clim):
    """signed distance -> blue (inside) / white (0) / red (outside)."""
    t = np.clip(d / max(clim, 1e-6), -1, 1)[:, None]
    blue, white, red = np.array([0.15, 0.35, 0.95]), np.array([0.95, 0.95, 0.95]), np.array([0.9, 0.15, 0.1])
    return np.where(t < 0, white + (blue - white) * (-t), white + (red - white) * t)
