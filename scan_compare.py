# -*- coding: utf-8 -*-
"""
scan_compare.py - compare the reconstructed (SfM) points with the 3-D scanner points.

Folder layout:
    <Folder>/
        3DScanPoints/          scanner points, one file (.xlsx / .csv / .txt / .json / .ply / .npy / .mat)
        ReconstructedPoints/   rec_points3d.xlsx (used for the SVD) + .ply (used for the head mesh)
        Mesh/                  (optional) head mesh, needed only for "Align to mesh"

Points are matched by fiducial label (fid0, fid1, ...). A label with several points
(e.g. the corners of a marker) is represented by the mean of its points.
The reconstructed points are aligned to the scanner points with a similarity
(scale + rotation + translation) SVD fit, then the Euclidean error per label is computed.

@author: Anis Meysami
"""
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

SCAN_ALIASES = ("3dscanpoints", "3scanpoints", "3dscanpoint", "3d_scan_points", "3dscan", "scanpoints",
                "scannerpoints", "scanner_points")
RECON_ALIASES = ("reconstructedpoints", "reconstructed_points", "reconstructedpoint")
MESH_ALIASES = ("mesh", "meshes")
POINT_EXT = (".xlsx", ".xlsm", ".xls", ".json", ".ply", ".csv", ".txt", ".xyz", ".npy", ".npz", ".mat")


class ScanFolderError(Exception):
    pass


# ==============================================================================
# Folder
# ==============================================================================
def _sub(folder, aliases):
    for entry in sorted(os.listdir(folder)):
        p = os.path.join(folder, entry)
        if os.path.isdir(p) and entry.lower().replace(" ", "").replace("-", "_") in aliases:
            return p
    return None


def _first_file(folder, ext):
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith(ext) and not f.startswith((".", "~$")))   # ~$ = Excel lock file
    return os.path.join(folder, files[0]) if files else None, len(files)


@dataclass
class ScanFolder:
    folder: str
    scan_file: str
    recon_file: str
    mesh_dir: str = None
    warnings: list = field(default_factory=list)

    @property
    def name(self):
        return os.path.basename(os.path.normpath(self.folder))


RECON_SVD_NAME = "rec_points3d"                      # Excel file used for the SVD alignment
RECON_SVD_EXT = (".xlsx", ".xlsm", ".xls", ".csv")


def find_recon_svd_file(recon_dir):
    """Points for the SVD: rec_points3d.xlsx (any case, also .xls/.csv), else any Excel file,
    else the .ply file (the .ply is always what is aligned to the head mesh)."""
    files = sorted(f for f in os.listdir(recon_dir) if not f.startswith((".", "~$")))
    named = [f for f in files if os.path.splitext(f)[0].lower() == RECON_SVD_NAME and f.lower().endswith(RECON_SVD_EXT)]
    excel = [f for f in files if f.lower().endswith((".xlsx", ".xlsm", ".xls"))]
    ply = [f for f in files if f.lower().endswith(".ply")]
    for group in (named, excel, ply):
        if group:
            return os.path.join(recon_dir, group[0])
    return None


def find_scan_folder(folder):
    if not folder or not os.path.isdir(folder):
        raise ScanFolderError(f"Not a folder: {folder}")
    scan_dir, recon_dir = _sub(folder, SCAN_ALIASES), _sub(folder, RECON_ALIASES)
    problems, warnings = [], []
    if scan_dir is None:
        problems.append("missing sub-folder '3DScanPoints'")
    if recon_dir is None:
        problems.append("missing sub-folder 'ReconstructedPoints'")
    scan_file = recon_file = None
    if scan_dir:
        scan_file, n = _first_file(scan_dir, POINT_EXT)
        if scan_file is None:
            problems.append("no points file in '3DScanPoints' (.xlsx .csv .txt .json .ply .npy .mat)")
        elif n > 1:
            warnings.append(f"several files in '3DScanPoints', using {os.path.basename(scan_file)}")
    if recon_dir:
        recon_file = find_recon_svd_file(recon_dir)
        if recon_file is None:
            problems.append(f"no '{RECON_SVD_NAME}.xlsx' (or .ply) in 'ReconstructedPoints'")
        elif not recon_file.lower().endswith(RECON_SVD_EXT):
            warnings.append(f"no {RECON_SVD_NAME}.xlsx found - SVD uses {os.path.basename(recon_file)}")
    if problems:
        raise ScanFolderError(f"'{os.path.basename(os.path.normpath(folder))}' cannot be used:\n  - "
                              + "\n  - ".join(problems))
    return ScanFolder(folder, scan_file, recon_file, _sub(folder, MESH_ALIASES), warnings)


# ==============================================================================
# Reading labelled points -> {label: xyz}
# ==============================================================================
def label_key(label):
    """'fid5', 'Fid_5', '5', 5, 5.0 -> 5 ; other names stay strings."""
    if isinstance(label, (int, np.integer)):
        return int(label)
    if isinstance(label, (float, np.floating)) and float(label).is_integer():
        return int(label)
    m = re.fullmatch(r"\s*(?:fid|fiducial|marker|point|p)?[\s_\-]*(\d+)\s*", str(label), re.IGNORECASE)
    return int(m.group(1)) if m else str(label).strip()


def label_name(key):
    return f"fid{key}" if isinstance(key, int) else str(key)


def _group(xyz, labels):
    """Mean point per label."""
    out = {}
    keys = [label_key(l) for l in labels]
    for k in dict.fromkeys(keys):
        m = np.array([kk == k for kk in keys])
        out[k] = np.asarray(xyz, float)[m].mean(0)
    return out


def _num(c):
    try:
        v = float(c)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _from_rows(rows):
    """Rows from Excel / CSV / TXT. Per row:
      - a text cell (e.g. 'fid5') + at least 3 numbers -> label = text, xyz = last 3 numbers
      - 4+ numbers, no text                           -> label = first number, xyz = last 3
      - exactly 3 numbers                             -> label = row number (0, 1, ...)
    Rows with fewer than 3 numbers (headers like 'Label X Y Z', empty rows) are skipped."""
    labels, xyz, n_data = [], [], 0
    for r in rows:
        cells = [c for c in r if c is not None and str(c).strip() != ""]
        nums = [v for v in (_num(c) for c in cells) if v is not None]
        texts = [str(c).strip() for c in cells if _num(c) is None]
        if len(nums) < 3:
            continue
        if texts:
            labels.append(texts[0])
        elif len(nums) >= 4:
            labels.append(nums[0])
        else:
            labels.append(n_data)
        xyz.append(nums[-3:])
        n_data += 1
    if not xyz:
        raise ValueError("no rows with a label and x, y, z found")
    return _group(np.array(xyz), labels)


def _read_excel_rows(path):
    """All rows of the first sheet that has data."""
    if path.lower().endswith((".xlsx", ".xlsm")):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            for ws in wb.worksheets:
                rows = [list(r) for r in ws.iter_rows(values_only=True)]
                if any(any(c is not None for c in r) for r in rows):
                    wb.close()
                    return rows
            wb.close()
            return []
        except ImportError:
            pass
    import pandas as pd                                   # .xls, or no openpyxl
    for _, df in pd.read_excel(path, sheet_name=None, header=None).items():
        if df.size:
            return df.where(df.notna(), None).values.tolist()
    return []


def _from_json(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(v, dict):                      # {"fid5": {"pts": [...], ...}}
                v = v.get("pts", v.get("xyz", v.get("point", v.get("position"))))
            v = np.asarray(v, float).reshape(-1, 3)
            out[label_key(k)] = v.mean(0)
        return out
    return _from_rows(obj)                               # list of rows


def load_labelled_points(path):
    """Read a points file and return {label: mean xyz} (labels as int where possible)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        return _from_rows(_read_excel_rows(path))
    if ext == ".json":
        with open(path) as f:
            return _from_json(json.load(f))
    if ext == ".ply":
        import open3d as o3d
        pc = o3d.t.io.read_point_cloud(path)
        xyz = pc.point.positions.numpy().astype(float)
        if "label" in pc.point:
            return _group(xyz, pc.point.label.numpy().reshape(-1).astype(int))
        return {i: p for i, p in enumerate(xyz)}
    if ext in (".csv", ".txt", ".xyz"):
        rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = re.split(r"[,\s;]+", line)
                try:
                    [float(c) for c in parts[-3:]]
                except ValueError:
                    continue                             # header line
                rows.append(parts)
        return _from_rows(rows)
    if ext in (".npy", ".npz"):
        arr = np.load(path, allow_pickle=True)
        if ext == ".npz":
            arr = arr[arr.files[0]]
        if arr.dtype == object and arr.shape == ():
            return _from_json(arr.item())
        return _from_rows(np.asarray(arr).tolist())
    if ext == ".mat":
        import hdf5storage
        data = {k: v for k, v in hdf5storage.loadmat(path).items() if not k.startswith("__")}
        arr = np.asarray(next(iter(data.values())), float)
        if arr.shape[0] in (3, 4) and arr.shape[1] not in (3, 4):
            arr = arr.T
        return _from_rows(arr.tolist())
    raise ValueError(f"unsupported points file: {path}")


def match_labels(recon, scan):
    """Common labels (sorted) and the (N,3) arrays in the same order."""
    common = sorted(set(recon) & set(scan), key=lambda k: (isinstance(k, str), k))
    only_r = sorted(set(recon) - set(scan), key=str)
    only_s = sorted(set(scan) - set(recon), key=str)
    return common, np.array([recon[k] for k in common]), np.array([scan[k] for k in common]), only_r, only_s


# ==============================================================================
# SVD alignment (similarity) and errors
# ==============================================================================
def svdAlignment(sfm_array, scanner_array):
    """Scale + rotate + translate the SfM points onto the scanner points (rows correspond).
    Returns (aligned_sfm_arr, s, R, t) with aligned = s * R @ x + t."""
    C_sfm = np.mean(sfm_array, axis=0).reshape(3, 1)
    C_scanner = np.mean(scanner_array, axis=0).reshape(3, 1)

    P_sfm = sfm_array.T - C_sfm
    Q_scanner = scanner_array.T - C_scanner

    # scale: SfM magnitude -> scanner magnitude
    s = np.linalg.norm(Q_scanner) / np.linalg.norm(P_sfm)
    P_sfm_scaled = P_sfm * s

    # cross covariance and its SVD
    M = P_sfm_scaled @ Q_scanner.T
    U, _, Vt = np.linalg.svd(M, full_matrices=True)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:                 # reflection -> flip the last singular vector
        Vt[2, :] *= -1                       # (Vt is 3x3: its LAST row is index 2, not m-1)
        R = Vt.T @ U.T

    aligned_sfm_arr = (C_scanner + R @ P_sfm_scaled).T
    t = (C_scanner - s * R @ C_sfm).ravel()
    return aligned_sfm_arr, float(s), R, t


def compute_reconstruction_errors(aligned_pts, real_world_pts, pts_label):
    """Per-point 3D Euclidean errors and aggregate reconstruction statistics."""
    all_euclidean_errors = np.linalg.norm(aligned_pts - real_world_pts, axis=1)
    point_error_by_label = {label: {"pts": pts.tolist(), "error": round(float(err), 4)}
                            for label, pts, err in zip(pts_label, aligned_pts, all_euclidean_errors)}
    aligned_pts3d_dict = {label: pts.tolist() for label, pts in zip(pts_label, aligned_pts)}

    total_rmse = float(np.sqrt(np.mean(all_euclidean_errors ** 2)))
    total_mae = float(np.mean(all_euclidean_errors))
    max_err = float(np.max(all_euclidean_errors))
    min_err = float(np.min(all_euclidean_errors))
    std_err = float(np.std(all_euclidean_errors))

    print("=" * 45)
    print("     3D RECONSTRUCTION ERROR SUMMARY")
    print("=" * 45)
    print(f"RMSE (Root Mean Square Error) : {total_rmse:.4f} mm")
    print(f"MAE (Mean Absolute Error)     : {total_mae:.4f} mm")
    print(f"Max Euclidean Error           : {max_err:.4f} mm")
    print(f"Min Euclidean Error           : {min_err:.4f} mm")
    print(f"Standard Deviation (Std Dev)  : {std_err:.4f} mm")
    print("=" * 45)

    return (point_error_by_label, aligned_pts3d_dict, total_rmse, total_mae, max_err, min_err, std_err,
            all_euclidean_errors)


@dataclass
class ScanComparison:
    folder: ScanFolder
    labels: list
    recon: np.ndarray          # reconstructed label points (original frame)
    scan: np.ndarray           # scanner label points
    aligned: np.ndarray        # reconstructed label points after the SVD fit
    errors: np.ndarray
    s: float
    R: np.ndarray
    t: np.ndarray
    stats: dict
    only_recon: list
    only_scan: list
    point_error_by_label: dict

    def recon_to_scan(self, X):
        return self.s * np.asarray(X, float) @ self.R.T + self.t

    def scan_to_recon(self, Y):
        return ((np.asarray(Y, float) - self.t) @ self.R) / self.s


def compare_scan_folder(sf):
    recon = load_labelled_points(sf.recon_file)
    scan = load_labelled_points(sf.scan_file)
    labels, P, Q, only_r, only_s = match_labels(recon, scan)
    if len(labels) < 3:
        raise ValueError(
            f"Only {len(labels)} fiducial label(s) are in both files - at least 3 are needed.\n"
            f"Reconstructed labels: {', '.join(label_name(k) for k in sorted(recon, key=str))}\n"
            f"Scanner labels: {', '.join(label_name(k) for k in sorted(scan, key=str))}")
    aligned, s, R, t = svdAlignment(P, Q)
    names = [label_name(k) for k in labels]
    per, _, rmse, mae, mx, mn, sd, err = compute_reconstruction_errors(aligned, Q, names)
    stats = dict(rmse=rmse, mae=mae, max=mx, min=mn, std=sd, scale=s, n=len(labels))
    return ScanComparison(sf, labels, P, Q, aligned, err, s, R, t, stats, only_r, only_s, per)


def save_comparison(cmp, out):
    os.makedirs(out, exist_ok=True)
    rows = ["label,aligned_x,aligned_y,aligned_z,scan_x,scan_y,scan_z,error_mm"]
    for k, a, q, e in zip(cmp.labels, cmp.aligned, cmp.scan, cmp.errors):
        rows.append(f"{label_name(k)},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f},{q[0]:.4f},{q[1]:.4f},{q[2]:.4f},{e:.4f}")
    p1 = os.path.join(out, "scan_vs_reconstruction_errors.csv")
    with open(p1, "w") as f:
        f.write("\n".join(rows) + "\n")
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = cmp.s * cmp.R, cmp.t
    p2 = os.path.join(out, "scan_vs_reconstruction_summary.json")
    with open(p2, "w") as f:
        json.dump({"scan_file": cmp.folder.scan_file, "reconstructed_file": cmp.folder.recon_file,
                   "statistics_mm": cmp.stats, "scale": cmp.s, "rotation": cmp.R.tolist(),
                   "translation": cmp.t.tolist(), "reconstructed_to_scan_matrix4": M.tolist(),
                   "per_label": cmp.point_error_by_label,
                   "labels_only_in_reconstruction": [label_name(k) for k in cmp.only_recon],
                   "labels_only_in_scan": [label_name(k) for k in cmp.only_scan]}, f, indent=2)
    return [p1, p2]


def error_bar_plot(cmp, width_px=340, height_px=230, dpi=100):
    """Euclidean error per fiducial, with the RMSE and mean as lines."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#2e3842")
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_facecolor("#232b33")
    ax.tick_params(colors="#d0d6dc", labelsize=6.5)
    for sp in ax.spines.values():
        sp.set_color("#6b7782")
    names = [label_name(k) for k in cmp.labels]
    e = cmp.errors
    ax.bar(range(len(e)), e, color="#6fb3ff")
    ax.axhline(cmp.stats["rmse"], color="#ff5c5c", ls="--", lw=1, label=f"RMSE {cmp.stats['rmse']:.2f}")
    ax.axhline(cmp.stats["mae"], color="#ffd25c", ls=":", lw=1, label=f"MAE {cmp.stats['mae']:.2f}")
    ax.set_xticks(range(len(e)))
    ax.set_xticklabels(names, rotation=90)
    ax.set_ylabel("Euclidean error (mm)", color="#d0d6dc", fontsize=8)
    ax.set_title("Reconstructed vs 3-D scan, per fiducial", color="#ffffff", fontsize=8.5)
    ax.legend(fontsize=6.5, facecolor="#2e3842", edgecolor="#6b7782", labelcolor="#d0d6dc")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(pad=0.5)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
