# -*- coding: utf-8 -*-
"""
head_io.py - reading the subject folder, meshes, points and photos.

Expected subject folder layout (folder names are matched case-insensitively):

    <SubjectFolder>/
        EssentialImage/        Front, Back, Left, Right and Top photos of the head
        Mesh/                  one .mat head mesh (nodes / elements)
        ReconstructedPoints/   one .ply file of reconstructed (labelled) points

@author: Anis Meysami
"""
import os
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
import trimesh
import hdf5storage
import h5py

VIEW_NAMES = ("Front", "Back", "Left", "Right", "Top")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MESH_EXT = (".mat", ".ply", ".stl", ".obj", ".off")

SUBFOLDERS = {
    "images": ("essentialimage", "essentialimages", "essential_image", "essential_images"),
    "mesh": ("mesh", "meshes"),
    "points": ("reconstructedpoints", "reconstructed_points", "reconstructedpoint"),
}


# ==============================================================================
# Subject folder
# ==============================================================================
class SubjectFolderError(Exception):
    """Raised when the chosen folder does not have the expected structure."""


@dataclass
class SubjectFiles:
    folder: str
    mesh_file: str
    points_file: str
    image_files: dict                       # view name -> path (missing views are absent)
    warnings: list = field(default_factory=list)

    @property
    def name(self):
        return os.path.basename(os.path.normpath(self.folder))


def _find_subfolder(folder, aliases):
    for entry in sorted(os.listdir(folder)):
        path = os.path.join(folder, entry)
        if os.path.isdir(path) and entry.lower().replace(" ", "") in aliases:
            return path
    return None


def _files_with_ext(folder, extensions):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(extensions) and os.path.isfile(os.path.join(folder, f)))


def _match_view_images(image_files):
    """Front.jpg, front_view.png, IMG_Front_01.jpg ... -> {'Front': path, ...}.
    An exact stem match wins over a file name that only contains the view name."""
    found = {}
    for view in VIEW_NAMES:
        key = view.lower()
        exact = [p for p in image_files if os.path.splitext(os.path.basename(p))[0].lower() == key]
        partial = [p for p in image_files if key in os.path.splitext(os.path.basename(p))[0].lower()]
        if exact:
            found[view] = exact[0]
        elif partial:
            found[view] = partial[0]
    return found


def find_subject_files(folder):
    """Check the folder structure and return the files to load.
    Missing folders / mesh / points raise SubjectFolderError; missing photos only warn."""
    if not folder or not os.path.isdir(folder):
        raise SubjectFolderError(f"Not a folder: {folder}")

    problems, warnings = [], []
    sub = {k: _find_subfolder(folder, v) for k, v in SUBFOLDERS.items()}
    for key, label in (("mesh", "Mesh"), ("points", "ReconstructedPoints")):
        if sub[key] is None:
            problems.append(f"missing sub-folder '{label}'")
    if sub["images"] is None:
        warnings.append("no 'EssentialImage' folder: photos are not shown")

    mesh_file = points_file = None
    if sub["mesh"]:
        mats = _files_with_ext(sub["mesh"], (".mat",))
        others = _files_with_ext(sub["mesh"], MESH_EXT[1:])
        candidates = mats or others
        if not candidates:
            problems.append("no .mat head mesh in 'Mesh'")
        else:
            mesh_file = candidates[0]
            if len(candidates) > 1:
                warnings.append(f"several meshes in 'Mesh', using {os.path.basename(mesh_file)}")
    if sub["points"]:
        plys = _files_with_ext(sub["points"], (".ply",))
        if not plys:
            problems.append("no .ply file in 'ReconstructedPoints'")
        else:
            points_file = plys[0]
            if len(plys) > 1:
                warnings.append(f"several .ply files in 'ReconstructedPoints', using {os.path.basename(points_file)}")

    image_files = {}
    if sub["images"]:
        image_files = _match_view_images(_files_with_ext(sub["images"], IMAGE_EXT))
        missing = [v for v in VIEW_NAMES if v not in image_files]
        if missing:
            warnings.append("no photo found for: " + ", ".join(missing))

    if problems:
        raise SubjectFolderError(
            f"'{os.path.basename(os.path.normpath(folder))}' is not a valid subject folder:\n  - "
            + "\n  - ".join(problems)
            + "\n\nExpected: EssentialImage/ (Front, Back, Left, Right, Top photos), "
              "Mesh/ (.mat head mesh), ReconstructedPoints/ (.ply points).")
    return SubjectFiles(folder, mesh_file, points_file, image_files, warnings)


# ==============================================================================
# Photos
# ==============================================================================
def load_photo(path, max_side=1600):
    """Photo as an RGB uint8 array (EXIF orientation applied, large photos shrunk)."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        return np.asarray(im).copy()


# ==============================================================================
# Points
# ==============================================================================
@dataclass
class PointSet:
    xyz: np.ndarray                 # (N, 3) float64
    colors: np.ndarray = None       # (N, 3) float in [0, 1] or None
    labels: np.ndarray = None       # (N,) int or None

    @property
    def unique_labels(self):
        return np.unique(self.labels) if self.labels is not None else np.array([], int)

    def mask(self, label):
        if self.labels is None or label is None:
            return None
        m = self.labels == label
        return m if m.any() else None


def load_points(path):
    pcd = o3d.t.io.read_point_cloud(path)
    xyz = pcd.point.positions.numpy().astype(np.float64)
    colors = labels = None
    if "colors" in pcd.point:
        c = pcd.point.colors.numpy()
        colors = c.astype(np.float64) / 255.0 if np.issubdtype(c.dtype, np.integer) else c.astype(np.float64)
        colors = np.clip(colors, 0, 1)
    if "label" in pcd.point:
        labels = pcd.point.label.numpy().reshape(-1).astype(int)
    if len(xyz) == 0:
        raise ValueError(f"No points in {path}")
    return PointSet(xyz, colors, labels)


# ==============================================================================
# Meshes
# ==============================================================================
def unwrap_matlab(value):
    # hdf5storage returns MATLAB struct fields wrapped in 1x1 object arrays
    value = np.asarray(value)
    while value.dtype == object and value.size == 1:
        value = np.asarray(value.item())
    return value


MESH_STRUCT_NAMES = ("meshLD", "meshHD", "mesh")    # tried in this order


def _pick_struct_name(names, has_fields):
    """Known struct names first, then any variable that has 'nodes' and 'elements'."""
    for name in MESH_STRUCT_NAMES:
        if name in names:
            return name
    for name in names:
        if not name.startswith("__") and has_fields(name):
            return name
    raise KeyError(f"no mesh struct found (looked for {', '.join(MESH_STRUCT_NAMES)} "
                   f"or any struct with 'nodes' and 'elements'; file has: {', '.join(names)})")


def read_mat_mesh(mesh_file):
    """Read nodes / elements from a .mat file whose struct is called meshLD, meshHD or mesh
    (or any other struct with 'nodes' and 'elements' fields)."""
    try:
        data = hdf5storage.loadmat(mesh_file)

        def has_fields(name):
            v = data[name]
            if isinstance(v, np.ndarray) and v.size >= 1:
                v = v.flat[0]
            names = v.dtype.names if hasattr(v, "dtype") and v.dtype.names else \
                (v.keys() if isinstance(v, dict) else ())
            return "nodes" in names and "elements" in names

        struct_name = _pick_struct_name(list(data.keys()), has_fields)
        mesh_struct = data[struct_name]
        if isinstance(mesh_struct, np.ndarray):
            mesh_struct = mesh_struct.flat[0]
        if hasattr(mesh_struct, "dtype") and mesh_struct.dtype.names:
            field_names = mesh_struct.dtype.names
        else:
            field_names = list(mesh_struct.keys())
        fields = {name: unwrap_matlab(mesh_struct[name]) for name in field_names}
        nodes, elems = fields["nodes"], fields["elements"]
    except Exception:
        with h5py.File(mesh_file, "r") as f:
            def has_fields(name):
                g = f[name]
                return isinstance(g, h5py.Group) and "nodes" in g and "elements" in g
            struct_name = _pick_struct_name(list(f.keys()), has_fields)
            nodes = np.array(f[f"{struct_name}/nodes"])
            elems = np.array(f[f"{struct_name}/elements"])
        fields = {"nodes": nodes, "elements": elems}
    return nodes, elems, fields, struct_name


def outer_surface(tets):
    # A face inside the volume is shared by two tetrahedra, a face on the skin by one.
    faces = np.vstack([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    _, which, count = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    return faces[count[which.reshape(-1)] == 1]


@dataclass
class HeadMesh:
    """Outer skin surface (+ optional tetra volume, kept for saving a warped volume)."""
    V: np.ndarray
    F: np.ndarray
    path: str = ""
    volume: dict = None

    def to_o3d(self, color=None):
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(np.asarray(self.V, np.float64))
        m.triangles = o3d.utility.Vector3iVector(np.asarray(self.F, np.int32))
        m.compute_vertex_normals()
        if color is not None:
            m.paint_uniform_color(color)
        return m


def load_mesh(path):
    """.mat (nodes/elements tetra mesh) or any surface file (.ply/.stl/.obj/.off)."""
    volume = None
    if path.lower().endswith(".mat"):
        nodes_raw, elems_raw, fields, struct_name = read_mat_mesh(path)
        nodes, elems = np.asarray(nodes_raw), np.asarray(elems_raw)
        transposed = nodes.shape[0] < nodes.shape[1]          # want one row per node
        if transposed:
            nodes = nodes.T
        if elems.shape[0] < elems.shape[1]:
            elems = elems.T
        xyz = nodes[:, -3:].astype(float)
        tets = elems[:, :4].astype(int)
        if tets.min() == 1:                                     # MATLAB counts from 1
            tets = tets - 1
        mesh = trimesh.Trimesh(vertices=xyz, faces=outer_surface(tets), process=False)
        volume = {"nodes_xyz": xyz, "tets": tets, "fields": fields, "key": struct_name,
                  "nodes_raw": np.asarray(nodes_raw), "transposed": transposed}
    else:
        mesh = trimesh.load(path, process=False, force="mesh")

    # keep the biggest connected piece, normals pointing outward
    pieces = mesh.split(only_watertight=False)
    if len(pieces):
        mesh = max(pieces, key=lambda piece: len(piece.faces))
    trimesh.repair.fix_normals(mesh)
    return HeadMesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64), path, volume)


def save_volume_mat(path, volume, new_xyz):
    """Write the tetra volume back in its original .mat layout with moved nodes."""
    raw = np.array(volume["nodes_raw"], dtype=np.float64, copy=True)
    if volume["transposed"]:
        raw[-3:, :] = new_xyz.T
    else:
        raw[:, -3:] = new_xyz
    fields = dict(volume["fields"])
    fields["nodes"] = raw
    if os.path.exists(path):              # hdf5storage would try to merge into the old file
        os.remove(path)
    hdf5storage.savemat(path, {volume["key"]: fields}, format="7.3", matlab_compatible=True)
