# GeometricComputing_FinalProject_AM
This repository contains the code and test data for the final project of the **Geometric Computing Method for Biomedicine** course. The project aligns structure-from-motion (SfM) reconstructed points with 3D scanner points and with MRI-based head meshes, and deforms an atlas head mesh onto the subject's points.
# Head Alignment Dataset
This dataset contains data from **5 human heads**. For each subject we provide:
| Data | Description | Format |
|---|---|---|
| Photos | Head photographed from five directions: front, back, left, right and top | `.jpg` / `.png` |
| Head mesh | Head surface mesh built from the subject's MRI scan | `.mat` |
| 3D scanner points | Fiducial positions measured with a 3D scanner | `.xlsx` |
| Reconstructed points | Fiducial positions reconstructed from the photos with a structure-from-motion (SfM) algorithm | `.xlsx`, `.ply` |

An **atlas head mesh**, used for the deformation step, is provided in the `Atlas/` folder.
## Folder structure

Each subject has its own folder with the same structure:

```text
Dataset/
├── Atlas/                       # atlas head mesh (.mat)
├── Subject1/
│   ├── 3DScanPoints/            # 3D scanner points (.xlsx)
│   ├── EssentialImage/          # photos: Front, Back, Left, Right, Top
│   ├── Mesh/                    # head mesh from the MRI scan (.mat)
│   └── ReconstructedPoints/     # SfM points: rec_points3d.xlsx and a .ply point cloud
├── Subject2/
│   └── ...
├── Subject3/
│   └── ...
├── Subject4/
│   └── ...
└── Subject5/
    └── ...
```

> [!NOTE]
> The folder names must stay exactly as shown (`3DScanPoints`, `EssentialImage`, `Mesh`, `ReconstructedPoints`), because the software finds the files by these names.

## Download
The dataset can be downloaded here: https://drive.google.com/file/d/1bSkh5tYOo76Cxf48SPMVcX8n0So2-iEY/view?usp=drive_link
# Codes
### Rigid alignment (`alignment.py`)

alignment.py automatically aligns the reconstructed (SfM) points to the subject's head mesh with a multi-start, point-to-plane **Iterative Closest Point (ICP)** algorithm. It first estimates a local frame of the cap: the dome direction comes from a least-squares sphere fit, and the left–right axis is the normal of the best mirror-symmetry plane of the points. The fiducials chosen on the front, back and (optionally) right of the head decide which way is front and which is right, and if those choices are only possible with a reflection, a mirrored (left-handed) point cloud is corrected automatically. From this frame, about 120 starting orientations are generated with random tilts of up to 35° and refined with a short ICP on 2,000 sub-sampled points against the cranium part of the mesh (face and neck removed). The three best starts that agree with the fiducial hints are then refined with all points against the mesh surface within 30 mm of the points. Each ICP iteration matches every point to its closest mesh sample and solves a damped Gauss–Newton step for a small rotation and translation that minimises the point-to-plane distances of the 90% closest points. Steps are limited to 5° and 10 mm, and a backtracking line search ensures every step lowers the error, so the RMSE curve decreases monotonically and cannot oscillate. Iteration stops when the RMSE improves by less than a threshold (default 0.001 mm) for three iterations in a row, or when no step can lower it further. The function returns the transform from the original points to the mesh, the final RMSE and the RMSE of every iteration, which the GUI shows as a convergence plot.
### Graphical interface (`app.py`)

`app.py` is the Open3D-based graphical interface that brings the whole pipeline together. After the user chooses a subject folder, the right-hand panel guides them through three steps. (1) **SVD alignment:** the SfM-reconstructed fiducials (`rec_points3d.xlsx`) are matched by label to the 3D scanner points and fitted with a similarity transform (scale, rotation and translation) computed by SVD. The per-fiducial Euclidean errors (RMSE, MAE, standard deviation, minimum and maximum) are reported in text and as a bar chart, and the 3D view shows the aligned points (blue) together with the scanner points (red). (2) **Alignment to the MRI head mesh:** the reconstructed point cloud (`.ply`) is aligned to the subject's head mesh with the multi-start point-to-plane ICP in `alignment.py`. The final RMSE, the number of iterations and a convergence plot are shown, together with the measured height of each marker above the MRI scalp. (3) **Atlas deformation:** a chosen atlas mesh is aligned to the points and deformed onto them (`deformation.py`), with optional marker-height correction and a choice of scaling. The result is coloured by its signed distance to the subject's MRI head mesh. The left-hand panel shows each photo next to the mesh rendered from the same viewpoint (front, back, left, right and top); hovering enlarges a pair and clicking opens save options. Long computations run in a background thread so the window stays responsive. All results — aligned points, transforms, error reports, convergence plots, view images and the deformed atlas surface and volume — can be saved to sub-folders of the subject folder (`ScanComparison/`, `AtlasAlignment/` and `ViewImages/`).
### Atlas–head comparison (`comparison.py`)

`comparison.py` measures how well the atlas fits the subject's MRI head mesh. The core function, `surface_distance`, computes the **signed distance** from each query point to a triangle mesh: Open3D's raycasting scene finds the exact closest point on the surface, and the sign comes from the normal of the triangle there (positive = outside the surface, negative = inside). If raycasting is unavailable, it falls back to dense random sampling of the surface with a k-d tree. `compare_atlas_with_head` applies this to every vertex of the atlas, both before deformation (rigidly aligned) and after it. Distances are measured *from* the atlas *to* the head mesh, so parts of the MRI mesh that the atlas does not cover, such as the face and neck, never enter the error. The results are summarised twice: once for the region within a set distance of the reconstructed points (40 mm by default), where the deformation is driven by data, and once over the whole atlas. `distance_stats` weights each vertex by its surrounding surface area, so densely meshed regions do not dominate. It reports the mean absolute distance, RMS, median, 95th percentile, maximum and the mean signed distance, which shows whether the atlas lies on average outside or inside the scalp. The module also provides two colour maps for the GUI: a sequential blue–cyan–yellow–red map for how far the atlas moved, and a diverging blue–white–red map for the signed distance to the head (blue = inside, white = on the surface, red = outside). A helper, `crop_mesh_near`, keeps only the part of a mesh close to a set of reference points.
### Atlas deformation (`deformation.py`)

`deformation.py` deforms a rigidly aligned atlas head surface onto the subject's reconstructed points in two stages. The target points can optionally be moved inward along the surface normal by the marker height, so that they lie on the scalp instead of on top of the marker holders, and are averaged into voxels (at most about 4,000 points) so that every area of the scalp has equal weight. **Stage A** is an ICP that fits a global transform: either a full affine transform, regularised toward the identity with its scale factors limited to 0.75–1.33, or a similarity transform (one uniform scale, Umeyama's SVD method). It corrects the overall size and shape of the head, using only the 90% closest matches within 40 mm. **Stage B** is a Laplacian non-rigid ICP. It solves for a displacement of every atlas vertex that minimises the distance between matched surface points and the targets, plus a bending energy built from the area-weighted cotangent Laplacian, plus a small stiffness term that keeps regions without points in place. The ratio of the two regularisation weights defines a smoothness length, which goes from coarse to fine (2σ → σ, 60 → 30 mm by default) to capture first the overall shape and then local detail. Correspondences are recomputed in every iteration on a fixed set of barycentric surface samples, each point's pull is limited to 20 mm, and each iteration is a single sparse linear system: an LU factorisation per level, then conjugate gradients preconditioned by it. The function returns the deformed surface, quality statistics (RMSE after each stage, the distance within which 95% of points lie, the maximum vertex displacement and the number of flipped triangles) and a `LaplacianWarp` object. That object applies the same deformation to the atlas's tetrahedral volume: the affine transform first, then the surface displacements, propagated to interior nodes by harmonic interpolation, with a check for inverted tetrahedra.
### Atlas–head comparison (`comparison.py`)

`comparison.py` measures how closely the deformed atlas matches the subject's MRI head mesh. For every atlas vertex it computes the signed distance to the MRI surface: Open3D raycasting finds the exact closest point, and the sign is positive when the atlas lies outside the scalp and negative when it lies inside. Distances are measured from the atlas to the head, so parts of the MRI mesh the atlas does not cover, such as the face and neck, are not counted as errors. The errors are summarised for the atlas before and after deformation, both near the reconstructed points (within 40 mm by default) and over the whole atlas, using area-weighted statistics: mean, RMS, median, 95th percentile, maximum and mean signed distance. The module also provides the colour maps used in the GUI, including a blue–white–red map for the signed distance (blue = inside, white = on the surface, red = outside).
