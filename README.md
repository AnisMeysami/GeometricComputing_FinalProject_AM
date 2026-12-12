# GeometricComputing_FinalProject_AM

Code and test data for the final project of the **Geometric Computing Methods for Biomedicine** course. The project aligns structure-from-motion (SfM) reconstructed points with 3D scanner points and with MRI-based head meshes, and deforms an atlas head mesh onto the subject's points.

## Dataset

The dataset contains **5 human heads**. For each subject:

| Data | Description | Format |
|---|---|---|
| Photos | Head from five directions: front, back, left, right, top | `.jpg` / `.png` |
| Head mesh | Head mesh from the subject's MRI scan | `.mat` |
| 3D scanner points | Fiducial positions measured with a 3D scanner | `.xlsx` |
| Reconstructed points | Fiducial positions reconstructed from the photos with SfM | `.xlsx`, `.ply` |

```text
Dataset/
├── Atlas/                       # atlas head mesh (.mat)
├── Subject1/
│   ├── 3DScanPoints/            # 3D scanner points (.xlsx)
│   ├── EssentialImage/          # photos: Front, Back, Left, Right, Top
│   ├── Mesh/                    # head mesh from the MRI scan (.mat)
│   └── ReconstructedPoints/     # rec_points3d.xlsx and a .ply point cloud
├── Subject2/ ... Subject5/      # same structure
```

> [!NOTE]
> Keep the folder names exactly as shown; the software finds the files by these names.

**Download:** [Google Drive](https://drive.google.com/file/d/1bSkh5tYOo76Cxf48SPMVcX8n0So2-iEY/view?usp=drive_link)

## Getting started

Requirements: `numpy scipy open3d trimesh hdf5storage h5py matplotlib pillow openpyxl`

To open the graphical interface, run:

```bash
python run_head_alignment.py                          # start empty, choose the folder in the app
python run_head_alignment.py "path/to/Subject1"       # open with a subject folder selected
python run_head_alignment.py "path/to/Subject1" "path/to/Atlas/atlas_mesh.mat"   # also select the atlas
```

## Code

| File | Purpose |
|---|---|
| `run_head_alignment.py` | Start script of the GUI |
| `app.py` | Graphical interface |
| `scan_compare.py` | SVD alignment of SfM points to 3D scanner points |
| `alignment.py` | Rigid alignment of the points to the MRI head mesh |
| `deformation.py` | Deformation of the atlas onto the points |
| `comparison.py` | Distance between the atlas and the MRI head mesh |
| `views.py` | Camera views, snapshots and convergence plot |
| `head_io.py` | Reading folders, meshes, points and photos |
| `SfM.py` | Reconstructing Points from Images |
| `scanner_processor.py` | Extracting keypoints from 3D scanner output |

**Graphical interface (`app.py`).** An Open3D interface that runs the pipeline in three steps: (1) **SVD alignment** of the SfM fiducials (`rec_points3d.xlsx`) to the 3D scanner points, with per-fiducial Euclidean errors (RMSE, MAE, std, min, max); (2) **rigid alignment** of the `.ply` point cloud to the MRI head mesh, with a convergence plot; (3) **atlas deformation** onto the points, coloured by its distance to the MRI head. The left panel shows each photo next to the mesh seen from the same angle. Results are saved in `ScanComparison/`, `AtlasAlignment/` and `ViewImages/` inside the subject folder.

**SVD alignment (`scan_compare.py`).** Reconstructed and scanner points are matched by fiducial label and fitted with a similarity transform (scale, rotation, translation) computed by SVD. It then reports the Euclidean error of every fiducial.

**Rigid alignment (`alignment.py`).** A multi-start, point-to-plane **ICP** aligns the points to the head mesh. A sphere fit and a symmetry plane give the cap's orientation, and the front/back fiducials decide which way is front; mirrored point clouds are corrected automatically. About 120 start orientations are refined on a subsample, and the best three are refined with all points. Every step must lower the error (backtracking line search), and iteration stops when the RMSE improves by less than 0.001 mm.

**Atlas deformation (`deformation.py`).** The points can first be moved inward by the marker height. **Stage A** fits a global affine or uniform-scale transform for head size. **Stage B** is a Laplacian non-rigid ICP that minimises the distance to the points plus a cotangent-Laplacian bending energy, from coarse to fine smoothness. The same deformation is applied to the atlas's tetrahedral volume by harmonic interpolation.

**Reconstruct points form 2D images (`sfm.py`).**
Contains the whole pipeline of our designed incremental structure form motion algorithm. (Please don’t run this code, because it needs images that I couldn’t share here).

**Extract key points form 3D canner outputs (`scanner_processor.py`).**
Extracts the keypoints on the markers and save them on an excel file. (Please don’t run this code, because it needs 3D scan files that I couldn’t share here).

**Atlas–head comparison (`comparison.py`).** Computes the signed distance from every atlas vertex to the MRI head surface (+ outside, − inside), before and after deformation. Errors are summarised with area-weighted statistics near the points and over the whole atlas.

**Views (`views.py`) and data loading (`head_io.py`).** `views.py` renders the mesh from the five photo directions and draws the convergence plot. `head_io.py` checks the folder structure and reads photos, `.ply` points and `.mat` meshes (struct `meshLD`, `meshHD` or `mesh`), extracting the skin surface from the tetrahedral mesh.

**Reconstructs 3D points from images (`SfM.py`) and Extracts 3Dkey points from 3D scanner output (`scanner_processor.py`)**
SfM.py contains the whole pipeline of our designed incremental structure form motion algorithm. It also Extracts the key points on the markers and save them on an excel file. (Please don’t run these two files, because it needs images and 3D scanner that I couldn’t share, I shared the result in TestData).
