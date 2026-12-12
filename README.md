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
## alignment.py
### Rigid alignment (`alignment.py`)

alignment.py automatically aligns the reconstructed (SfM) points to the subject's head mesh with a multi-start, point-to-plane **Iterative Closest Point (ICP)** algorithm. It first estimates a local frame of the cap: the dome direction comes from a least-squares sphere fit, and the left–right axis is the normal of the best mirror-symmetry plane of the points. The fiducials chosen on the front, back and (optionally) right of the head decide which way is front and which is right, and if those choices are only possible with a reflection, a mirrored (left-handed) point cloud is corrected automatically. From this frame, about 120 starting orientations are generated with random tilts of up to 35° and refined with a short ICP on 2,000 sub-sampled points against the cranium part of the mesh (face and neck removed). The three best starts that agree with the fiducial hints are then refined with all points against the mesh surface within 30 mm of the points. Each ICP iteration matches every point to its closest mesh sample and solves a damped Gauss–Newton step for a small rotation and translation that minimises the point-to-plane distances of the 90% closest points. Steps are limited to 5° and 10 mm, and a backtracking line search ensures every step lowers the error, so the RMSE curve decreases monotonically and cannot oscillate. Iteration stops when the RMSE improves by less than a threshold (default 0.001 mm) for three iterations in a row, or when no step can lower it further. The function returns the transform from the original points to the mesh, the final RMSE and the RMSE of every iteration, which the GUI shows as a convergence plot.

