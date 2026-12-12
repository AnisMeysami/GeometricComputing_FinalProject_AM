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
