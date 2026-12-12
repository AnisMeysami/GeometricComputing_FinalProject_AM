# GeometricComputing_FinalProject_AM
This repository contains the test data and code of final project of geometric computing course
# Dataset
Dataset

We collected data from 5 human heads. For each subject the dataset contains:

**Photos of the head from five directions (front, back, left, right and top)**
**A head mesh built from the subject's MRI scan**
**3D scanner points, the fiducial positions measured with a 3D scanner**
**Reconstructed points, the fiducial positions reconstructed from the photos with a structure-from-motion (SfM) algorithm**

Each subject has its own folder with the following structure:

<SubjectName>/
├── 3DScanPoints/            3D scanner points (.xlsx)
├── EssentialImage/          photos: Front, Back, Left, Right, Top
├── Mesh/                    head mesh from the MRI scan (.mat)
└── ReconstructedPoints/     SfM points: rec_points3d.xlsx and a .ply point cloud

The atlas mesh used for the deformation is in a separate Atlas/ folder.

The data can be downloaded here: https://drive.google.com/file/d/1bSkh5tYOo76Cxf48SPMVcX8n0So2-iEY/view?usp=drive_link
