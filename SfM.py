# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 20:50:05 2026

@author: Anis Meysami
"""

#%% Import the required libraries:
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.feature.peak import _prominent_peaks
from skimage import feature
import io
from PIL import Image
from scipy.optimize import least_squares
from scipy import stats
import os
import re
from time import time
import pandas as pd
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict
import trimesh
from trimesh.proximity import closest_point
from scipy.spatial.transform import Rotation as Rot
import hdf5storage
from sklearn.decomposition import PCA
from IPython.display import display
import open3d as o3d
#%% Create a list from image Path
img_dir =r'C:\Users\Anis Meysami\Downloads\Image_Dataset\Data108'
image_path=[os.path.join(img_dir, img) for img in os.listdir(img_dir) if img.lower().endswith(('.jpg', '.jpeg'))]
mesh_path=r'C:\Users\Anis Meysami\Downloads\Reconstructed_Points\Evan\ReconstructedPoints'
subject='Data108'
#%% Find corners location and create a gridList of all points
#define variables
markerOrder = []
sideLength = 26
numberOfMarkers = 17
scale = 0.2

#idenifying the fiducials
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50) 
detectorParams = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, detectorParams)
detectorParams.adaptiveThreshConstant = 19
detectorParams.minDistanceToBorder = 1
gridPoints = np.array([[0,sideLength],[sideLength/2,sideLength],[sideLength,sideLength],[0,sideLength/2],
                       [sideLength/2,sideLength/2],[sideLength,sideLength/2],[0,0],[sideLength/2,0],[sideLength,0]], dtype=np.float32)
gridList = np.empty((len(image_path),numberOfMarkers,9,2), dtype=np.float32)
gridList[:] = np.nan
changed_img=[]

#%Fiducail detection

for ii in range(len(image_path)):
    im = image_path[ii]
    im = cv2.imread(im)
    im = cv2.resize(im, (0,0), fx=scale, fy=scale)
    changed_img.append(im)
    imgray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)

    (corners, IDs, rejects) = detector.detectMarkers(imgray)#cv2.aruco.detectMarkers(imgray,dictionary,parameters=detectorParams)
    try:
    #corners, IDs, _ )= cv2.aruco.ArucoDetector.detectMarkers(imgray, dictionary, parameters=detectorParams)
        IDs = IDs.flatten()
        markerOrder.append(IDs)
        
        #Displaying pictures
        # cv2.aruco.drawDetectedMarkers(im, corners,IDs)
        # cv2.imshow('',im)
        # cv2.waitKey(0)
            
        for (markerCorner, markerID) in zip(corners,IDs):
            corners = markerCorner.reshape((4,2))
            (topLeft, topRight, bottomRight, bottomLeft) = corners
            dst_pts = np.float32([topLeft, topRight, bottomRight, bottomLeft])
            src_pts = np.float32([[0,sideLength], [sideLength,sideLength], [sideLength,0], [0,0]])
    
            # Calculate perspective transform and apply to grid
            perspec_tform = cv2.getPerspectiveTransform(src_pts, dst_pts)
            tformedGrid = cv2.perspectiveTransform(np.squeeze(gridPoints)[None,:,:], perspec_tform).reshape((-1,2))
            
            # Save tformed grid into array
            gridList[ii][markerID] = tformedGrid
    except AttributeError: 
        markerOrder.append([])
        
markerOrder = [np.sort(arr) for arr in markerOrder ]     
#%% Organize and Visualize Features and build a track system
each_num_pts = 9
all_img_feats = []
all_keys = []
for i in range(len(markerOrder)):
    img_corner = {}
    for j in markerOrder[i]:
        for k in range(each_num_pts):
            idx = 'idx' + str(j) +'_' + str(k)
            all_keys.append(idx)
            img_corner[idx] = list(gridList[i][j][k])
            
    all_img_feats.append(img_corner)
    
# # Visualization
for i in range(len(all_img_feats)):
    img_corner = all_img_feats[i]
    idxs= []
    X = []
    Y = []
    try:
        for key, value in img_corner.items():
        
            if value  != []:
                idxs.append(key)
                X.append(value[0])
                Y.append(value[1])
                
                
        fig, ax = plt.subplots(1,1)
        plt.scatter(X, Y, c=range(len(X)), cmap='rainbow', s=50, edgecolors='black' )
        plt.gca().invert_yaxis() 
        ax.axis('off')
        ax.set_title(f'image{str(i)}')
        
        for idx, (x, y) in zip(idxs, zip(X, Y)):
            # Adjust the +5 offset if the text is overlapping too much with the dot
            ax.text(x , y, str(idx), color='white', fontsize=6, fontweight='bold',
                     bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', boxstyle='round,pad=0.2'))
        plt.show()
            
    except IndexError:
        pass
all_keys = list(set(all_keys))
all_keys = sorted(all_keys, key=lambda s: [int(num) for num in s.replace('idx', '').split('_')])

tracks = {key: {} for key in all_keys}
for i in range(len(all_img_feats)):
    image_feat = all_img_feats[i]
    for key, val in image_feat.items():
        for key_tr in tracks.keys():
            if key_tr == key:
                tracks[key].update({i: val})
                continue
#cam_name = [i for i in range(len(image_path))]
#%% Match Features
imgs_pts = {}
imgs_idx = {} 
seen_pairs = []
total_num_shared ={}
all_pair_names =[]

for i in range(len(all_img_feats)): 
    for j in range(len(all_img_feats)):
        if i != j and sorted((i, j)) not in seen_pairs :

            key_img_idx = str(i) + ','+ str(j)
            all_pair_names.append(key_img_idx)
            
            img_feat1 = all_img_feats[i]
            img1_idx = [x for x, val1 in img_feat1.items() if val1 != []]
            
            
            img_feat2 = all_img_feats[j]
            img2_idx= [y for y, val2 in img_feat2.items() if val2 != []]
            
            
            matched_idx= sorted(set(img1_idx) & set(img2_idx))
            
            
            img1_pts_list = [img_feat1[k] for k in matched_idx if k in img_feat1]
            img2_pts_list = [img_feat2[k] for k in matched_idx if k in img_feat2]
            
            total_num_shared[key_img_idx] = len(img1_pts_list)
                
            # img1_pts_arr = np.array(img1_pts_list)
            # img2_pts_arr = np.array(img2_pts_list)
            
            imgs_pts[key_img_idx] = [dict(zip(matched_idx,img1_pts_list)) , dict(zip(matched_idx, img2_pts_list))]
            imgs_idx[key_img_idx] = matched_idx
            
            seen_pairs.append([i,j])
            
#Finding pair of images which have most shared points
vals=[vals for vals in total_num_shared.values()]
max_place = np.array(np.where( vals == np.max(vals)))[0].tolist()
max_idx = []
for i in range(len(max_place)):
    max_idx.append(all_pair_names[max_place[i]])


#%% Computing internsic and extrinsic matrices
f_pix = 3992.15 # pixels
scale = 0.2

# Image dimensions after OpenCV auto-rotation
W = 4284
H = 5712

# Extracted EXIF tag
f_35mm = 25.0 

# Compute intrinsic parameters
d_max = max(W, H)
f_px = (f_35mm / 36.0) * d_max
cx = (W - 1) / 2.0
cy = (H - 1) / 2.0

# 3x3 Calibration Matrix K
K = np.array([
    [f_px * scale,  0.0,  cx * scale],
    [ 0.0, f_px * scale,  cy * scale],
    [ 0.0,  0.0, 1.0]], dtype=np.float64)
K = np.asarray(K, dtype=np.float32)
#%% Helper Function for computing triangulation angle

def compute_triangulation_angle(C1, C2, X):

    # X is (N, 3), C1 and C2 are (3,)
    ray1 = X - C1 
    ray2 = X - C2  

    # Compute Euclidean norm along axis 1 (per 3D point)
    norm1 = np.linalg.norm(ray1)  
    norm2 = np.linalg.norm(ray2)  

    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0

    cos_angle = np.dot(ray1, ray2.T) / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))
#%% Test scoring system
def pair_matrices(markers_list, p1, p2,W,H, min_markers = 3, thr=1.0, max_reproj = 2.0, min_pts_per_marker=6, angle_min = 5.0, angle_target = 30, n_ref=6, nonplanar_ref=0.05):
    if len(np.unique(markers_list)) < min_markers:
        return None
    E, mE = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, thr)
    if E is None or E.shape != (3, 3):
        return None
    
    _, R, t, pm = cv2.recoverPose(E, p1, p2, K, mask=mE.copy())
    v = pm.ravel() > 0
    if v.sum() == 0:
        return None
    q1, q2, mk = p1[v], p2[v], markers_list[v]

    # triangulate
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([R, t])
    X4 = cv2.triangulatePoints(P0, P1, q1.T, q2.T)
    X = (X4[:3] / X4[3]).T

    # cheirality + reprojection error
    def reproj(P, uv):
            h = (P @ np.hstack([X, np.ones((len(X), 1))]).T).T
            return np.linalg.norm(h[:, :2] / h[:, 2:3] - uv, axis=1)
        
    err = np.maximum(reproj(P0, q1), reproj(P1, q2))
    ok = (X[:, 2] > 0) & ((R @ X.T + t).T[:, 2] > 0) & (err < max_reproj)
    
    cnt = defaultdict(int)
    for m, o in zip(markers_list, ok ):
        cnt[m] += int(o)
        
    good_markers = [m for m, c in cnt.items() if c >= min_pts_per_marker]
    if len(good_markers) < min_markers:
        return None

    keep = ok & np.isin(mk, good_markers)

    X, q1, mk, err = X[keep], q1[keep], mk[keep], err[keep]
    
    if X.shape[0] == 0:
        return None
    
    # triangulation angle (median over points)
    C2 = (-R.T @ t).ravel()
    r1, r2 = X, X - C2
    cos = np.einsum('ij,ij->i', r1, r2) / (
        np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
    alpha = float(np.median(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    
    if alpha < angle_min:
        return None

    # non-planarity of ALL surviving points
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    nonplanar = float(s[2] / (s[1] + 1e-12))
    
    # # spread of marker centers in image 1
    # c2d = np.array([q1[mk == m].mean(0) for m in good_markers], np.float32)
    # if len(c2d) >= 3:
    #     spread = cv2.contourArea(cv2.convexHull(c2d)) / (W * H)
    # else:
    #    spread = 0.0

    
    n_m = len(good_markers)
    score = (min(n_m / n_ref, 1.0)
             * min(alpha / angle_target, 1.0)
             * min(nonplanar / nonplanar_ref, 1.0))
    print('score', score)
    return dict(score=float(score), n_markers=n_m, alpha=alpha,
                nonplanar=nonplanar,
                reproj=float(np.median(err)))

def select_best_initial_pair(candidate_pairs_matches):
    scores_log ={}
    best_score = -1.0
    best_pair = None
    
    for key, val in candidate_pairs_matches.items():
        if val[0] != {}:
            markers_arr= np.array([int(idxs[3:-2]) for idxs in val[0].keys()])
    
            p1=np.array(list(val[0].values()))
            p2=np.array(list(val[1].values()))

            score_dict= pair_matrices(markers_arr, p1, p2, W, H)
            if score_dict != None:
                print(key)
                scores_log[key]=score_dict
                score = score_dict['score']
                if score > best_score:
                    best_score = score
                    best_pair = key
            
    return best_score, best_pair, scores_log
        
best_score, best_pair, scores_log = select_best_initial_pair(imgs_pts)
[cam0, cam1]=[int(x) for x in best_pair.split(',')]
imgs_idx_match = imgs_idx[str(cam0)+','+str(cam1)]
img1pts_dict , img2pts_dict = imgs_pts[str(cam0)+','+str(cam1)]
img1pts = np.array(list(img1pts_dict.values()), dtype=np.float32)
img2pts =np.array(list(img2pts_dict.values()), dtype=np.float32)            
    
            
            
            
    
    
    

    
#%% Visualizing epipolar lines
def draw_epipolar_geometry(img1, img2, F, matched_img_pts1,matched_img_pts2, num_matches, title):
    """
    Draw epipolar geometry for matched points
    
    For each match (up to 30):
    - Draw cross on matched point in image 1
    - Draw epipolar line in image 1 (using F.T @ pt2)
    - Draw cross on matched point in image 2
    - Draw epipolar line in image 2 (using F @ pt1)
    
    Also draws epipoles (e1, e2) — where all epipolar lines meet
    """
    img1_vis = img1.copy()
    img2_vis = img2.copy()

    h1, w1   = img1.shape[:2]
    h2, w2   = img2.shape[:2]

    #  Compute epipoles using nullspace of F and F.T
    # e1 = nullspace(F)   → epipole in image 1
    # e2 = nullspace(F.T) → epipole in image 2
    # Compute F from E using the intrinsic matrix K

    _, _, Vt = np.linalg.svd(F)
    e1       = Vt[-1]                    # last row of Vt = nullspace of F
    e1       = e1 / e1[2]               # normalize: e1 = e1 / e1(2)

    _, _, Vt = np.linalg.svd(F.T)
    e2       = Vt[-1]                    # nullspace of F.T
    e2       = e2 / e2[2]               # normalize

    print(f"Epipole 1: {e1[:2]}")
    print(f"Epipole 2: {e2[:2]}")

    #  Draw epipoles
    def draw_epipole(img, e, color=(0, 255, 255)):
        ex, ey = int(e[0]), int(e[1])
        h, w   = img.shape[:2]
        if 0 <= ex < w and 0 <= ey < h:
            cv2.circle(img, (ex, ey), 8, color, -1)

    draw_epipole(img1_vis, e1)
    draw_epipole(img2_vis, e2)

    #  Helper: draw cross on a point
    def draw_cross(img, pt, color=(0, 255, 0), size=5):
        x, y = int(pt[0]), int(pt[1])
        cv2.line(img, (x-size, y), (x+size, y), color, 1)
        cv2.line(img, (x, y-size), (x, y+size), color, 1)

    #  Helper: draw epipolar line
    # line equation: ax + by + c = 0
    def draw_line(img, slope, color=(0, 0, 255)):
        h, w  = img.shape[:2]
        a, b, c = slope[0], slope[1], slope[2]
        if abs(b) > 1e-6:
            # find two points on the line
            x0 = 0
            y0 = int(-c / b)
            x1 = w
            y1 = int(-(c + a * w) / b)
            # clip to image bounds
            # y0 = max(0, min(h-1, y0))
            # y1 = max(0, min(h-1, y1))
            cv2.line(img, (x0, y0), (x1, y1), color, 1)
        elif abs(a) > 1e-6:
            # vertical line
            x  = int(-c / a)
            # if 0 <= x < w:
            cv2.line(img, (x, 0), (x, h-1), color, 1)

    #  Draw matches and epipolar lines (up to 30)
    # Random colors for each match
    np.random.seed(42)
    
    

    for i in range(num_matches):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        pt1   = matched_img_pts1[i].astype(np.float64)
        pt2   = matched_img_pts2[i].astype(np.float64)
        # Draw cross on pt1 in image 1
        draw_cross(img1_vis, pt1, color=color)

        #  Draw epipolar line in image 1
        # slope = F.T @ pt2_homogeneous
        pt2_h  = np.array([pt2[0], pt2[1], 1.0])
        slope1 = F.T @ pt2_h
        draw_line(img1_vis, slope1, color=color)

        #  Draw cross on pt2 in image 2
        draw_cross(img2_vis, pt2, color=color)

        #  Draw epipolar line in image 2
        # slope = F @ pt1_homogeneous
        pt1_h  = np.array([pt1[0], pt1[1], 1.0])
        slope2 = F @ pt1_h
        draw_line(img2_vis, slope2, color=color)

    #  Combine images side by side
    # Make sure both have same height
    if h1 != h2:
        scale    = h1 / h2
        img2_vis = cv2.resize(img2_vis, (int(w2 * scale), h1))

    combined = np.hstack([img1_vis, img2_vis])

    # plot combined
    fig, ax = plt.subplots(1,1)
    plt.imshow(combined)
    ax.set_title(title)
    ax.axis('off')

    return combined          
#%% Matched Points between view cam0 and cam1
pts0, pts1, keys = [], [], []
for key, views in tracks.items():
    if cam0 in views and cam1 in views:
        pts0.append(views[cam0])
        pts1.append(views[cam1])
        keys.append(key)
        
# Check Number of Points
if len(pts0) < 5:
    raise ValueError("Not enough overlapping markers between Image 0 and Image 1 to initialize.")
    
# Ensure inputs are float32/float64 (N, 2)
img1pts = np.asarray(pts0, dtype=np.float32)
img2pts = np.asarray(pts1, dtype=np.float32)

#  Compute Fundamental Matrix
#F, mask = cv2.findFundamentalMat(img1pts, img2pts, method=cv2.FM_8POINT)
F_ransac, mask_ransac = cv2.findFundamentalMat(img1pts,img2pts, method=cv2.FM_RANSAC,ransacReprojThreshold=1.5,confidence=0.99,maxIters=2000)

# Plotting epipolar line
scale = 0.2
image0 =cv2.imread(image_path[cam0])
image0 = cv2.cvtColor(image0, cv2.COLOR_BGR2RGB)
image0 = cv2.resize(image0, (0,0), fx = scale, fy= scale)

image1 =cv2.imread(image_path[cam1])
image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
image1 = cv2.resize(image1, (0,0), fx = scale, fy= scale)

draw_epipolar_geometry(image0, image1, F_ransac, img1pts , img2pts, len(img1pts), 'Epipolar line between first and second image')

# Compute E from F using matrix multiplication
E = K.T @ F_ransac @ K

# Compute relative R and relative t
_, R_rel, t_rel, pose_mask = cv2.recoverPose(E, img1pts, img2pts, K, mask=mask_ransac)
R_rel = np.array(R_rel, dtype=np.float64)
t_rel = np.array(t_rel, dtype=np.float64)

# Convert R Matrix to vector
rvec_rel, _ = cv2.Rodrigues(R_rel)

# Check the number of inliers
inlier_ratio_per = float((np.sum(pose_mask)) / (len(img1pts))* 100)
print('Inlier Ratio =',inlier_ratio_per)

if inlier_ratio_per >= 30:    
    # Keep just Valid Points
    valid = (pose_mask.ravel() > 0)
    img1pts_valid = img1pts[valid]
    img2pts_valid = img2pts[valid]
    imgs_idx_match_valid = np.array(imgs_idx_match)[valid].tolist()
else:
    print('The Initial Image Pair Failed During Pose Estimation')

# Intial outliers
initial_outliers_keys = np.array(keys)[pose_mask.ravel() == 0].tolist()
initial_outiler_loc0 = np.array(pts0)[pose_mask.ravel() == 0].tolist()
initial_outiler_loc1 = np.array(pts1)[pose_mask.ravel() == 0].tolist()
pts_dict1 = {key: val for key, val in zip(initial_outliers_keys, initial_outiler_loc0)}
pts_dict2 = {key: val for key, val in zip(initial_outliers_keys, initial_outiler_loc1)}

# Visualize Initial Outliers
def visualize_labeled_matches(img1_path, img2_path, pts_dict1, pts_dict2):
    img1 = cv2.imread(img1_path)
    img1 = cv2.resize(img1, (0, 0), fx=scale, fy=scale)
    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2 = cv2.imread(img2_path)
    img2 = cv2.resize(img2, (0, 0), fx=scale, fy=scale)
    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    h1, w1, _ = img1.shape
    h2, w2, _ = img2.shape
    canvas_height = max(h1, h2)
    canvas_width = w1 + w2
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:w1 + w2] = img2
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(canvas)
    common_keys = [k for k in pts_dict1 if k in pts_dict2 and len(pts_dict1[k]) == 2 and len(pts_dict2[k]) == 2]
    cmap = plt.colormaps['gist_rainbow'].resampled(len(common_keys))
    for i, key in enumerate(common_keys):
        pt1 = pts_dict1[key]
        pt2 = pts_dict2[key]
        x1, y1 = float(pt1[0]), float(pt1[1])
        x2, y2 = float(pt2[0]) + w1, float(pt2[1])
        color = cmap(i)[:3]
        #ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.5, alpha=0.8)
        ax.scatter([x1, x2], [y1, y2], color=[color], s=40, zorder=3)
        ax.text(x1, y1 - 10, key, color='white', fontsize=8, fontweight='bold', ha='center', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2'))
        ax.text(x2, y2 - 10, key, color='white', fontsize=8, fontweight='bold', ha='center', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2'))
    plt.title(f"Initial Outliers ({len(common_keys)} Points)", fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
img0_path = image_path[cam0]
img1_path = image_path[cam1]
visualize_labeled_matches(img0_path, img1_path, pts_dict1, pts_dict2)
#%% SfM Process
# Helper Function
def reproj_point(P, X, K):
    if X.shape[1] == 3:
        X = np.hstack([X, np.ones((X.shape[0], 1))])

    rep_pts1 = K @ P @ X.T
    out = cv2.convertPointsFromHomogeneous(rep_pts1.T)[:,0,:]
    return out

# def compute_grid_coverage(points_2d, width, height, grid_rows=4, grid_cols=4, min_occupied_ratio=0.15):
#     """
#     Computes spatial distribution of 2D points over a grid.
#     Rejects frames where points are clustered into a tiny degenerate region.
#     """
#     if len(points_2d) == 0:
#         return 0.0, False

#     cell_w = width / grid_cols
#     cell_h = height / grid_rows

#     occupied_cells = set()
#     for pt in points_2d:
#         col = int(np.clip(pt[0] // cell_w, 0, grid_cols - 1))
#         row = int(np.clip(pt[1] // cell_h, 0, grid_rows - 1))
#         occupied_cells.add((row, col))

#     ratio = len(occupied_cells) / float(grid_rows * grid_cols)
#     return ratio, ratio >= min_occupied_ratio

t1 =time()

min_pnp_inliers = 6
min_inlier_ratio = 0.30
max_reproj_error_px= 10.0
min_triangulation_angle_deg=2.0,
dist_coeffs = np.zeros((5, 1), dtype=np.float64)

#Compute P0 and P1
P0 = np.hstack((np.eye(3), np.zeros((3,1))))
P1 = np.hstack((R_rel, t_rel))

# Dedine Some Variables
point_cloud =np.zeros((0,3))
points_3d = {}
error_px = []



# Storing Camera Matrices
poses ={0: P0 , 1: P1}

# Homogenization AND Nrmalization Points of Image1 and Image2
img1ptsHom = cv2.convertPointsToHomogeneous(img1pts_valid)[:,0,:]
img2ptsHom = cv2.convertPointsToHomogeneous(img2pts_valid)[:,0,:]

img1ptsNorm = (np.linalg.inv(K).dot(img1ptsHom.T)).T
img2ptsNorm = (np.linalg.inv(K).dot(img2ptsHom.T)).T

img1ptsNorm = cv2.convertPointsFromHomogeneous(img1ptsNorm)[:,0,:]
img2ptsNorm = cv2.convertPointsFromHomogeneous(img2ptsNorm)[:,0,:]

# Triangulation Between Image1 and Image2
pts4d = cv2.triangulatePoints(P0, P1, img1ptsNorm.T, img2ptsNorm.T)

# Dehomogenization of Triangulated Points
pts3d = cv2.convertPointsFromHomogeneous(pts4d.T)[:,0,:]

# Some Required Variable for Visualization
x_span = pts3d[:, 0].max() - pts3d[:, 0].min()
y_span = pts3d[:, 1].max() - pts3d[:, 1].min()
offset_x = x_span * 0.01
offset_y = y_span * 0.01

# Visulaization of Triangulated Points (for image1 and image2)
for angle in range(0, 360, 20):
    fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
    ax.scatter(pts3d[:,0], pts3d[:,1], pts3d[:,2], c=pts3d[:,2], cmap='viridis', s=30)

    for idx, (x, y, z) in zip(imgs_idx_match_valid, pts3d) :
        ax.text(x + offset_x, y - offset_y, z, str(idx), color='white', fontsize=6, fontweight='bold',
                 bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', boxstyle='round,pad=0.2'))
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title(f'view 0 and 1 [Angle view:{angle} degrees]')
    ax.view_init(elev=20, azim=angle)
    plt.show()
    

# Computing Projected Points
proj_img1pts = reproj_point(P0, pts3d, K)
proj_img2pts = reproj_point(P1, pts3d, K)

# Computing Projection Error
err1 = np.mean(np.sqrt(np.sum((img1pts_valid- proj_img1pts)**2,axis=-1)))
err2 = np.mean(np.sqrt(np.sum((img2pts_valid- proj_img2pts)**2,axis=-1)))
error_px.extend([err1, err2])

# Adding to points_3d 
reconstructed_idx = imgs_idx_match_valid
points_3d = {key: value.tolist() for key, value in zip(reconstructed_idx , pts3d)}  
# ==========================================
    #Phase 1: Incremental Registration
# ==========================================
num_images = len(image_path) 
unregistered_images = set(range(2, num_images))

sfm_outliers_chirality = {}

sfm_outliers_parallex = {}

sfm_outliers_error = {}

while unregistered_images:
    # Next-Best-View Selection
    best_candidate = None
    best_candidate_matches = -1
    
    for candidate_idx in unregistered_images:
        num_2d_3d = sum(1 for key, views in tracks.items() if candidate_idx in views and key in points_3d)
        
        if num_2d_3d > best_candidate_matches:
            best_candidate_matches = num_2d_3d
            best_candidate = candidate_idx
    print(f'Best Candid: {best_candidate} ')   
            
    if best_candidate is None or best_candidate_matches < min_pnp_inliers:
        print(f"[WARNING] No candidate image satisfies min correspondence criteria (Best matches: {best_candidate_matches}). Stopping incremental registration.")
        break
    
    img_idx = best_candidate
    unregistered_images.remove(img_idx)
   
    # Collect 2D-3D correspondences
    object_pts, image_pts, matched_keys = [], [], []
    for key, views in tracks.items():
        if img_idx in views and key in points_3d:
            object_pts.append(points_3d[key])
            image_pts.append(views[img_idx])
            matched_keys.append(key)

        
    object_pts = np.array(object_pts, dtype=np.float32)
    image_pts = np.array(image_pts, dtype=np.float32)
    
    # #  Spatial Grid Coverage Check
    # coverage, is_covered = compute_grid_coverage(image_pts, W, H)
    # if not is_covered:
    #     print(f"[REJECT] Image {img_idx}: Poor spatial feature coverage ({coverage*100:.1f}%).")
    #     continue
    
    # Robust PnP Estimation with RANSAC
    success_ransac, rvec_ransac, tvec_ransac, inliers = cv2.solvePnPRansac(object_pts, image_pts, K, dist_coeffs, reprojectionError=max_reproj_error_px, confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)

    if not success_ransac or inliers is None:
        print(f"[REJECT] Image {img_idx}: PnP RANSAC failed to solve.")
        continue
    inlier_indices = inliers.ravel()
    num_inliers = len(inlier_indices)
    inlier_ratio = num_inliers / float(len(object_pts))
    
    # Check inlier count and ratio thresholds
    if (num_inliers < min_pnp_inliers or inlier_ratio < min_inlier_ratio):
        print(f"[REJECT] Image {img_idx}: Failed inlier check (Inliers: {num_inliers}, Ratio: {inlier_ratio:.2f}).")
        continue
  
    # Inlier Pose Refinement (Non-Linear Least Squares)
    obj_inliers = object_pts[inlier_indices]
    img_inliers = image_pts[inlier_indices]

    success_refine, rvec, tvec = cv2.solvePnP(obj_inliers, img_inliers, K, dist_coeffs, rvec=rvec_ransac, tvec=tvec_ransac, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    R_matrix, _ = cv2.Rodrigues(rvec)
    if not success_refine:
        print(f"[REJECT] Image {img_idx}: Non-linear pose refinement failed.")
        continue
    
    # Check Mean Reprojection Error
    projected = reproj_point(np.hstack((R_matrix, tvec)), obj_inliers, K)
    mean_err = np.mean(np.linalg.norm(img_inliers - projected.reshape(-1, 2), axis=1))
    print('mean_error', mean_err)
    if mean_err > max_reproj_error_px:
        print(f"[REJECT] Image {img_idx}: Reprojection error too high ({mean_err:.2f} px).")
        continue

    # Commit Pose
    poses[img_idx] = np.hstack((R_matrix, tvec))
    cam_center_new = -R_matrix.T @ tvec.flatten()
    
    print(f"[ACCEPT] Image {img_idx} registered: {num_inliers}/{len(object_pts)} inliers ({inlier_ratio*100:.1f}%), Reproj Error: {mean_err:.2f} px")
  
    #  Triangulate New Points with Parallax & Chirality Checks
    P_new = poses[img_idx]
    newly_triangulated = 0
    
    for key, views in tracks.items():
        if key not in points_3d and img_idx in views:
            for reg_idx in sorted(poses.keys()):
                #print(reg_idx)
                if reg_idx == img_idx or reg_idx not in views:
                    #print('rejected')
                    #print(reg_idx)
                    #print('-------------------')
                    continue
                # print('accepted')
                # print('-------------------')
                P_old = poses[reg_idx]
                R_old = poses[reg_idx][:, :3]
                t_old = poses[reg_idx][:, 3]
                cam_center_old = -R_old.T @ t_old
                
                x_old = np.array(views[reg_idx]).reshape(1,2)
                # Homogenize a Normalize x_old
                x_oldHom = cv2.convertPointsToHomogeneous(x_old)[:,0,:]
                x_oldNorm = (np.linalg.inv(K).dot(x_oldHom.T)).T
                x_oldNorm = cv2.convertPointsFromHomogeneous(x_oldNorm)[:,0,:]

                x_new = np.array(views[img_idx]).reshape(1,2)
                # Homogenize a Normalize x_new
                x_newHom = cv2.convertPointsToHomogeneous(x_new)[:,0,:]
                x_newNorm = (np.linalg.inv(K).dot(x_newHom.T)).T
                x_newNorm = cv2.convertPointsFromHomogeneous(x_newNorm)[:,0,:]
                
                X_h = cv2.triangulatePoints(P_old, P_new, x_oldNorm.T, x_newNorm.T)
                X = cv2.convertPointsFromHomogeneous(X_h.T)[:, 0, :]
                #X = (X_h[:3] / (X_h[3] + 1e-9)).flatten()
                # Cheirality check (both cameras see point in front)
                z_old = (R_old @ X.T + t_old[:, np.newaxis])[2]
                z_new = (R_matrix @ X.T + tvec)[2]

                if z_old <= 0 or z_new <= 0:
                    sfm_outliers_chirality[key] = {reg_idx: x_old.ravel().tolist(), img_idx: x_new.ravel().tolist()}
                    continue
                
                # Parallax / Triangulation angle check
                angle = compute_triangulation_angle(cam_center_old, cam_center_new, X)
                if angle < min_triangulation_angle_deg:
                    sfm_outliers_parallex[key] = {reg_idx: x_old.ravel().tolist(), img_idx: x_new.ravel().tolist()}

                    continue
                
                # Reprojection check for newly created point
                p_old_proj = reproj_point(P_old, X, K)
                p_new_proj = reproj_point(P_new, X, K)
                
                err_old = np.linalg.norm((np.array(views[reg_idx]).reshape(1,2) - p_old_proj), axis = 1) 
                err_new = np.linalg.norm((np.array(views[img_idx]).reshape(1,2) - p_new_proj), axis = 1)
                    
                if (err_old < max_reproj_error_px and err_new < max_reproj_error_px):
                    points_3d[key] = X.flatten().tolist()
                    newly_triangulated += 1
                    break
                else:
                    sfm_outliers_error[key] = {reg_idx: x_old.ravel().tolist(), img_idx: x_new.ravel().tolist()}

    print(f"-> Triangulated {newly_triangulated} new 3D points. Total: {len(points_3d)}")
    
# Visulize the pints_3d before BA
images = []
for angle in range(0, 360, 20):
    fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
    points_3d_arr = np.array([vals for vals in points_3d.values()])
    ax.scatter(points_3d_arr[:, 0], points_3d_arr[:, 1], points_3d_arr[:, 2], c='blue', s=30)

#     # for idx, (x, y, z) in new_points_dict.items():
#     #     ax.text(x + offset_x, y - offset_y, z, str(idx), color='white', fontsize=5, fontweight='bold', bbox=dict(facecolor='black', alpha=0.5, edgecolor='none', boxstyle='round,pad=0.2'))

    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title(f'Reconstructed Point Before BA [Angle view:{angle}°]')
    ax.view_init(elev=20, azim=angle)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=80, bbox_inches='tight')
    buf.seek(0)

    img = Image.open(buf)
    images.append(img.copy())

    buf.close()
    plt.close(fig)

gif_filename =  os.path.join(img_dir, 'reconstruction_3d_bofore_ba_2.gif')
images[0].save(gif_filename, save_all=True, append_images=images[1:], duration=200, loop=0)
print(f"GIF saved successfully: {gif_filename}")

#% Bundle Adjustment
# ==========================================
# Phase 5: Bundle Adjustment & GIF Generation
# ==========================================
# Helper function
# def pack_parameters(poses, points_3d, point_keys):
#     x0 = []
#     registered_images = sorted([i for i in poses.keys() if i != 0])
#     for i in registered_images:
#         R = poses[i][:, :3]
#         t = poses[i][:, 3]
#         rvec, _ = cv2.Rodrigues(R)
#         x0.extend(rvec.flatten())
#         x0.extend(t.flatten())
#     for key in point_keys:
#         x0.extend(points_3d[key])
        
#     return np.array(x0, dtype=np.float64), registered_images

# point_keys = points_3d.keys()

# x0 = pack_parameters(poses, points_3d, point_keys)

# def unpack_parameters(x0, registered_images, point_keys):
#     poses = {0: np.hstack((np.eye(3), np.zeros((3, 1))))}
#     idx = 0
#     for i in registered_images:
#         rvec = x0[idx:idx+3]
#         t = x0[idx+3:idx+6].reshape(3, 1)
#         R, _ = cv2.Rodrigues(rvec)
#         poses[i] = np.hstack((R, t))
#         idx += 6
        
#     points_3d = {}
#     for key in point_keys:
#         points_3d[key] = x0[idx:idx+3]
#         idx += 3
#     return poses, points_3d

# #iteration_count = 0
# def bundle_adjustment_residuals(x0, registered_images, point_keys, feature_tracks):
#     #global iteration_count
#     #iteration_count += 1
    
#     poses, points_3d = unpack_parameters(x0, registered_images, point_keys)
#     residuals = []

#     for key in point_keys:
#         X = np.array(points_3d[key]).reshape(1,3)
#         for img_idx, observed_pt in feature_tracks[key].items():
#             if img_idx in poses:
#                 P = poses[img_idx]
#                 projected = reproj_point(P, X, K)
#                 error = projected.flatten() - observed_pt
#                 residuals.extend(error)
#                 # current_cost = 0.5 * np.sum(error**2)
#                 # # Manually print progress to the IPython console
#                 # print(f"Iteration {iteration_count:4d} | Current Cost: {current_cost:12.6e}")
#     return np.array(residuals, dtype=np.float64)

# # def verbose_bundle_residuals(params, *args):
# #     global iteration_counter, last_cost
    
# #     # Compute the standard residual vector
# #     r = bundle_adjustment_residuals(params, *args)
    
# #     # Calculate current least-squares cost: 0.5 * sum(r^2)
# #     cost = 0.5 * np.sum(r**2)
    
# #     # Only print when a full step occurs (filtering out finite-difference sub-evaluations)
# #     if last_cost is None or abs(cost - last_cost) > 1e-4:
# #         rmse = np.sqrt(np.mean(r**2))
# #         print(f"Iter {iteration_counter:3d} | Cost: {cost:12.4f} | Mean Reprojection Error: {rmse:6.3f} px")
# #         iteration_counter += 1
# #         last_cost = cost
        
# #     return r

# def optimize_bundle_adjustment(poses, points_3d, feature_tracks):
#     point_keys = list(points_3d.keys())
#     x0, registered_images = pack_parameters(poses, points_3d, point_keys)
    
#     res = least_squares(bundle_adjustment_residuals, x0, method='trf', verbose=2, loss='huber',ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=500, args=(registered_images, point_keys, feature_tracks))
#     #     ftol=1e-4, method='trf', args=(registered_images, point_keys, feature_tracks))
#     #res = least_squares(bundle_adjustment_residuals, x0, x_scale='jac', loss='soft_l1', f_scale=1.0, ftol=1e-4, method='trf', verbose=2, args=(registered_images, point_keys, feature_tracks))

#     return unpack_parameters(res.x, registered_images, point_keys)


# refined_poses , refined_points_3d = optimize_bundle_adjustment(poses, points_3d, tracks)


from scipy.sparse import lil_matrix

def pack_parameters(poses, points_3d, point_keys):
    x0 = []
    registered_images = sorted([i for i in poses.keys() if i != 0])
    
    # 1. Pack Camera Extrinsics (6 params each)
    for i in registered_images:
        R = poses[i][:, :3]
        t = poses[i][:, 3]
        rvec, _ = cv2.Rodrigues(R)
        x0.extend(rvec.flatten())
        x0.extend(t.flatten())
        
    # 2. Pack 3D Points (3 params each)
    for key in point_keys:
        x0.extend(points_3d[key])
        
    return np.array(x0, dtype=np.float64), registered_images


def unpack_parameters(x0, registered_images, point_keys):
    # Anchor Camera 0 at Identity [I | 0]
    poses = {0: np.hstack((np.eye(3), np.zeros((3, 1))))}
    idx = 0
    
    # Unpack Camera Extrinsics
    for i in registered_images:
        rvec = x0[idx:idx+3]
        t = x0[idx+3:idx+6].reshape(3, 1)
        R, _ = cv2.Rodrigues(rvec)
        poses[i] = np.hstack((R, t))
        idx += 6
        
    # Unpack 3D Points
    points_3d = {}
    for key in point_keys:
        points_3d[key] = x0[idx:idx+3]
        idx += 3
        
    return poses, points_3d


def build_jac_sparsity(registered_images, point_keys, feature_tracks):
    """
    Constructs the binary sparsity pattern of the Jacobian.
    Cuts finite-difference evaluations from ~600 to ~15 per iteration.
    """
    cam_map = {img_id: i for i, img_id in enumerate(registered_images)}
    pt_map = {key: j for j, key in enumerate(point_keys)}
    
    n_cams = len(registered_images)
    n_pts = len(point_keys)
    n_params = n_cams * 6 + n_pts * 3
    
    # Count total residuals (2 per 2D observation)
    n_residuals = sum(
        2 for key in point_keys 
        for img_idx in feature_tracks.get(key, {}) 
        if img_idx in cam_map or img_idx == 0
    )
    
    A = lil_matrix((n_residuals, n_params), dtype=int)
    row_idx = 0
    
    for key in point_keys:
        pt_idx = pt_map[key]
        pt_col_start = n_cams * 6 + pt_idx * 3
        
        for img_idx in feature_tracks.get(key, {}):
            if img_idx == 0:
                # Camera 0 is fixed, only point parameters vary
                A[row_idx:row_idx+2, pt_col_start:pt_col_start+3] = 1
                row_idx += 2
            elif img_idx in cam_map:
                cam_col_start = cam_map[img_idx] * 6
                # Camera extrinsics affect these 2 rows
                A[row_idx:row_idx+2, cam_col_start:cam_col_start+6] = 1
                # 3D point affects these 2 rows
                A[row_idx:row_idx+2, pt_col_start:pt_col_start+3] = 1
                row_idx += 2
                
    return A.tocsc()


def bundle_adjustment_residuals(x0, registered_images, point_keys, feature_tracks, K):
    poses, points_3d = unpack_parameters(x0, registered_images, point_keys)
    residuals = []

    for key in point_keys:
        X = np.array(points_3d[key], dtype=np.float64).reshape(1, 3)
        for img_idx, observed_pt in feature_tracks.get(key, {}).items():
            if img_idx in poses:
                P = poses[img_idx]
                projected = reproj_point(P, X, K)
                error = projected.flatten() - observed_pt
                residuals.extend(error)
                
    return np.array(residuals, dtype=np.float64)


def optimize_bundle_adjustment(poses, points_3d, feature_tracks, K):
    # Ensure point_keys has a deterministic order as a list
    point_keys = sorted(list(points_3d.keys()))
    
    x0, registered_images = pack_parameters(poses, points_3d, point_keys)
    
    # 1. Build Sparsity Structure
    A_sparsity = build_jac_sparsity(registered_images, point_keys, feature_tracks)
    
    # 2. Run Robust Optimizer
    res = least_squares(
        bundle_adjustment_residuals, 
        x0, 
        jac_sparsity=A_sparsity,
        method='trf',             # Fast trust-region solver supporting sparsity
        loss='soft_l1',           # Robust Huber-like loss against noisy correspondences
        f_scale=1.0,              # Threshold in pixels for inlier/outlier weighting
        verbose=2,                # Real-time console progress table
        ftol=1e-5,                # Realistic convergence threshold
        xtol=1e-5, 
        gtol=1e-5, 
        max_nfev=200, 
        args=(registered_images, point_keys, feature_tracks, K)
    )
    
    return unpack_parameters(res.x, registered_images, point_keys)


#Run Optimization
refined_poses, refined_points_3d = optimize_bundle_adjustment(poses, points_3d, tracks, K)

# Printing Running time
t2 = time()
print( 'SfM time is:', t2 - t1)

# Visualize Reconstructed Points After Bundle Adjustment
frames = []
for angle in range(0, 360, 20):
    fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
    for key in points_3d.keys():
        ax.scatter(refined_points_3d[key][0], refined_points_3d[key][1], refined_points_3d[key][2], c='blue', s=30)
        
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title(f'Reconstructed Points After BA [Angle view:{angle}°]')
    ax.view_init(elev=20, azim=angle)
    #plt.show()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=80, bbox_inches='tight')
    buf.seek(0)

    img = Image.open(buf)
    frames.append(img.copy())

    buf.close()
    plt.close(fig)

gif_filename = os.path.join(img_dir, 'reconstruction_3d_after_ba_2.gif')
frames[0].save(gif_filename, save_all=True, append_images=frames[1:], duration=200, loop=0)
print(f"GIF saved successfully: {gif_filename}")

#%% Evaluate Length of Fiducials
L_gt_val = 14 #mm

# Group keys by their group index 
groups = {}
sides_list = []
for key in refined_points_3d.keys():
    try:
        # Extracts integer right after 'idx' and before '_'
        group_idx = int(key.split("_")[0].replace("idx", ""))
        if group_idx not in groups:
            groups[group_idx] = []
        if key[-1] in ['0', '2', '6', '8' ]:
            groups[group_idx].append(key)
    except Exception:
        continue
    
#compute distance between
fid_length_px_dict = {}

for keys, vals in groups.items():
    if len(vals) != 4:
        print('skipped', keys)
        continue

    c1 = c2 = c3 = c4 = None
    for val in vals:
        if val[-1] == '0':
            c1 = np.array(refined_points_3d[val])
        elif val[-1] == '2':
            c2 = np.array(refined_points_3d[val])
        elif val[-1] == '6':
            c3 = np.array(refined_points_3d[val])
        elif val[-1] == '8':
            c4 = np.array(refined_points_3d[val])

    if any(c is None for c in (c1, c2, c3, c4)):
        print('missing corner', keys)
        continue

    sides = {'side1': float(np.linalg.norm(c1 - c2)),
        'side2': float(np.linalg.norm(c1 - c3)),
        'side3': float(np.linalg.norm(c2 - c4)),
        'side4': float(np.linalg.norm(c3 - c4))}
    fid_length_px_dict[keys] = sides
    sides_list.extend(sides.values())

L_rec_px = np.array(sides_list)


# Computing Mean of Reconstructed Length in px
mean_side_len_px = float(np.mean(L_rec_px))

# Convert Groun-Truth Length to Numpy Array
L_gt = np.full_like(L_rec_px, L_gt_val, dtype=float)

# Computing Scale Factor
scale1 = mean_side_len_px / L_gt_val

# Reconstructed Length in mm 
L_rec_mm = np.array(sides_list) / scale1

# Statistical Analysis of Length Measurements
mean_len_mm = np.mean(L_rec_mm)
median_len_mm =np.median(L_rec_mm)

# Round to nearest integer
rounded_lens = np.round(L_rec_mm)
mode_result = stats.mode(rounded_lens, axis=None)
mode_len_mm = mode_result.mode
std_dev_mm = np.std(L_rec_mm, ddof = 1) # Lower values indicate high precision and geometric rigidity.
cv_percent_mm = (std_dev_mm / mean_len_mm) #Rule of thumb: CV < 1-2 % indicates high reconstruction accuracy; CV > 5% suggests noticeable skew or non-uniform deformation.
min_len_mm, max_len_mm = np.min(L_rec_mm), np.max(L_rec_mm)
new_range_len = max_len_mm - min_len_mm

print(f"Ref Length    (mm)   : {L_gt_val:.2f}")
print(f"Mean Length   (mm)   : {mean_len_mm:.3f}")
print(f"Median Length (mm)   : {median_len_mm:.4f}")
print(f"Mode Length   (mm)   : {float(mode_len_mm):.2f}")
print(f"Std Deviation (mm)   : {std_dev_mm:.4f}")
print(f"Min / Max     (mm)   : {min_len_mm:.4f} / {max_len_mm:.4f}")
print(f"Total Range   (mm)   : {new_range_len:.4f}")

# Residual Error Analysis
abs_errors_mm = np.abs(L_rec_mm - L_gt)
mae_mm = np.mean(abs_errors_mm)
rmse_mm = np.sqrt(np.mean((L_rec_mm - L_gt)**2))
mape_pct_mm = np.mean(abs_errors_mm / L_gt) * 100
max_err_mm = np.max(abs_errors_mm)
min_err_mm = np.min(abs_errors_mm)

# Print Summary
print(f"Optimal Scale Factor (s) : {scale:.4f} mm/unit")
print(f"Mean Absolute Error (MAE): {mae_mm:.3f} mm")
print(f"Root Mean Sq Error (RMSE): {rmse_mm:.3f} mm")
print(f"Mean Rel Error (MAPE)    : {mape_pct_mm:.2f}%")
print(f"Max Absolute Error       : {max_err_mm:.3f} mm")
print(f"Min Absolute Error       : {min_err_mm:.3f} mm")

# Create a dictionary from length in mm
fid_length_mm_dict = {}
fid_abs_err_dict = {}
for key, inner_dict in fid_length_px_dict.items():
    inner_dict_copy = inner_dict.copy()
    for side in inner_dict:
        inner_dict[side] /= scale
        inner_dict_copy[side] = float(np.abs(inner_dict[side] - L_gt_val))
    fid_length_mm_dict[key] = inner_dict
    fid_abs_err_dict[key] = inner_dict_copy
