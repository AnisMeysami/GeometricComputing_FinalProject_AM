# -*- coding: utf-8 -*-
"""
Created on Thu May  7 13:10:47 2026

@author: Anis Meysami
"""
# Importing Required Packages
import numpy as np
import os
import matplotlib.pyplot as plt
import trimesh
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN
import pandas as pd
import io
from PIL import Image
#%% Configuration & Naming 
ENABLE_CUSTOM_NAMES = False

CUSTOM_NAMES = {
    # --- cluster centroid labels ---
    "Cluster_0": "6",
    "Cluster_1": "-",
    "Cluster_2": "10",
    "Cluster_3": "-",
    "Cluster_4": "12",
    "Cluster_5": "-",
    "Cluster_6": "9",
    "Cluster_7": "15",
    "Cluster_8": "11",
    "Cluster_9": "8",
    "Cluster_10": "16",
    "Cluster_11": "-",
    "Cluster_12": "-",
    "Cluster_13": "5",
    "Cluster_14": "-",
    "Cluster_15": "-",
    "Cluster_16": "0",
    "Cluster_17": "1",
    "Cluster_18": "3",
    "Cluster_19": "4",
    "Cluster_20": "2",
    "Cluster_21": "7",
    "Cluster_22": "14",
    "Cluster_23": "13",
    # "Cluster_24": "7",
    # "Cluster_25": "-",
    # "Cluster_26": "-",
    # "Cluster_27": "5",
    # "Cluster_28": "-",
    # "Cluster_29": "3",
    # "Cluster_30": "4",
    # "Cluster_31": "-",
    # "Cluster_32": "-",
    # "Cluster_33": "-",
    # "Cluster_34": "2",
    # "Cluster_35": "-",
    # "Cluster_36": "-",
    # "Cluster_37": "16",
    # "Cluster_38": "15",
    
    # --- corner labels  (format: C<cluster_id>_P<1..4>) ---
    "C0_P1": "idx6_6",
    "C0_P2": "idx6_0",
    "C0_P3": "idx6_2",
    "C0_P4": "idx6_8",
    
    "C1_P1": "-",
    "C1_P2": "-",
    "C1_P3": "-",
    "C1_P4": "-",
    
    "C2_P1": "idx10_2",
    "C2_P2": "idx10_8",
    "C2_P3": "idx10_6",
    "C2_P4": "idx10_0",
    
    "C3_P1": "-",
    "C3_P2": "-",
    "C3_P3": "-",
    "C3_P4": "-",
    
    "C4_P1": "idx12_2",
    "C4_P2": "idx12_0",
    "C4_P3": "idx12_6",
    "C4_P4": "idx12_8",
    
    "C5_P1": "-",
    "C5_P2": "-",
    "C5_P3": "-",
    "C5_P4": "-",
    
    "C6_P1": "idx9_0",
    "C6_P2": "idx9_6",
    "C6_P3": "idx9_8",
    "C6_P4": "idx9_2",
    
    "C7_P1": "idx15_2",
    "C7_P2": "idx15_0",
    "C7_P3": "idx15_6",
    "C7_P4": "idx15_8",
    
    "C8_P1": "idx11_2",
    "C8_P2": "idx11_8",
    "C8_P3": "idx11_6",
    "C8_P4": "idx11_0",
    
    "C9_P1": "idx8_6",
    "C9_P2": "idx8_8",
    "C9_P3": "idx8_2",
    "C9_P4": "idx8_0",
    
    "C10_P1": "idx16_8",
    "C10_P2": "idx16_2",
    "C10_P3": "idx16_0",
    "C10_P4": "idx16_6",
    
    "C11_P1": "-",
    "C11_P2": "-",
    "C11_P3": "-",
    "C11_P4": "-",
    
    "C12_P1": "-",
    "C12_P2": "-",
    "C12_P3": "-",
    "C12_P4": "-",
    
    "C13_P1": "idx5_2",
    "C13_P2": "idx5_0",
    "C13_P3": "idx5_6",
    "C13_P4": "idx5_8",
    
    "C14_P1": "-",
    "C14_P2": "-",
    "C14_P3": "-",
    "C14_P4": "-",
    
    "C15_P1": "-",
    "C15_P2": "-",
    "C15_P3": "-",
    "C15_P4": "-",
    
    "C16_P1": "idx0_0",
    "C16_P2": "idx0_6",
    "C16_P3": "idx0_8",
    "C16_P4": "idx0_2",
    
    "C17_P1": "idx1_2",
    "C17_P2": "idx1_0",
    "C17_P3": "idx1_6",
    "C17_P4": "idx1_8",
    
    "C18_P1": "idx3_6",
    "C18_P2": "idx3_0",
    "C18_P3": "idx3_2",
    "C18_P4": "idx3_8",
    
    "C19_P1": "idx4_2",
    "C19_P2": "idx4_0",
    "C19_P3": "idx4_6",
    "C19_P4": "idx4_8",
    
    "C20_P1": "idx2_0",
    "C20_P2": "idx2_2",
    "C20_P3": "idx2_8",
    "C20_P4": "idx2_6",
    
    "C21_P1": "idx7_6",
    "C21_P2": "idx7_8",
    "C21_P3": "idx7_2",
    "C21_P4": "idx7_0",
    
    "C22_P1": "idx14_2",
    "C22_P2": "idx14_8",
    "C22_P3": "idx14_6",
    "C22_P4": "idx14_0",
    
    "C23_P1": "idx13_8",
    "C23_P2": "idx13_6",
    "C23_P3": "idx13_0",
    "C23_P4": "idx13_2"}
    
    # "C24_P1": "idx7_0",
    # "C24_P2": "idx7_2",
    # "C24_P3": "idx7_8",
    # "C24_P4": "idx7_6",
    
    # "C25_P1": "-",
    # "C25_P2": "-",
    # "C25_P3": "-",
    # "C25_P4": "-",
    
    # "C26_P1": "-",
    # "C26_P2": "-",
    # "C26_P3": "-",
    # "C26_P4": "-",
    
    # "C27_P1": "idx5_8",
    # "C27_P2": "idx5_2",
    # "C27_P3": "idx5_0",
    # "C27_P4": "idx5_6",
    
    # "C28_P1": "-",
    # "C28_P2": "-",
    # "C28_P3": "-",
    # "C28_P4": "-",
    
    # "C29_P1": "idx3_0",
    # "C29_P2": "idx3_2",
    # "C29_P3": "idx3_8",
    # "C29_P4": "idx3_6",
    
    # "C30_P1": "idx4_2",
    # "C30_P2": "idx4_8",
    # "C30_P3": "idx4_6",
    # "C30_P4": "idx4_0",
    
    # "C31_P1": "-",
    # "C31_P2": "-",
    # "C31_P3": "-",
    # "C31_P4": "-",
    
    # "C32_P1": "-",
    # "C32_P2": "-",
    # "C32_P3": "-",
    # "C32_P4": "-",
    
    # "C33_P1": "-",
    # "C33_P2": "-",
    # "C33_P3": "-",
    # "C33_P4": "-",
    
    # "C34_P1": "idx2_2",
    # "C34_P2": "idx2_8",
    # "C34_P3": "idx2_6",
    # "C34_P4": "idx2_0",
    
    # "C35_P1": "-",
    # "C35_P2": "-",
    # "C35_P3": "-",
    # "C35_P4": "-",
    
    # "C36_P1": "-",
    # "C36_P2": "-",
    # "C36_P3": "-",
    # "C36_P4": "-",
    
    # "C37_P1": "idx16_6",
    # "C37_P2": "idx16_8",
    # "C37_P3": "idx16_2",
    # "C37_P4": "idx16_0",
    
    # "C38_P1": "idx15_8",
    # "C38_P2": "idx15_2",
    # "C38_P3": "idx15_0",
    # "C38_P4": "idx15_6",
    # }

EXPORT_TO_TXT     = False       # Flip to True to export text coordinates
EXPORT_FILE_PATH  = os.path.join(os.getcwd(), "corners_export.txt")
EXPORT_ORDER      = "default"   # "default" or "custom"

# Output PLY path
file_dir        = r'C:\Users\Anis Meysami\Downloads\Image_Dataset\Data108\ThreeScanner\Evan_261008.ply'
EXPORT_PLY_PATH = os.path.join(os.path.dirname(file_dir), "reconstructed_result.ply")

PALETTE = [(1.0, 0.2, 0.2), (0.2, 0.9, 0.2), (0.2, 0.5, 1.0),(1.0, 0.85, 0.0), (0.8, 0.2, 1.0), (0.0, 0.9, 0.9), (1.0, 0.5, 0.0), (0.9, 0.0, 0.5)]
#%% Some Helper Function
def resolve_name(default_name: str) -> str:
    if ENABLE_CUSTOM_NAMES and default_name in CUSTOM_NAMES:
        return CUSTOM_NAMES[default_name]
    return default_name


def export_corners_to_txt(cluster_data: list, filepath: str, order: str):
    """Write corners and centroid coordinates to a formatted text file."""
    if order == "custom" and ENABLE_CUSTOM_NAMES and CUSTOM_NAMES:
        custom_keys = list(CUSTOM_NAMES.keys())
        cluster_key_order = [k for k in custom_keys if k.startswith("Cluster_")]
        corner_key_order  = [k for k in custom_keys if not k.startswith("Cluster_")]

        def cluster_sort_key(cd):
            dk = cd["cluster_default"]
            return cluster_key_order.index(dk) if dk in cluster_key_order else len(cluster_key_order)

        cluster_data = sorted(cluster_data, key=cluster_sort_key)

        for cd in cluster_data:
            def corner_sort_key(co, _ck=corner_key_order):
                dk = co["corner_default"]
                return _ck.index(dk) if dk in _ck else len(_ck)
            cd["corners"] = sorted(cd["corners"], key=corner_sort_key)

    with open(filepath, "w") as f:
        f.write("=" * 62 + "\n")
        f.write("  CORNERS EXPORT\n")
        f.write(f"  Order  : {order}\n")
        f.write(f"  Custom names active: {ENABLE_CUSTOM_NAMES}\n")
        f.write("=" * 62 + "\n\n")

        for cd in cluster_data:
            f.write(f"Cluster : {cd['cluster_display']}")
            if cd['cluster_display'] != cd['cluster_default']:
                f.write(f"  (default: {cd['cluster_default']})")
            f.write("\n")
            f.write(f"  Centroid : "
                    f"X={cd['centroid'][0]:.4f}  "
                    f"Y={cd['centroid'][1]:.4f}  "
                    f"Z={cd['centroid'][2]:.4f}\n")
            
            f.write(f"  {'Corner':<20}  {'X':>10}  {'Y':>10}  {'Z':>10}\n")
            f.write("  " + "-" * 54 + "\n")

            for co in cd["corners"]:
                label = co["corner_display"]
                if co["corner_display"] != co["corner_default"]:
                    label += f" ({co['corner_default']})"
                f.write(f"  {label:<20}  "
                        f"{co['coords'][0]:>10.4f}  "
                        f"{co['coords'][1]:>10.4f}  "
                        f"{co['coords'][2]:>10.4f}\n")
            f.write("\n")

    print(f"\n[EXPORT] Saved text -> {filepath}\n")

#%% Load & Filter Point Cloud
pcd = trimesh.load(file_dir)
points = np.asarray(pcd.vertices)
colors = np.asarray(pcd.visual.vertex_colors)

# Ensure colors scale properly
threshold = 0.7 * 255 
target_color = colors.min(axis=0)
mask = np.all(np.abs(colors - target_color) < threshold, axis=1)

filtered_points1 = points[~mask]
filtered_colors1 = colors[~mask]

# Ensure colors are uint8 [0, 255] for standard PLY compatibility
if filtered_colors1.max() <= 1.0:
    filtered_colors1 = (filtered_colors1 * 255).astype(np.uint8)
else:
    filtered_colors1 = filtered_colors1.astype(np.uint8)

# # Visulaize the result
for angle in range(0,360,40):
    fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
    ax.scatter(filtered_points1[:,0], filtered_points1[:,1], filtered_points1[:,2], c='blue', s=30)
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title(f'Output of 3D Scanner [Angle view:{angle}°]')
    ax.view_init(elev=20, azim=angle)
    plt.show()
#%% Clustering and Corner Finding
# DBSCAN Clustering
clustering = DBSCAN(eps=8.0, min_samples=3).fit(filtered_points1)
labels = clustering.labels_
unique_clusters = set(labels) - {-1}
num_clusters = len(unique_clusters)
min_cluster_size = 30


# Corner-Finding
def find_corners_3d(cluster_points, outer_size_mm=26.0, inner_size_mm=14.0):
    scale_ratio = inner_size_mm / outer_size_mm  # 14 / 26 ≈ 0.5385

    # 1. Best-fit plane via SVD
    centroid = cluster_points.mean(axis=0)
    centered = cluster_points - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    axis1  = Vt[0]
    axis2  = Vt[1]
    normal = Vt[2]

    # 2. Project points onto the local 2D marker plane
    project_x = np.dot(centered, axis1)
    project_y = np.dot(centered, axis2)
    pts2d = np.column_stack([project_x, project_y])

    try:
        hull = ConvexHull(pts2d)
        hull_pts = pts2d[hull.vertices]
    except Exception:
        hull_pts = pts2d

    # 3. Minimum Area Bounding Box (Rotating Calipers)
    min_area = np.inf
    best_corners_outer_2d = None
    best_corners_inner_2d = None

    edges = np.diff(np.vstack([hull_pts, hull_pts[0]]), axis=0)
    angles = np.arctan2(edges[:, 1], edges[:, 0])

    for angle in angles:
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = hull_pts @ R.T
        min_x, min_y = rotated.min(axis=0)
        max_x, max_y = rotated.max(axis=0)
        area = (max_x - min_x) * (max_y - min_y)

        if area < min_area:
            min_area = area
            R_inv = R.T

            # Center and half-extents of the outer box in aligned 2D coordinates
            cx = (min_x + max_x) / 2.0
            cy = (min_y + max_y) / 2.0
            hx = (max_x - min_x) / 2.0
            hy = (max_y - min_y) / 2.0

            # Outer box corners
            corners_outer_aligned = np.array([
                [cx - hx, cy - hy],
                [cx + hx, cy - hy],
                [cx + hx, cy + hy],
                [cx - hx, cy + hy]
            ])

            # Inner box corners (scaled toward center)
            hx_in = hx * scale_ratio
            hy_in = hy * scale_ratio
            corners_inner_aligned = np.array([
                [cx - hx_in, cy - hy_in],
                [cx + hx_in, cy - hy_in],
                [cx + hx_in, cy + hy_in],
                [cx - hx_in, cy + hy_in]
            ])

            best_corners_outer_2d = corners_outer_aligned @ R_inv.T
            best_corners_inner_2d = corners_inner_aligned @ R_inv.T

    # 4. Unproject 2D planar corners back to 3D space
    corners_outer_3d = centroid + best_corners_outer_2d[:, 0:1] * axis1 + best_corners_outer_2d[:, 1:2] * axis2
    corners_inner_3d = centroid + best_corners_inner_2d[:, 0:1] * axis1 + best_corners_inner_2d[:, 1:2] * axis2

    return corners_inner_3d, corners_outer_3d, normal, centroid, min_area


# Process Clusters
raw_cluster_candidates = []

print("\n" + "=" * 65)
print(f"  FOUND {num_clusters} CLUSTERS - COMPUTING AREAS")
print("=" * 65)

for cluster_id in range(num_clusters):
    cluster_mask = (labels == cluster_id)
    if cluster_mask.sum() < min_cluster_size:
        continue
    cluster_points = filtered_points1[cluster_mask]
    
    try:
        corners_inner, corners_outer, normal, centroid, area = find_corners_3d(cluster_points)
        default_cluster = f"Cluster_{cluster_id}"
        display_cluster = resolve_name(default_cluster)

        print(f"{default_cluster:<15} | Area: {area:8.2f} mm² | Points: {cluster_mask.sum()}")

        # Store Inner Corners
        inner_corner_list = []
        for i, corner in enumerate(corners_inner):
            default_corner = f"C{cluster_id}_P{i+1}"
            inner_corner_list.append({
                "corner_default": default_corner,
                "corner_display": resolve_name(default_corner),
                "coords":         np.asarray(corner, dtype=float)
            })

        # Store Outer Corners
        outer_corner_list = []
        for i, corner in enumerate(corners_outer):
            default_corner = f"C{cluster_id}_P{i+1}"
            outer_corner_list.append({
                "corner_default": default_corner,
                "corner_display": resolve_name(default_corner),
                "coords":         np.asarray(corner, dtype=float)
            })

        raw_cluster_candidates.append({
            "cluster_id":      cluster_id,
            "cluster_default": default_cluster,
            "cluster_display": display_cluster,
            "centroid":        np.asarray(centroid, dtype=float),
            "corners_inner":   inner_corner_list,
            "corners_outer":   outer_corner_list,
            "normal":          normal,
            "area":            area
        })

    except Exception as e:
        print(f"  Cluster {cluster_id} failed: {e}")

print("=" * 65)

# Filter by Area Similarity
all_areas = np.array([c["area"] for c in raw_cluster_candidates])
median_fiducial_area = np.median(all_areas)

# Allow a ±25% tolerance around the nominal fiducial area
AREA_TOLERANCE = 0.25  
area_min = median_fiducial_area * (1.0 - AREA_TOLERANCE)
area_max = median_fiducial_area * (1.0 + AREA_TOLERANCE)

print(f"\n[AREA FILTER] Reference Median Area : {median_fiducial_area:.2f} mm²")
print(f"[AREA FILTER] Accepted Area Range   : [{area_min:.2f}, {area_max:.2f}] mm²\n")

cluster_data = []

for cd in raw_cluster_candidates:
    if area_min <= cd["area"] <= area_max:
        cluster_data.append(cd)
        print(f"  ✓ KEEP: {cd['cluster_default']} (Area: {cd['area']:.2f} mm²)")
    else:
        print(f"  ✗ DROP: {cd['cluster_default']} (Area: {cd['area']:.2f} mm² -> outlier)")

print(f"\nRetained {len(cluster_data)} valid fiducial clusters after area filtering.\n")

# Flatten Inner and Outer corners for plotting
inner_locations = []
inner_labels = []
outer_locations = []
outer_labels = []

for cd in cluster_data:
    # if cd['cluster_id'] !=0:
    for c in cd['corners_inner']:
        
        inner_locations.append(c['coords'])
        inner_labels.append(c['corner_display'])
        
    for c in cd['corners_outer']:
        outer_locations.append(c['coords'])
        outer_labels.append(c['corner_display'])

inner_locations = np.array(inner_locations)
outer_locations = np.array(outer_locations)

# 3D Plotting (Inner in Blue, Outer in Red)
step = int(20)
frames = []
for angle in range(0, 360, step):     
    fig, ax = plt.subplots(figsize=(9, 8), subplot_kw={'projection': '3d'})     
    
    # Scatter inner (blue) and outer (red) corners
    ax.scatter(inner_locations[:, 0], inner_locations[:, 1], inner_locations[:, 2], 
               c='blue', s=35, label='Inner Corners (14mm)')
    # ax.scatter(outer_locations[:, 0], outer_locations[:, 1], outer_locations[:, 2], 
    #            c='red', s=35, label='Outer Corners (26mm)')
    
    # Inner corner text labels
    for (x, y, z), label in zip(inner_locations, inner_labels):
        
        # if label[1:3] == '6_' :#or label[1:3] =='1_':# or label[1:3] == '21':
        # # if label =='idx14_0' or label =='idx14_2':
        ax.text(x, y, z, str(label), color='blue', fontsize=5, fontweight='bold', 
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
        
    # Outer corner text labels
    # for (x, y, z), label in zip(outer_locations, outer_labels):
    #     ax.text(x, y, z, str(label), color='red', fontsize=5, fontweight='bold', 
    #             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
            
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title(f'Inner Corners [Angle view: {angle}°]')
    #ax.set_title(f'Inner & Outer Corners [Angle view: {angle}°]')
    ax.legend(loc='upper right')
    ax.view_init(elev=20, azim=angle)
    plt.show()
    
    # buf = io.BytesIO()
    # plt.savefig(buf, format="png", dpi=80, bbox_inches="tight")
    # buf.seek(0)

    # img = Image.open(buf)
    # frames.append(img.copy())

    # buf.close()
    # plt.close(fig)

folder_dir = os.path.dirname(file_dir)
gif_filename = os.path.join(folder_dir,"3D_scanner_output.gif")    
#frames[0].save(gif_filename, save_all=True, append_images=frames[1:], duration=200, loop=0)
print(f"GIF saved successfully: {gif_filename}")
#%% Extracting an excel file
# Combine into a dictionary
points_dict = dict(zip(inner_labels, inner_locations))
sorted_points_dict = dict(sorted(points_dict.items(), key=lambda item: [int(x) for x in item[0].replace("idx", "").split("_")]))

df = pd.DataFrame.from_dict(sorted_points_dict, orient="index")
df.columns = ["X", "Y", "Z"]
df.index.name = "Label"

# Export to Excel
excel_file_dir = os.path.join(folder_dir,"Real_world_Evan.xlsx")
df.to_excel(excel_file_dir, index=True)

