import open3d as o3d
import glob
import numpy as np

print("🔨 Extracting a perfect single-frame 3D scan...")

# --- 1. Load the Middle Frame ---
# We grab a frame from the middle of your scan where the camera was likely steadiest
color_paths = sorted(glob.glob("live_frames/*.jpg"))
depth_paths = sorted(glob.glob("live_depths/*.png"))

if not color_paths or not depth_paths:
    raise FileNotFoundError("Could not find frames in live_frames/ or live_depths/")

mid_idx = len(color_paths) // 2

color = o3d.io.read_image(color_paths[mid_idx])
depth = o3d.io.read_image(depth_paths[mid_idx])

# --- 2. Accurate RealSense Intrinsics ---
fx, fy = 604.8649, 604.8693
cx, cy = 310.4510, 261.3006
width, height = 640, 480
intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)

# --- 3. Strict Depth Cropping ---
rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
    color, depth, depth_scale=1000.0, depth_trunc=4.0, convert_rgb_to_intensity=False
)

pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)

# --- 4. Coordinate Flip for Easy Viewing ---
# Flips the object right-side up for standard 3D viewers
flip_transform = np.array([[1, 0, 0, 0],
                           [0, -1, 0, 0],
                           [0, 0, -1, 0],
                           [0, 0, 0, 1]])
pcd.transform(flip_transform)

# --- 5. Clean and Save ---
print("🧹 Cleaning up stray noise...")
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

output_file = "Live_SLAM_Outputs/Perfect_Single_Object.ply"
o3d.io.write_point_cloud(output_file, pcd)

print(f"✅ Success! Saved perfect uncorrupted scan as {output_file}")
