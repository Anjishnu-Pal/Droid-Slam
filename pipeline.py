import sys
import os
import cv2
import torch
import numpy as np
import urllib.request
import json
import base64
import time
from argparse import ArgumentParser
from scipy.spatial.transform import Rotation as R
from droid_slam.droid import Droid

# ==========================================
# 1. NETWORK RGB-D STREAM FROM LAPTOP
# ==========================================
def live_video_stream(intrinsics_array):
    # REPLACE WITH LAPTOP'S IP ADDRESS
    STREAM_URL = ""

    print(f"🔗 Pulling RGB-D frames from: {STREAM_URL}")
    print("\n🟢 LIVE STREAM ESTABLISHED!")
    print("🛑 Press Ctrl+C in this terminal window to STOP and save.")

    t = 0
    try:
        while True:
            req = urllib.request.Request(STREAM_URL)
            try:
                with urllib.request.urlopen(req, timeout=2) as response:
                    data = json.loads(response.read().decode())
            except Exception as e:
                print(f"⚠️ Network delay or error: {e}")
                time.sleep(0.1)
                continue
            
            if "error" in data:
                continue

            color_bytes = base64.b64decode(data['color'])
            depth_bytes = base64.b64decode(data['depth'])

            color_arr = np.frombuffer(color_bytes, dtype=np.uint8)
            depth_arr = np.frombuffer(depth_bytes, dtype=np.uint8)

            frame = cv2.imdecode(color_arr, cv2.IMREAD_COLOR)
            depth_img = cv2.imdecode(depth_arr, cv2.IMREAD_ANYDEPTH)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_tensor = torch.as_tensor(image).permute(2, 0, 1).float()
            
            # Format Depth tensor (RealSense uses mm, DROID needs meters)
            depth_tensor = torch.as_tensor(depth_img).float() / 1000.0

            yield t, image_tensor[None], depth_tensor, intrinsics_array
            t += 1
            
    except KeyboardInterrupt:
        print("\n🛑 Stop signal received. Finalizing 3D structure...")

# ==========================================
# 2. MAIN PIPELINE
# ==========================================
def run_live_pipeline():
    output_dir = os.path.join(os.getcwd(), "Live_SLAM_Outputs")
    os.makedirs(output_dir, exist_ok=True)
    traj_path = os.path.join(output_dir, "live_trajectory.npy")

    # Accurate Factory Intrinsics
    fx, fy, cx, cy = 604.8649, 604.8693, 310.4510, 261.3006
    intrinsics = torch.tensor([fx, fy, cx, cy])

    print("🚀 Booting Neural Network on GPU...")
    
    class DroidArgs:
        weights = "droid.pth"
        buffer = 512
        image_size = [480, 640]
        stereo = False
        filter_thresh = 2.4
        disable_vis = True
        beta = 0.3
        warmup = 8
        keyframe_thresh = 4.0
        frontend_thresh = 16.0
        frontend_window = 25
        frontend_radius = 2
        frontend_nms = 1
        backend_thresh = 22.0
        backend_radius = 2
        backend_nms = 3
        backend_window = 25
        upsample = True

    args = DroidArgs()
    droid = Droid(args)
    
    os.makedirs("live_frames", exist_ok=True)
    os.makedirs("live_depths", exist_ok=True)
    frame_idx = 0
    last_frame = None
    
    try:
        for (t, image, depth, intrin) in live_video_stream(intrinsics):
            # Save Color Image
            img_np = image[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"live_frames/{frame_idx:05d}.jpg", img_np)
            
            # Save Raw 16-bit Depth Image (Convert back to millimeters for offline building)
            raw_depth = (depth.squeeze().cpu().numpy() * 1000.0).astype(np.uint16)
            cv2.imwrite(f"live_depths/{frame_idx:05d}.png", raw_depth)
            
            frame_idx += 1

            # Feed BOTH image and depth to DROID-SLAM
            droid.track(t, image, depth=depth, intrinsics=intrin)
            last_frame = (t, image, intrin)

    except KeyboardInterrupt:
        pass

    print("⚙️ Processing final Global Bundle Adjustment...")
    if last_frame is not None:
        droid.terminate([last_frame])

    print("💾 Saving Trajectory...")
    poses = droid.video.poses.cpu().numpy()
    np.save(traj_path, poses)

    print("\n" + "="*50)
    print("🎉 SLAM COMPLETE! Trajectory and Frames Saved.")
    print("👉 Now run 'generate_3d_map.py' to build the Point Cloud.")
    print("="*50)

if __name__ == "__main__":
   import torch.multiprocessing as mp
   mp.set_start_method('spawn', force=True)
   run_live_pipeline()
