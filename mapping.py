#!/usr/bin/env python3
"""
Droid-Slam Mapping: 3D Point Cloud Generation

This module generates a clean 3D point cloud from the middle frame
of a SLAM scan, with automatic outlier removal.

Usage:
    python mapping.py
    python mapping.py --frame-index 0  # Use first frame
    python mapping.py --no-filter       # Skip outlier removal
"""

import open3d as o3d
import glob
import numpy as np
import logging
from argparse import ArgumentParser
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_point_cloud(frame_index=None, apply_filter=True, voxel_size=None):
    """
    Generate 3D point cloud from cached RGB-D frames.
    
    Args:
        frame_index: Index of frame to use (None = middle frame)
        apply_filter: Whether to apply statistical outlier removal
        voxel_size: Voxel size for downsampling (None = no downsampling)
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        logger.info("🔨 Extracting 3D point cloud from cached frames...")
        
        # Find frame and depth files
        frames_dir = Path("live_frames")
        depths_dir = Path("live_depths")
        
        if not frames_dir.exists() or not depths_dir.exists():
            logger.error(f"❌ Frame directories not found. Run pipeline.py first.")
            logger.error(f"   Expected: {frames_dir.resolve()}")
            logger.error(f"   Expected: {depths_dir.resolve()}")
            return False
        
        color_paths = sorted(frames_dir.glob("*.jpg"))
        depth_paths = sorted(depths_dir.glob("*.png"))
        
        if not color_paths or not depth_paths:
            logger.error("❌ No frames or depths found. Run pipeline.py first.")
            logger.error(f"   Checked: {frames_dir.resolve()}")
            logger.error(f"   Checked: {depths_dir.resolve()}")
            return False
        
        if len(color_paths) != len(depth_paths):
            logger.warning(f"⚠️ Frame count mismatch: {len(color_paths)} RGB vs {len(depth_paths)} Depth")
        
        logger.info(f"   Found {len(color_paths)} color frames and {len(depth_paths)} depth frames")
        
        # Select frame
        if frame_index is None:
            frame_index = len(color_paths) // 2
            logger.info(f"   Using middle frame (index {frame_index})")
        elif frame_index < 0 or frame_index >= len(color_paths):
            logger.error(f"❌ Invalid frame index {frame_index}. Available: 0-{len(color_paths)-1}")
            return False
        else:
            logger.info(f"   Using frame {frame_index}")
        
        color_path = str(color_paths[frame_index])
        depth_path = str(depth_paths[frame_index])
        
        logger.info(f"   Color: {Path(color_path).name}")
        logger.info(f"   Depth: {Path(depth_path).name}")
        
        # Load images
        try:
            color = o3d.io.read_image(color_path)
            depth = o3d.io.read_image(depth_path)
        except Exception as e:
            logger.error(f"❌ Failed to load images: {e}")
            return False
        
        # Camera intrinsics (RealSense D435)
        fx, fy = 604.8649, 604.8693
        cx, cy = 310.4510, 261.3006
        width, height = 640, 480
        
        try:
            intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)
        except Exception as e:
            logger.error(f"❌ Failed to create camera intrinsic: {e}")
            return False
        
        logger.info("   Creating RGBD image...")
        
        # Create RGBD image
        try:
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color, depth, 
                depth_scale=1000.0,     # 1 unit = 1mm
                depth_trunc=4.0,        # Truncate at 4m
                convert_rgb_to_intensity=False
            )
        except Exception as e:
            logger.error(f"❌ Failed to create RGBD image: {e}")
            return False
        
        logger.info("   Generating point cloud...")
        
        # Generate point cloud
        try:
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)
        except Exception as e:
            logger.error(f"❌ Failed to create point cloud: {e}")
            return False
        
        logger.info(f"   Initial points: {len(pcd.points)}")
        
        # Coordinate transformation (flip for viewing)
        logger.info("   Applying coordinate transformation...")
        flip_transform = np.array([
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1]
        ])
        pcd.transform(flip_transform)
        
        # Filter outliers
        if apply_filter:
            logger.info("🧹 Removing statistical outliers...")
            try:
                pcd, ind = pcd.remove_statistical_outlier(
                    nb_neighbors=20,
                    std_ratio=2.0
                )
                logger.info(f"   Points after filtering: {len(pcd.points)}")
            except Exception as e:
                logger.warning(f"⚠️ Outlier removal warning: {e}")
        
        # Voxel downsampling (optional)
        if voxel_size is not None:
            logger.info(f"   Downsampling with voxel size {voxel_size}m...")
            try:
                pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
                logger.info(f"   Points after downsampling: {len(pcd.points)}")
            except Exception as e:
                logger.warning(f"⚠️ Downsampling warning: {e}")
        
        # Save point cloud
        output_dir = Path("Live_SLAM_Outputs")
        output_dir.mkdir(exist_ok=True)
        output_file = output_dir / "Perfect_Single_Object.ply"
        
        logger.info(f"   Saving point cloud to {output_file.name}...")
        try:
            o3d.io.write_point_cloud(str(output_file), pcd)
        except Exception as e:
            logger.error(f"❌ Failed to save point cloud: {e}")
            return False
        
        logger.info("\n" + "="*60)
        logger.info("✅ SUCCESS! Point cloud generated.")
        logger.info(f"   📁 Output: {output_file.resolve()}")
        logger.info(f"   📊 Total points: {len(pcd.points)}")
        logger.info("   👉 View with: CloudCompare, MeshLab, or Blender")
        logger.info("="*60)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Point cloud generation failed: {e}", exc_info=True)
        return False


def main():
    parser = ArgumentParser(description="Generate 3D Point Cloud from SLAM Frames")
    parser.add_argument("--frame-index", type=int, default=None,
                       help="Frame index to use (default: middle frame)")
    parser.add_argument("--no-filter", action="store_true",
                       help="Skip statistical outlier removal")
    parser.add_argument("--voxel-size", type=float, default=None,
                       help="Voxel size for downsampling (in meters)")
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("Droid-Slam Mapping: 3D Point Cloud Generation")
    logger.info("="*60)
    
    success = generate_point_cloud(
        frame_index=args.frame_index,
        apply_filter=not args.no_filter,
        voxel_size=args.voxel_size
    )
    
    return success


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
