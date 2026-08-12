#!/usr/bin/env python3
"""
Droid-Slam Pipeline: Real-time SLAM Processing

This module handles the main SLAM pipeline, supporting both local camera
and network streaming from remote devices.

Usage:
    # Local camera
    python pipeline.py --local
    
    # Network streaming
    python pipeline.py --url http://192.168.1.100:5000/frame
"""

import sys
import os
import cv2
import torch
import numpy as np
import urllib.request
import json
import base64
import time
import logging
from argparse import ArgumentParser
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def live_video_stream(intrinsics_array, stream_url=None, use_network=False):
    """
    Stream RGB-D frames from camera or network.
    
    Args:
        intrinsics_array: Camera intrinsic parameters (torch.Tensor)
        stream_url: Network stream URL (e.g., http://localhost:5000/frame)
        use_network: Whether to use network stream or local camera
        
    Yields:
        Tuple of (frame_id, image_tensor, depth_tensor, intrinsics)
    """
    
    if use_network and not stream_url:
        raise ValueError("stream_url required when use_network=True")
    
    if use_network:
        logger.info(f"🔗 Pulling RGB-D frames from: {stream_url}")
    else:
        logger.info("📷 Pulling RGB-D frames from local camera")
    
    logger.info("🟢 LIVE STREAM ESTABLISHED!")
    logger.info("🛑 Press Ctrl+C to STOP and save.")
    
    t = 0
    consecutive_errors = 0
    max_errors = 10
    
    try:
        while True:
            try:
                if use_network:
                    req = urllib.request.Request(stream_url)
                    with urllib.request.urlopen(req, timeout=5) as response:
                        data = json.loads(response.read().decode())
                    
                    if "error" in data:
                        logger.warning(f"Server error: {data['error']}")
                        consecutive_errors += 1
                        if consecutive_errors > max_errors:
                            raise ConnectionError(f"Too many consecutive errors ({max_errors})")
                        time.sleep(0.5)
                        continue
                    
                    color_bytes = base64.b64decode(data['color'])
                    depth_bytes = base64.b64decode(data['depth'])
                    
                    color_arr = np.frombuffer(color_bytes, dtype=np.uint8)
                    depth_arr = np.frombuffer(depth_bytes, dtype=np.uint8)
                    
                    frame = cv2.imdecode(color_arr, cv2.IMREAD_COLOR)
                    depth_img = cv2.imdecode(depth_arr, cv2.IMREAD_ANYDEPTH)
                else:
                    raise NotImplementedError("Local camera stream requires separate implementation")
                
                if frame is None or depth_img is None:
                    raise ValueError("Failed to decode frame or depth")
                
                consecutive_errors = 0
                
                # Convert to tensors
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_tensor = torch.as_tensor(image).permute(2, 0, 1).float()
                
                # Format Depth tensor (RealSense uses mm, DROID needs meters)
                depth_tensor = torch.as_tensor(depth_img).float() / 1000.0
                
                yield t, image_tensor[None], depth_tensor, intrinsics_array
                t += 1
                
            except urllib.error.URLError as e:
                logger.warning(f"Network error: {e}")
                consecutive_errors += 1
                if consecutive_errors > max_errors:
                    raise ConnectionError(f"Cannot connect to {stream_url}") from e
                time.sleep(0.5)
            except Exception as e:
                logger.warning(f"Frame error: {e}")
                consecutive_errors += 1
                if consecutive_errors > max_errors:
                    raise
                time.sleep(0.1)
            
    except KeyboardInterrupt:
        logger.info("🛑 Stop signal received. Finalizing 3D structure...")
    except Exception as e:
        logger.error(f"Stream error: {e}")
        raise


def run_live_pipeline(stream_url=None, use_network=False, max_frames=None):
    """
    Run the SLAM pipeline.
    
    Args:
        stream_url: URL for network streaming
        use_network: Whether to use network stream
        max_frames: Maximum frames to process (for testing)
    """
    try:
        # Create output directories
        output_dir = Path("Live_SLAM_Outputs")
        output_dir.mkdir(exist_ok=True)
        
        frames_dir = Path("live_frames")
        frames_dir.mkdir(exist_ok=True)
        
        depths_dir = Path("live_depths")
        depths_dir.mkdir(exist_ok=True)
        
        traj_path = output_dir / "live_trajectory.npy"
        
        # Camera intrinsics (RealSense D435)
        fx, fy, cx, cy = 604.8649, 604.8693, 310.4510, 261.3006
        intrinsics = torch.tensor([fx, fy, cx, cy])
        
        logger.info("🚀 Initializing DROID SLAM...")
        
        try:
            from droid_slam.droid import Droid
        except ImportError:
            logger.error("DROID SLAM not found. Install with: pip install git+https://github.com/princeton-vl/DROID-SLAM.git")
            return False
        
        # DROID configuration
        class DroidArgs:
            weights = None  # Will use default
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
        
        frame_idx = 0
        last_frame = None
        
        logger.info("Starting frame capture...")
        
        try:
            for (t, image, depth, intrin) in live_video_stream(intrinsics, stream_url, use_network):
                if max_frames and frame_idx >= max_frames:
                    logger.info(f"Reached max frames limit ({max_frames})")
                    break
                
                # Save Color Image
                img_np = image[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                color_file = frames_dir / f"{frame_idx:06d}.jpg"
                cv2.imwrite(str(color_file), img_np)
                
                # Save Raw 16-bit Depth Image (in millimeters)
                raw_depth = (depth.squeeze().cpu().numpy() * 1000.0).astype(np.uint16)
                depth_file = depths_dir / f"{frame_idx:06d}.png"
                cv2.imwrite(str(depth_file), raw_depth)
                
                frame_idx += 1
                
                if frame_idx % 10 == 0:
                    logger.info(f"Processed {frame_idx} frames...")
                
                # Feed to DROID-SLAM
                droid.track(t, image, depth=depth, intrinsics=intrin)
                last_frame = (t, image, intrin)
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        if frame_idx == 0:
            logger.error("No frames captured. Check camera/network connection.")
            return False
        
        logger.info("⚙️ Processing final Global Bundle Adjustment...")
        if last_frame is not None:
            try:
                droid.terminate([last_frame])
            except Exception as e:
                logger.warning(f"Bundle adjustment warning: {e}")
        
        logger.info("💾 Saving Trajectory...")
        try:
            poses = droid.video.poses.cpu().numpy()
            np.save(str(traj_path), poses)
            logger.info(f"✅ Trajectory saved to {traj_path}")
        except Exception as e:
            logger.error(f"Failed to save trajectory: {e}")
            return False
        
        logger.info("\n" + "="*60)
        logger.info("🎉 SLAM COMPLETE! Trajectory and Frames Saved.")
        logger.info(f"   📁 Output directory: {output_dir.resolve()}")
        logger.info(f"   📷 Frames saved: {frames_dir.resolve()}")
        logger.info(f"   📊 Depth maps saved: {depths_dir.resolve()}")
        logger.info("   👉 Next step: python mapping.py")
        logger.info("="*60)
        
        return True
        
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        return False


def main():
    parser = ArgumentParser(description="Droid-Slam Live Pipeline")
    parser.add_argument("--url", type=str, default="http://localhost:5000/frame",
                       help="Network stream URL (default: http://localhost:5000/frame)")
    parser.add_argument("--local", action="store_true",
                       help="Use local camera instead of network")
    parser.add_argument("--max-frames", type=int, default=None,
                       help="Maximum frames to process (for testing)")
    
    args = parser.parse_args()
    
    if not args.local and not args.url:
        parser.error("Either --local or --url must be specified")
    
    use_network = not args.local
    
    logger.info("="*60)
    logger.info("Droid-Slam Live SLAM Pipeline")
    logger.info("="*60)
    
    # Set up multiprocessing
    try:
        import torch.multiprocessing as mp
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set
    
    success = run_live_pipeline(
        stream_url=args.url if use_network else None,
        use_network=use_network,
        max_frames=args.max_frames
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
