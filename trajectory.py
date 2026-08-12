#!/usr/bin/env python3
"""
Droid-Slam Trajectory Visualization

This module visualizes the camera's 3D trajectory path during SLAM scanning.

Usage:
    python trajectory.py
    python trajectory.py --save trajectory.png
    python trajectory.py --no-show
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import logging
from argparse import ArgumentParser
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def visualize_trajectory(trajectory_file=None, save_path=None, show=True):
    """
    Visualize camera trajectory in 3D.
    
    Args:
        trajectory_file: Path to trajectory.npy file
        save_path: Path to save visualization image
        show: Whether to display the plot
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Find trajectory file
        if trajectory_file is None:
            output_dir = Path("Live_SLAM_Outputs")
            trajectory_file = output_dir / "live_trajectory.npy"
        else:
            trajectory_file = Path(trajectory_file)
        
        if not trajectory_file.exists():
            logger.error(f"❌ Trajectory file not found: {trajectory_file.resolve()}")
            logger.error("   Run pipeline.py first to generate trajectory.")
            return False
        
        logger.info(f"📖 Loading trajectory from {trajectory_file.name}...")
        
        try:
            trajectory = np.load(str(trajectory_file))
        except Exception as e:
            logger.error(f"❌ Failed to load trajectory: {e}")
            return False
        
        logger.info(f"   Shape: {trajectory.shape}")
        logger.info(f"   Data type: {trajectory.dtype}")
        
        if trajectory.shape[0] == 0:
            logger.error("❌ Trajectory is empty.")
            return False
        
        # Extract 3D positions (first 3 columns typically contain X, Y, Z)
        if trajectory.shape[1] < 3:
            logger.error(f"❌ Invalid trajectory format. Expected at least 3 columns, got {trajectory.shape[1]}")
            return False
        
        x = trajectory[:, 0]
        y = trajectory[:, 1]
        z = trajectory[:, 2]
        
        logger.info(f"   Frames: {len(x)}")
        logger.info(f"   X range: [{x.min():.3f}, {x.max():.3f}]")
        logger.info(f"   Y range: [{y.min():.3f}, {y.max():.3f}]")
        logger.info(f"   Z range: [{z.min():.3f}, {z.max():.3f}]")
        
        # Calculate path length
        path_segments = np.sqrt(np.diff(x)**2 + np.diff(y)**2 + np.diff(z)**2)
        total_path_length = np.sum(path_segments)
        logger.info(f"   Total path length: {total_path_length:.3f}m")
        
        # Create 3D plot
        logger.info("   Creating 3D visualization...")
        
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot the path line
        ax.plot(x, y, z, color='blue', label='Camera Path', linewidth=2, alpha=0.7)
        
        # Mark the starting position
        ax.scatter(x[0], y[0], z[0], color='green', marker='o', s=200, 
                  label='Start Point', edgecolors='black', linewidth=2, zorder=5)
        
        # Mark the ending position
        ax.scatter(x[-1], y[-1], z[-1], color='red', marker='X', s=200,
                  label='End Point', edgecolors='black', linewidth=2, zorder=5)
        
        # Add intermediate points (every Nth point to avoid clutter)
        if len(x) > 50:
            step = len(x) // 10
            intermediate_indices = range(step, len(x)-step, step)
            ax.scatter(x[intermediate_indices], y[intermediate_indices], z[intermediate_indices],
                      color='cyan', marker='.', s=50, alpha=0.5, label='Intermediate Points')
        
        # Labels and styling
        ax.set_xlabel('X Axis (meters)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Y Axis (meters)', fontsize=12, fontweight='bold')
        ax.set_zlabel('Z Axis (meters)', fontsize=12, fontweight='bold')
        ax.set_title('3D Camera Trajectory - SLAM Result', fontsize=14, fontweight='bold')
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        # Legend
        ax.legend(loc='best', fontsize=10)
        
        # Set equal aspect ratio
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Save if requested
        if save_path:
            save_path = Path(save_path)
            logger.info(f"   Saving plot to {save_path.name}...")
            try:
                plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
                logger.info(f"✅ Plot saved to {save_path.resolve()}")
            except Exception as e:
                logger.warning(f"⚠️ Failed to save plot: {e}")
        
        # Show if requested
        if show:
            logger.info("   Displaying plot... (Close window to continue)")
            plt.show()
        
        logger.info("\n" + "="*60)
        logger.info("✅ Trajectory visualization complete!")
        if save_path:
            logger.info(f"   📊 Saved to: {save_path.resolve()}")
        logger.info("="*60)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Trajectory visualization failed: {e}", exc_info=True)
        return False


def main():
    parser = ArgumentParser(description="Visualize 3D Camera Trajectory from SLAM")
    parser.add_argument("--trajectory", type=str, default=None,
                       help="Path to trajectory.npy file (default: Live_SLAM_Outputs/live_trajectory.npy)")
    parser.add_argument("--save", type=str, default=None,
                       help="Save visualization to image file")
    parser.add_argument("--no-show", action="store_true",
                       help="Don't display the plot")
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("Droid-Slam Trajectory Visualization")
    logger.info("="*60)
    
    success = visualize_trajectory(
        trajectory_file=args.trajectory,
        save_path=args.save,
        show=not args.no_show
    )
    
    return success


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
