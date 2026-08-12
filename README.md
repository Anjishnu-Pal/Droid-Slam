# Droid-Slam

A real-time SLAM (Simultaneous Localization and Mapping) system using Intel RealSense RGB-D cameras and the DROID algorithm for visual odometry estimation and 3D reconstruction.

## 📋 Overview

This project implements a complete visual SLAM pipeline that:
- Captures RGB-D data from Intel RealSense cameras
- Performs visual odometry using DROID SLAM algorithm
- Generates 3D point clouds from live streams
- Tracks camera trajectory
- Supports both local and network-based streaming

## 🎯 Features

- **Real-time RGB-D Streaming**: Connects to Intel RealSense cameras and processes RGB-D frames
- **DROID SLAM Integration**: Uses DROID algorithm for robust visual odometry
- **3D Reconstruction**: Creates clean 3D point clouds using Open3D
- **Network Streaming**: Flask-based server for remote RGB-D frame transmission
- **Trajectory Visualization**: 3D visualization of camera motion paths
- **Automatic Cleanup**: Statistical outlier removal for clean point clouds

## 🛠️ System Requirements

- **Python**: 3.8+
- **CUDA**: 11.8+ (for GPU acceleration)
- **Hardware**: 
  - Intel RealSense D435 or compatible RGB-D camera
  - GPU (NVIDIA recommended for DROID SLAM)
  - Minimum 8GB RAM

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Anjishnu-Pal/Droid-Slam.git
cd Droid-Slam
```

### 2. Create Virtual Environment
```bash
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install DROID SLAM
```bash
pip install git+https://github.com/princeton-vl/DROID-SLAM.git
```

### 5. Install Intel RealSense SDK (Ubuntu/Linux)
```bash
# Add RealSense repository key
wget -qO - https://librealsense.intel.com/intel-realsense-rsdk-key.asc | sudo apt-key add -

# Add repository
sudo apt-get update && sudo apt-get install -y software-properties-common
sudo add-apt-repository "deb https://librealsense.intel.com/ubuntu-$(lsb_release -cs) main" -u

# Install RealSense libraries
sudo apt-get install -y librealsense2-dkms librealsense2-utils
sudo apt-get install -y librealsense2-dev librealsense2-dbg

# Install Python bindings
pip install pyrealsense2
```

**For macOS or Windows**, download the SDK from: https://github.com/IntelRealSense/librealsense/releases

## 🚀 Quick Start

### 1. Test Camera Connection
```bash
python camera.py
```
This will:
- Detect your Intel RealSense camera
- Display intrinsic parameters
- Start a Flask server on `localhost:5000/frame`

### 2. Run Live SLAM Pipeline
```bash
python pipeline.py
```
This will:
- Connect to the camera stream
- Process frames through DROID SLAM
- Generate trajectory data
- Save outputs to `Live_SLAM_Outputs/`

### 3. Generate 3D Point Cloud
```bash
python mapping.py
```
This will:
- Extract point cloud from middle frame
- Apply statistical filtering
- Save as `Live_SLAM_Outputs/Perfect_Single_Object.ply`

### 4. Visualize Trajectory
```bash
python trajectory.py
```
This will generate a 3D plot of the camera's path.

## 📁 Project Structure

```
Droid-Slam/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── camera.py                # Intel RealSense camera interface
├── pipeline.py              # Main SLAM pipeline
├── mapping.py               # 3D point cloud extraction
├── trajectory.py            # Trajectory visualization
├── Live_SLAM_Outputs/       # Generated outputs (created at runtime)
├── live_frames/             # Cached RGB frames (created at runtime)
└── live_depths/             # Cached depth frames (created at runtime)
```

## 🔌 Hardware Setup

### Intel RealSense D435 Configuration
- **Resolution**: 640x480
- **FPS**: 30
- **Depth Scale**: 1mm
- **Intrinsics** (auto-detected):
  - fx: 604.8649
  - fy: 604.8693
  - cx: 310.4510
  - cy: 261.3006

## 🌐 Network Streaming

To stream RGB-D data from a remote device:

### Server-side (Remote Device)
1. Run `camera.py` on the device with the RealSense camera
2. Note the server URL (e.g., `http://192.168.1.100:5000`)

### Client-side (Processing Device)
1. Edit the `STREAM_URL` in `pipeline.py`:
   ```python
   STREAM_URL = "http://<REMOTE_IP>:5000/frame"
   ```
2. Run `python pipeline.py`

## 📊 Output Files

After running the pipeline:
- **`Live_SLAM_Outputs/Perfect_Single_Object.ply`**: 3D point cloud (viewable in CloudCompare, MeshLab)
- **`live_trajectory.npy`**: NumPy array of camera poses
- **`live_frames/*.jpg`**: Cached RGB frames
- **`live_depths/*.png`**: Cached depth frames

## 🎮 Usage Examples

### Example 1: Full Pipeline
```bash
# Terminal 1: Start camera server
python camera.py

# Terminal 2: Run SLAM (wait 30-60 seconds)
python pipeline.py
# Press Ctrl+C when done scanning

# Terminal 3: Generate 3D model
python mapping.py

# Terminal 4: View trajectory
python trajectory.py
```

### Example 2: Network Streaming
```bash
# On device with camera (192.168.1.100)
python camera.py

# On processing device
# Edit pipeline.py to set STREAM_URL = "http://192.168.1.100:5000/frame"
python pipeline.py
```

## 🔧 Troubleshooting

### Camera Not Detected
```bash
# Check device connection
sudo dmesg | grep -i usb

# List connected cameras
realsense-viewer

# Verify Python binding
python -c "import pyrealsense2 as rs; print(rs.__version__)"
```

### DROID SLAM Not Loading
```bash
# Verify installation
python -c "from droid_slam.droid import Droid"

# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Flask Server Port Already in Use
Edit `camera.py` and change the port:
```python
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)  # Change 5000 to 5001
```

### Memory Issues
Reduce frame resolution in `camera.py`:
```python
config.enable_stream(rs.stream.color, 320, 240, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 320, 240, rs.format.z16, 30)
```

## 📖 Algorithm Details

### DROID SLAM
- Estimates camera poses using dense optical flow
- Maintains a global correlation matrix for loop closure detection
- Provides robust odometry estimates even in challenging conditions

### 3D Reconstruction
- Creates point clouds from aligned RGB-D frames
- Uses statistical outlier removal to clean noise
- Coordinate transformation for standard viewing orientation

## 🔗 References

- DROID SLAM Paper: https://arxiv.org/abs/2108.03848
- DROID SLAM Repository: https://github.com/princeton-vl/DROID-SLAM
- Intel RealSense Documentation: https://github.com/IntelRealSense/librealsense
- Open3D Documentation: http://www.open3d.org/

## 📝 License

This project uses DROID SLAM which is licensed under the GNU General Public License v3.0.
See the original repository for license details.

## 👤 Author

**Anjishnu Pal**

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## ⚠️ Disclaimer

This software is provided as-is for research and educational purposes. When running on hardware with CUDA, ensure proper drivers are installed and your system is adequately cooled. Always follow manufacturer guidelines for your RGB-D camera.

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review DROID SLAM documentation
3. Open an issue on GitHub
4. Check Intel RealSense SDK documentation

---

**Last Updated**: 2026-08-12