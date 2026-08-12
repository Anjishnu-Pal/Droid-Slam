import cv2
import numpy as np
import pyrealsense2 as rs
from flask import Flask, jsonify
import base64
import sys
import argparse

app = Flask(__name__)
pipeline = None
align = None
intrinsics = None

def init_camera():
    """Initialize Intel RealSense camera with proper error handling."""
    global pipeline, align, intrinsics
    
    try:
        # Configure Intel RealSense Pipeline
        pipeline = rs.pipeline()
        config = rs.config()
        
        # Enable BOTH Color and Depth streams at 640x480
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        
        # Start streaming
        profile = pipeline.start(config)
        
        # Align depth to color frame
        align_to = rs.stream.color
        align = rs.align(align_to)
        
        # Extract Factory Intrinsics
        color_profile = profile.get_stream(rs.stream.color)
        intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
        
        return True
    except Exception as e:
        print(f"❌ Camera initialization failed: {e}")
        print("   Ensure Intel RealSense camera is connected to USB 3.0 port")
        return False

# Initialize camera on startup
if not init_camera():
    print("⚠️  Continuing without camera (stream unavailable)")
    sys.exit(1)

print("\n" + "="*50)
print("⚙️ INTEL REALSENSE RGB-D INTRINSICS DETECTED")
print("="*50)
if intrinsics:
    print(f"fx = {intrinsics.fx:.4f}")
    print(f"fy = {intrinsics.fy:.4f}")
    print(f"cx = {intrinsics.ppx:.4f}")
    print(f"cy = {intrinsics.ppy:.4f}")
print("="*50 + "\n")

@app.route("/frame")
def get_frame():
    """Serve RGB-D frame from RealSense camera."""
    if not pipeline or not align:
        return jsonify({"error": "Camera not initialized"}), 500
    
    try:
        # Wait for a coherent pair of frames and align them
        frames = pipeline.wait_for_frames(timeout_ms=5000)
        aligned_frames = align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            return jsonify({"error": "frame dropped"}), 500

        # Convert to numpy arrays
        color_img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())

        # Compress Color as JPEG, and Depth as 16-bit PNG (Lossless)
        _, color_jpg = cv2.imencode(".jpg", color_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        _, depth_png = cv2.imencode(".png", depth_img)

        # Encode bytes to base64 strings for JSON transmission
        return jsonify({
            "color": base64.b64encode(color_jpg).decode('utf-8'),
            "depth": base64.b64encode(depth_png).decode('utf-8'),
            "intrinsics": {
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "cx": intrinsics.ppx,
                "cy": intrinsics.ppy
            }
        })
    except Exception as e:
        print(f"❌ Error in /frame endpoint: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok", "camera": "connected" if pipeline else "disconnected"}), 200

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RealSense RGB-D Server")
    parser.add_argument("--port", type=int, default=5000, help="Server port (default: 5000)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    args = parser.parse_args()
    
    print(f"🚀 RGB-D Server running on {args.host}:{args.port}")
    print(f"   Frame endpoint: http://localhost:{args.port}/frame")
    print(f"   Health check: http://localhost:{args.port}/health")
    print("   Press Ctrl+C to stop\n")
    
    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n🛑 Server shutdown")
        if pipeline:
            pipeline.stop()