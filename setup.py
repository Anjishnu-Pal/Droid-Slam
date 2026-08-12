from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="droid-slam",
    version="1.0.0",
    author="Anjishnu Pal",
    description="Real-time SLAM using Intel RealSense cameras and DROID algorithm",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Anjishnu-Pal/Droid-Slam",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Computer Vision",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.21.0",
        "opencv-python>=4.5.0",
        "scipy>=1.7.0",
        "open3d>=0.13.0",
        "pyrealsense2>=2.50.0",
        "flask>=2.0.0",
        "matplotlib>=3.4.0",
        "pillow>=8.0.0",
        "tqdm>=4.60.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "black>=21.0",
            "flake8>=3.9",
        ],
    },
    entry_points={
        "console_scripts": [
            "droid-slam-camera=camera:main",
            "droid-slam-pipeline=pipeline:main",
            "droid-slam-mapping=mapping:main",
            "droid-slam-trajectory=trajectory:main",
        ],
    },
)
