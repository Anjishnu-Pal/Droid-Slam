import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. Load the trajectory file
trajectory = np.load('(Without out imporvement) Results\live_trajectory.npy')

# 2. Extract 3D Positions (X, Y, Z are the first 3 columns)
x = trajectory[:, 0]
y = trajectory[:, 1]
z = trajectory[:, 2]

# 3. Create a 3D Plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Plot the path line
ax.plot(x, y, z, color='blue', label='Camera Path', linewidth=2)

# Mark the starting position and ending position
ax.scatter(x[0], y[0], z[0], color='green', marker='o', s=100, label='Start Point')
ax.scatter(x[-1], y[-1], z[-1], color='red', marker='x', s=100, label='End Point')

# Labels and styling
ax.set_xlabel('X Axis')
ax.set_ylabel('Y Axis')
ax.set_zlabel('Z Axis')
ax.set_title('3D Camera Trajectory Map')
ax.legend()

plt.show()