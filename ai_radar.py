import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.cluster import DBSCAN
import math

# --- CONFIGURATION ---
SERIAL_PORT = '/dev/ttyUSB0' # Change to ttyACM0 if needed!
BAUD_RATE = 9600

try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
    print(f"Connected to Sonar on {SERIAL_PORT}")
except serial.SerialException:
    print(f"Error connecting. Try: sudo chmod a+rw {SERIAL_PORT}")
    exit()

# Setup the Radar Plot
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8, 8))

# We will store the current sweep's X and Y coordinates here
current_x = []
current_y = []
last_angle = 0

def update_radar(frame):
    global current_x, current_y, last_angle
    
    # Read all available data in the serial buffer
    while ser.in_waiting > 0:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if "," in line:
                angle_str, dist_str = line.split(',')
                angle = int(angle_str)
                dist = float(dist_str)
                
                # If the angle drops suddenly, a sweep just finished!
                if abs(angle - last_angle) > 10 and len(current_x) > 5:
                    analyze_and_draw(current_x, current_y)
                    # Clear lists for the next sweep
                    current_x = []
                    current_y = []
                
                last_angle = angle
                
                # Convert Polar (Angle, Distance) to Cartesian (X, Y)
                if dist > 0:
                    # Convert degrees to radians for math
                    rad = math.radians(angle)
                    # X is cosine, Y is sine. 
                    x = dist * math.cos(rad)
                    y = dist * math.sin(rad)
                    current_x.append(x)
                    current_y.append(y)
                    
        except ValueError:
            pass # Ignore corrupted serial lines

def analyze_and_draw(x_data, y_data):
    ax.clear()
    
    # Draw radar UI elements
    ax.set_xlim(-100, 100)
    ax.set_ylim(0, 100)
    ax.set_title("AI Sonar: DBSCAN Object Clustering", color='cyan', fontsize=14)
    ax.grid(color='gray', linestyle='--', alpha=0.3)
    
    # Draw distance rings
    for radius in [25, 50, 75, 100]:
        circle = plt.Circle((0, 0), radius, color='green', fill=False, alpha=0.3)
        ax.add_patch(circle)
        
    # Draw the sensor origin
    ax.plot(0, 0, marker='^', color='white', markersize=10)

    # Convert data for the AI model
    points = np.column_stack((x_data, y_data))
    
    # --- AI CLUSTERING (DBSCAN) ---
    # eps=15: Points within 15cm of each other are grouped.
    # min_samples=3: Needs at least 3 points to be considered a real object, not noise.
    if len(points) > 0:
        clustering = DBSCAN(eps=15, min_samples=3).fit(points)
        labels = clustering.labels_
        
        # Plot the data
        unique_labels = set(labels)
        for label in unique_labels:
            class_member_mask = (labels == label)
            xy = points[class_member_mask]
            
            if label == -1:
                # Label -1 means the AI determined it was random sensor noise
                ax.scatter(xy[:, 0], xy[:, 1], c='gray', marker='.', alpha=0.5, label='Noise')
            else:
                # Real object detected!
                ax.scatter(xy[:, 0], xy[:, 1], s=80, edgecolors='w', label=f'Object {label+1}')
        
        ax.legend(loc='upper right')

# Tell Matplotlib to run the update function continuously
ani = FuncAnimation(fig, update_radar, interval=50, cache_frame_data=False)
plt.show()