import numpy as np
import matplotlib.pyplot as plt
import time
import os
import motioncapture
from identification.preprocess_data import load_csv_series,betas_based_on_measurements
def is_in_roi(point, middle, z_min, z_max, R):
    if not (z_min < point[2] < z_max):
        return False
    else:
        r = np.sqrt((middle[0] - point[0])**2 + (middle[1] - point[1])**2)
        return r < R


def filter_points(points, middle, z_min, z_max, R):
    return [p[2] for p in points if is_in_roi(p, middle, z_min, z_max, R)]


def closest_to_previous(valid_points, prev):
   
   

    closest_point = min(valid_points, key=lambda z: abs(z-prev))
    #print(len(valid_points))
    return np.mean(valid_points)


def measure_z(mc, duration, z_ref, middle, z_min, z_max, R):
    z_values = [z_ref]

    start = time.time()

    while time.time() - start < duration:

        mc.waitForNextFrame()
        points = mc.pointCloud

        valid_points = filter_points(points, middle, z_min, z_max, R)

        if valid_points:
  
            prev = z_values[-1]
            z_values.append(closest_to_previous(valid_points,prev))
        else:
            print(f"No marker detected in the IOR, in: {time.time() - start}")
            z_values.append(z_values[-1])

    return np.array(z_values)


def plot_and_save(z_values, duration):
    t = np.linspace(0, duration, len(z_values))

    plt.plot(t, z_values)
    plt.savefig("real.svg", format="svg")
    plt.show()

    np.savetxt("real.csv", z_values, delimiter=",")
def save_betas(
    data_path="mesurments/data/",
    arch_path="mesurments/archived/1_m/",
    filename="betas_thetadot.csv"
):
    import csv

    rows = []

    # --- DATA ---
    z = load_csv_series(data_path)
    for i in range(len(z)):
        b, t = betas_based_on_measurements(z[i])
        for bi, ti in zip(b, t):
            rows.append([i, "data", ti, bi])

    # --- ARCHIVED ---
    z = load_csv_series(arch_path)
    for i in range(len(z)):
        b, t = betas_based_on_measurements(z[i])
        for bi, ti in zip(b, t):
            rows.append([i, "arch", ti, bi])

    # --- SAVE ---
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series_id", "type", "theta_dot", "beta"])
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {filename}")
def collect_data():
    optitrack_ip = "192.168.2.141"
    mc = motioncapture.connect("optitrack", {"hostname": optitrack_ip})

    time_duration = 80
    z_ref = 0.5

    middle = [-0.0, -1.9]
    z_min = 0.5
    z_max = 1.5
    R = 0.1

    print("On Air")

    z_values = measure_z(
        mc,
        time_duration,
        z_ref,
        middle,
        z_min,
        z_max,
        R
    )
    
    plot_and_save(z_values, time_duration)