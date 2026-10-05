import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from identification.preprocess_data import load_csv_identification, extract_drop
from utils.parameters import dt_optitrack as dt
from utils.parameters import measurments_identification


# =========================
# 🔹 VISUALIZATION
# =========================
def plot_all_trajectories(data_dir, dt):
    """
    Plot every identification trajectory aligned:
      - time: t = 0 at the release moment,
      - height: measured from the bottom of the string (z - (h - L)).
    """
    z_list = load_csv_identification(data_dir)
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))

    plt.figure(figsize=(12, 5))

    print(f"{'file':>8} {'h [m]':>8} {'L [m]':>8} {'release [s]':>12} {'bounces [s]':>30}")

    for i, (name, z) in enumerate(zip(files, z_list)):
        drop = extract_drop(z, dt)
        color = f"C{i}"

        t = (np.arange(len(drop["z"])) - drop["release_index"]) * dt
        height = drop["z"] - (drop["h"] - drop["L"])
        bounces = drop["bounces"]

        plt.plot(t, height, color=color, label=name)
        plt.plot(t[bounces], height[bounces], "o", color=color)

        print(f"{name:>8} {drop['h']:8.3f} {drop['L']:8.3f} "
              f"{drop['release_index'] * dt:12.3f} {str(np.round(t[bounces], 3)):>30}")

    plt.axhline(0, color="k", linewidth=0.8)
    plt.title("Aligned trajectories (t = 0 at release, height above string bottom)")
    plt.xlabel("Time since release [s]")
    plt.ylabel("z - (h - L) [m]")
    plt.grid()
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_all_trajectories(measurments_identification, dt)
