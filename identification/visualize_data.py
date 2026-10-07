import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from identification.preprocess_data import load_csv_identification, extract_drop
from utils.parameters import dt_optitrack as dt
from utils.parameters import measurments_identification

# Font sizes for all plot text
plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
})

TEXTWIDTH_IN = 6.3  # set this to your \textwidth in inches (pt / 72.27)


# =========================
# 🔹 VISUALIZATION
# =========================
def plot_all_trajectories(data_dir, dt, out_path="recorded_trajectories.pdf"):
    """
    Plot every identification trajectory aligned:
      - time: t = 0 at the release moment,
      - height: measured from the bottom of the string (z - (h - L)).
    """
    z_list = load_csv_identification(data_dir)
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))

    plt.figure(figsize=(TEXTWIDTH_IN, 0.75 * TEXTWIDTH_IN))

    print(f"{'file':>8} {'h [m]':>8} {'L [m]':>8} {'release [s]':>12} {'bounces [s]':>30}")

    for i, (name, z) in enumerate(zip(files, z_list)):
        drop = extract_drop(z, dt)
        color = f"C{i}"
        label = f"Trajectory {os.path.splitext(name)[0]}"  # "1.csv" -> "Trajectory 1"

        t = (np.arange(len(drop["z"])) - drop["release_index"]) * dt
        height = drop["z"] - (drop["h"] - drop["L"])
        bounces = drop["bounces"]

        plt.plot(t, height, color=color, label=label)
        plt.plot(t[bounces], height[bounces], "o", color=color)

        print(f"{name:>8} {drop['h']:8.3f} {drop['L']:8.3f} "
              f"{drop['release_index'] * dt:12.3f} {str(np.round(t[bounces], 3)):>30}")

    plt.axhline(0, color="k", linewidth=0.8)
    plt.xlabel("Time since release [s]")
    plt.ylabel("z - (h - L) [m]")
    plt.grid()
    plt.title("Recorded trajectories aligned at release")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    plot_all_trajectories(measurments_identification, dt)