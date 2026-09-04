import numpy as np
import matplotlib.pyplot as plt
import os
from utils.parameters import dt_optitrack as dt
from utils.parameters import get_betas,betas_path

def plot_beta_histogram(bins=50, merge=False):
    _, betas, types = get_betas(betas_path)

    if betas is None or len(betas) == 0:
        print("No beta data available.")
        return

    betas = np.array(betas)
   



    if merge:
        betas = np.round(betas, 2)

    betas_data = betas[types == "data"]

    plt.figure(figsize=(8, 5))

    plt.hist(betas_data, bins=bins, alpha=0.6, label="betas for Scenario 2", edgecolor='black')

    plt.title("Distribution of $\u03B2$ values")
    plt.xlabel("$\u03B2$ value")
    plt.ylabel("Frequency")

    plt.legend(loc="upper right")
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()
# =========================
# 🔹 BASIC SIGNAL UTILITIES
# =========================

def compute_derivative(signal):
    """
    Compute central difference derivative of a 1D signal array.
    Forward/backward difference is used at boundaries.
    """
    signal = np.asarray(signal)
    d = np.zeros_like(signal)
    d[1:-1] = (signal[2:] - signal[:-2]) / (2 * dt)  # central difference
    d[0] = (signal[1] - signal[0]) / dt  # forward difference
    d[-1] = (signal[-1] - signal[-2]) / dt  # backward difference
    return d


def betas_based_on_measurements(z):
    """
    Estimate collision coefficients (betas) based on measured z signal.
    Returns betas and minimum z_dot values between collisions.
    """
    drop_index = find_drop_region(z)
    final_index = get_final_index(z)
    z_flat = z[drop_index:final_index]
    collision_indices = get_collision_indices(z_flat)

    z_dot_average = average_z_dot(z_flat)
    betas = []
    z_dots_min = []

    # Compute min z_dot in each segment between collisions
    for itr in range(len(collision_indices)):
        if itr == 0:
            segment = z_dot_average[0:collision_indices[itr + 1]]
        elif itr < len(collision_indices) - 1:
            segment = z_dot_average[collision_indices[itr]:collision_indices[itr + 1]]
        else:
            segment = z_dot_average[collision_indices[itr]:-1]
        min_val = np.min(segment)
        z_dots_min.append(min_val)

    # Compute ratios of consecutive minima as betas
    betas = [z_dots_min[i + 1] / z_dots_min[i] for i in range(len(z_dots_min) - 1)]
    z_dots_min = z_dots_min[:-1]

    return betas, z_dots_min

# =========================
# 🔹 REGION DETECTION
# =========================

def find_constant_region(z, window=20, tol=0.002, min_height=0.9):
    """
    Find first plateau/flat region of the signal where amplitude variation is below tol.
    """
    for i in range(window, len(z)):
        if abs(z[i] - z[i - window]) < tol and z[i] > min_height:
            return i
    return 0


def find_drop_region(z, window=10, tol=0.01):
    """
    Detect the index where the signal starts dropping after a plateau.
    """
    start = find_constant_region(z)
    for i in range(start, len(z) - window):
        if abs(z[i] - z[i - window]) > tol:
            return i - window
    return 0


def get_collision_indices(z, window=9, skip=10):
    """
    Detect local minima after drop region as collision points.
    A collision is considered if all differences in a local window are positive.
    """
    drop_idx = find_drop_region(z)
    indices = [drop_idx]
    i = drop_idx
    while i < len(z) - window:
        diffs = [z[i - k] - z[i - k + 1] for k in range(window, 0, -1)] + \
                [z[i + k] - z[i + k - 1] for k in range(1, window + 1)]
        if all(d > 0 for d in diffs):
            indices.append(i)
            i += skip
        else:
            i += 1
    return indices


def get_final_index(z, level_diff_tol=0.05):
    """
    Return the last index in the signal where amplitude is significant,
    based on differences between collision segments.
    """
    collisions = get_collision_indices(z)
    for i in reversed(range(len(collisions) - 1)):
        segment = z[collisions[i]:collisions[i + 1]]
        if np.ptp(segment) > level_diff_tol:
            return collisions[i + 1] - 1
    return collisions[0]  # fallback


def get_concave_regions(z, level_diff_tol=0.3):
    """
    Extract motion segments with amplitude above a threshold between collisions.
    """
    collisions = get_collision_indices(z)
    regions = []
    for i in range(len(collisions) - 1):
        segment = z[collisions[i]:collisions[i + 1]]
        if np.ptp(segment) > level_diff_tol:
            regions.append(segment)
    return regions


# =========================
# 🔹 GEOMETRY / TRANSFORMS
# =========================
def compute_minimum_z(z):
    drop_index=find_drop_region(z)
    final_index=get_final_index(z)
    z_flat=z[drop_index:final_index]
    return np.min(z_flat)



def compute_L(z):
    """
    Compute L parameter from measured z: max minus mean of last 200 samples after drop.
    """
    drop_idx = find_drop_region(z)
    return np.max(z[drop_idx:]) - np.mean(z[-100:])


def compute_h(z):
    """
    Compute h parameter as maximum z after drop region.
    """
    drop_idx = find_drop_region(z)
    return np.max(z[drop_idx:])


def compute_theta(z, L, h, r0, alpha):
    """
    Compute angle theta from z using quadratic model.
    """
    return (-r0 + np.sqrt(r0**2 - 2 * alpha * (h - L - z))) / alpha


def compute_theta_dot(z, L, h, r0, alpha):
    """
    Compute derivative of theta (angular velocity) from z.
    """
    theta = compute_theta(z, L, h, r0, alpha)
    return compute_derivative(theta)


# =========================
# 🔹 DATA LOADING
# =========================

def load_csv_identification(data_dir):
    """
    Load all CSV files in a directory into a list of numpy arrays.
    """
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    return [np.loadtxt(os.path.join(data_dir, f)) for f in files]

def load_csv_flight(data_dir):
    """
    Load only h_meas.csv and h_ddot.csv from the directory.
    """
    h_meas_path = os.path.join(data_dir+"/EKF_flight/", "h_meas.csv")
    h_ddot_path = os.path.join(data_dir+"/EKF_flight/", "h_ddot.csv")
    z_meas_path = os.path.join(data_dir+"/EKF_flight/", "z_meas.csv")

    h_meas = np.loadtxt(h_meas_path, delimiter=",")
    h_ddot = np.loadtxt(h_ddot_path, delimiter=",")
    z_meas = np.loadtxt(z_meas_path, delimiter=",")
    return z_meas,h_meas, h_ddot

def load_concave_regions(data_dir):
    """
    Load all concave regions from CSV files in directory.
    """
    z_list = load_csv_identification(data_dir)
    regions = []
    for z in z_list:
        regions.extend(get_concave_regions(z))
    return regions


# =========================
# 🔹 SIGNAL PROCESSING
# =========================

def average_z_dot(z, window=10):
    """
    Compute smoothed derivative of z after drop using moving average.
    """
    z_dot = compute_derivative(z)
    drop_idx = find_drop_region(z)
    kernel = np.ones(window) / window
    z_dot_avg = np.convolve(z_dot, kernel, mode='same')
    return z_dot_avg


# =========================
# 🔹 VISUALIZATION
# =========================

def plot_measurement(z):
    """
    Plot z and z_dot in time domain with collision markers.
    """
    dt = 1/120

    drop_idx = find_drop_region(z)
    final_idx = get_final_index(z)
    print(drop_idx,final_idx)
    collisions = get_collision_indices(z)

    t = np.arange(final_idx - drop_idx) * dt

    z_seg = z[drop_idx:final_idx]
    z_dot = compute_derivative(z)
    z_dot_seg = z_dot[drop_idx:final_idx]
    fig, ax1 = plt.subplots(figsize=(12,5))

    # z
    ax1.plot(t, z_seg, label="z [m]")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("z [m]")
    ax1.grid(True)

    # z_dot (secondary axis)
    ax2 = ax1.twinx()
    ax2.plot(t, z_dot_seg, label=r"$\dot{z}$ [m/s]", color="orange")
    ax2.set_ylabel(r"$\dot{z}$ [m/s]")

    # collisions
    for c in collisions:
        if c > drop_idx and c<=final_idx:
            x = (c - drop_idx) * dt
            ax1.axvline(x=x, linestyle='--', alpha=0.5)
            ax1.plot(x, z[c], 'ro')

    # combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.title("Yoyo height and vertical velocity (Scenario 2, Trajectory 6)")    
    plt.show()


def plot_all_measurements(data_dir):
    z_list = load_csv_series(data_dir)
    dt = 1/120


    plt.figure(figsize=(12,5))
    z_list[5]=z_list[5]+0.12
    for i, z in enumerate(z_list):
        drop_idx = find_drop_region(z,5,0.005)
        final_idx = get_final_index(z)

        t = np.arange(final_idx - drop_idx) * dt

        plt.plot(t, z[drop_idx:final_idx], alpha=0.8, label=f"Trajectory {i+1}")

    plt.xlabel("Time [s]")
    plt.ylabel("z [m]")
    plt.title("All trajectories in Scenario 2")
    plt.grid(True)

    # legend jobb felső sarok
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.show()