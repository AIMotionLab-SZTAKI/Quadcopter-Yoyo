import numpy as np
import matplotlib.pyplot as plt
import os
from measurments_parameters import dt, h, r0, alpha

# =========================
# 🔹 BASIC UTILITIES
# =========================
def compute_derivative(signal):
    """Compute central difference derivative of a signal."""
    signal = np.asarray(signal)
    d = np.zeros_like(signal)
    d[1:-1] = (signal[2:] - signal[:-2]) / (2 * dt)
    d[0] = (signal[1] - signal[0]) / dt
    d[-1] = (signal[-1] - signal[-2]) / dt
    return d

# =========================
# 🔹 REGION DETECTION
# =========================
def find_constant_region(z, window=150, tol=1e-6, min_height=0.95):
    """Find first flat plateau region."""
    for i in range(window, len(z)):
        if abs(z[i] - z[i - window]) < tol and z[i] > min_height:
            return i
    return 0

def find_drop_region(z, window=5, tol=0.01):
    """Find index where signal starts dropping after plateau."""
    start = find_constant_region(z)
    for i in range(start, len(z) - window):
        if abs(z[i] - z[i - window]) > tol:
            return i - window
    return 0

def get_collision_indices(z, window=9, skip=10):
    """Detect local minima (collisions) after drop."""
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

def get_final_index(z, level_diff_tol=0.3):
    """Return last index where amplitude is significant."""
    collisions = get_collision_indices(z)
    for i in reversed(range(len(collisions) - 1)):
        segment = z[collisions[i]:collisions[i + 1]]
        if np.ptp(segment) > level_diff_tol:
            return collisions[i + 1] - 1
    return collisions[0]

def get_concave_regions(z, level_diff_tol=0.3):
    """Extract motion segments with amplitude above threshold."""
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
def compute_L(z):
    drop_idx = find_drop_region(z)
    return np.max(z[drop_idx:]) - np.mean(z[-200:])

def compute_h(z):
    drop_idx = find_drop_region(z)
    return np.max(z[drop_idx:])

def compute_theta(z, L, h, r0, alpha):
    return (-r0 + np.sqrt(r0**2 - 2 * alpha * (h - L - z))) / alpha

def compute_theta_dot(z, L, h, r0, alpha):
    theta = compute_theta(z, L, h, r0, alpha)
    return compute_derivative(theta)

# =========================
# 🔹 DATA LOADING
# =========================
def load_csv_series(data_dir):
    """Load all CSV files from directory into a list of arrays."""
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    return [np.loadtxt(os.path.join(data_dir, f)) for f in files]

def load_concave_regions(data_dir):
    """Load all concave regions from CSV files."""
    z_list = load_csv_series(data_dir)
    regions = []
    for z in z_list:
        regions.extend(get_concave_regions(z))
    return regions

# =========================
# 🔹 SIGNAL PROCESSING
# =========================
def average_z_dot(z, window=30):
    """Smoothed z_dot after drop."""
    z_dot = compute_derivative(z)
    drop_idx = find_drop_region(z)
    kernel = np.ones(window) / window
    z_dot_avg = np.convolve(z_dot, kernel, mode='same')
    return z_dot_avg

# =========================
# 🔹 VISUALIZATION
# =========================
def plot_measurement(z):
    """Plot z_dot, smoothed derivative, and collision points."""
    drop_idx = find_drop_region(z)
    collisions = get_collision_indices(z)
    z_dot = compute_derivative(z)
    z_dot_avg = average_z_dot(z)

    t = np.arange(len(z) - drop_idx)
    plt.figure(figsize=(12,5))
    plt.plot(t, z_dot[drop_idx:], label="z_dot")
    plt.plot(z_dot_avg[drop_idx:], label="avg z_dot")

    # Mark collisions
    for c in collisions:
        if c >= drop_idx:
            x = c - drop_idx
            plt.axvline(x=x, linestyle='--', alpha=0.5)
            plt.plot(x, z[c], 'ro')

    plt.xlabel("Time (frames)")
    plt.ylabel("z / z_dot")
    plt.title("Z dynamics")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_all_measurements(data_dir, file_index=5):
    """Plot measurement of a single CSV file by index."""
    z_list = load_csv_series(data_dir)
    if file_index >= len(z_list):
        raise IndexError("File index out of range")
    plot_measurement(z_list[file_index])