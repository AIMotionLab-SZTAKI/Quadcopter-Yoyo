import numpy as np
import matplotlib.pyplot as plt
import os

from utils.measurments_parameters import dt, h, r0, alpha


# =========================
# 🔹 BASIC UTILITIES
# =========================

def compute_derivative(signal):
    """Central difference derivative."""
    signal = np.asarray(signal)
    d = np.zeros_like(signal)

    d[1:-1] = (signal[2:] - signal[:-2]) / (2 * dt)
    d[0] = (signal[1] - signal[0]) / dt
    d[-1] = (signal[-1] - signal[-2]) / dt

    return d


# =========================
# 🔹 REGION DETECTION
# =========================

def find_constant_region(z, window=150, tol=1e-6, min_height=1):
    """Find first flat region (plateau)."""
    for i in range(window, len(z)):
        if abs(z[i] - z[i - window]) < tol and z[i] > min_height:
            return i
    return 0


def find_drop_region(z, window=5, tol=0.005):
    """Find where signal starts decreasing."""
    start = find_constant_region(z)

    for i in range(start, len(z) - window):
        if abs(z[i] - z[i - window]) > tol:
            return i - window
    return 0


def get_collision_indices(z, window=9, skip=10):
    """Detect local minima (collisions)."""
    drop_idx = find_drop_region(z)

    indices = []
    i = drop_idx

    while i < len(z) - window:
        diffs = (
            [z[i - k] - z[i - k + 1] for k in range(window, 0, -1)] +
            [z[i + k] - z[i + k - 1] for k in range(1, window + 1)]
        )

        if all(d > 0 for d in diffs):
            indices.append(i)
            i += skip
        else:
            i += 1

    return indices


def get_concave_regions(z, level_diff_tol=0.14):
    """Extract valid motion segments between collisions."""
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
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    return [np.loadtxt(os.path.join(data_dir, f)) for f in files]


def load_concave_regions(data_dir):
    z_list = load_csv_series(data_dir)

    regions = []
    for z in z_list:
        regions.extend(get_concave_regions(z))

    return regions


# =========================
# 🔹 SIGNAL PROCESSING
# =========================

def average_z_dot(z, window=25):
    """Compute smoothed z_dot after drop."""
    z_dot = compute_derivative(z)

    drop_idx = find_drop_region(z)
    z_dot = z_dot[drop_idx:]

    collisions = get_collision_indices(z[drop_idx:])

    averages = []

    for i in range(len(collisions) - 1):
        start, end = collisions[i], collisions[i + 1]

        for j in range(start, end):
            segment = z_dot[j:min(j + window, len(z_dot))]

            if len(segment):
                averages.append(np.mean(segment))

    return np.array(averages)


# =========================
# 🔹 VISUALIZATION
# =========================

def plot_measurement(z):
    fig, ax = plt.subplots(figsize=(12, 5))

    drop_idx = find_drop_region(z)
    collisions = get_collision_indices(z)

    z_dot = compute_derivative(z)

    t = np.arange(len(z) - drop_idx)

    # Plot derivative
    ax.plot(t, z_dot[drop_idx:], label="z_dot", linestyle='-')

    # Mark collisions
    for c in collisions:
        if c >= drop_idx:
            x = c - drop_idx
            ax.axvline(x=x, linestyle='--', alpha=0.5)
            ax.plot(x, z[c], 'o')

    # Smoothed signal
    z_dot_avg = average_z_dot(z)
    ax.plot(z_dot_avg, label="avg z_dot")

    ax.set_xlabel("Time (frames)")
    ax.set_ylabel("z / z_dot")
    ax.set_title("Z dynamics")
    ax.legend()

    plt.tight_layout()
    plt.show()


def plot_all_measurements(data_dir, file_index=5):
    z_list = load_csv_series(data_dir)

    if file_index >= len(z_list):
        raise IndexError("File index out of range")

    plot_measurement(z_list[file_index])