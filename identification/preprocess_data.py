import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks
from utils.parameters import dt_optitrack as dt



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

def find_constant_region(z, window=100, tol=0.002, min_height=0.75):
    """
    Find first plateau/flat region of the signal where amplitude variation is below tol.
    """
    for i in range(window, len(z)):
        if abs(z[i] - z[i - window]) < tol and z[i] > min_height:
            return i
    return 0


def find_drop_region(z, window=10, tol=0.005):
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
    Compute L parameter from measured z: top height minus the lowest bounce.

    Only the bouncing part (drop -> final index) is used: after the motion the
    suspension point can drift, so the resting height is not the bottom.
    """
    return compute_h(z) - compute_minimum_z(z)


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
# 🔹 DROP EXTRACTION
# =========================
def split_into_arcs(z_flat, h, L, bottom_tol=0.25, prominence=0.05,
                    min_distance=20, smooth_window=5):
    """
    Split the drop into arcs between bounces.

    Bounces are the minima of the lightly smoothed signal with a prominence
    of at least prominence*L, at least min_distance samples apart, and close
    to the bottom (h - L). This is robust to the marker noise that breaks
    the strict monotonicity test of get_collision_indices.
    Returns a list of (start, end) sample indices, end inclusive.
    """
    n = len(z_flat)
    z_pad = np.pad(np.asarray(z_flat, dtype=float), smooth_window // 2, mode="edge")
    z_smooth = np.convolve(z_pad, np.ones(smooth_window) / smooth_window, mode="valid")

    minima, _ = find_peaks(-z_smooth, prominence=prominence * L, distance=min_distance)
    bounces = [
        int(c) for c in minima
        if 0 < c < n - 1 and z_flat[c] - (h - L) < bottom_tol * L
    ]
    edges = sorted(set([0] + bounces + [n - 1]))
    return list(zip(edges[:-1], edges[1:]))


def find_release_index(z_flat, h, L, dt, fit_range=(0.01, 1)):
    """
    Estimate the sample where the yoyo is released (starts from rest).

    A parabola is fitted to the early part of the first fall (samples that
    dropped between fit_range[0]*L, at least 1 cm, and fit_range[1]*L).
    Its vertex is the moment of zero velocity, i.e. the release.
    """
    first_bounce = split_into_arcs(z_flat, h, L)[0][1]
    z_fall = np.asarray(z_flat[:first_bounce + 1], dtype=float)

    drop = z_fall[0] - z_fall
    selected = (drop > max(fit_range[0] * L, 0.01)) & (drop < fit_range[1] * L)
    t = np.arange(len(z_fall)) * dt

    p = np.polyfit(t[selected], z_fall[selected], 2)
    t_release = -p[1] / (2 * p[0])

    return int(np.clip(round(t_release / dt), 0, first_bounce - 1))


def extract_drop(z, dt):
    """
    Extract the bouncing part of a measurement.

    Returns a dict with:
      z             - signal from the detected drop to the end of the bounces
                      (the yoyo may still be held for the first samples),
      h, L          - top height and string length,
      release_index - sample in z where the yoyo is released from rest,
      bounces       - sample indices in z of the bounces.
    """
    drop_index = find_drop_region(z)
    final_index = get_final_index(z)
    z_drop = np.asarray(z[drop_index:final_index-1], dtype=float)

    L = compute_L(z)
    h = compute_h(z)

    release_index = find_release_index(z_drop, h, L, dt)
    bounces = [start for start, _ in split_into_arcs(z_drop, h, L)[1:]]

    return {
        "z": z_drop,
        "h": h,
        "L": L,
        "release_index": release_index,
        "bounces": bounces
    }


# =========================
# 🔹 DATA LOADING
# =========================

def fill_nan_gaps(z):
    """
    Linearly interpolate NaN gaps (marker dropouts) inside the signal.
    Leading/trailing NaNs (marker not yet / no longer visible) are kept.
    """
    z = np.asarray(z, dtype=float).copy()
    valid = np.where(~np.isnan(z))[0]
    if len(valid) < 2:
        return z

    inner = np.arange(valid[0], valid[-1] + 1)
    z[inner] = np.interp(inner, valid, z[valid])
    return z


def load_csv_identification(data_dir):
    """
    Load all CSV files in a directory into a list of numpy arrays.
    """
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    return [fill_nan_gaps(np.loadtxt(os.path.join(data_dir, f))) for f in files]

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


def smooth_derivative(z, dt, window=25):
    """
    Unbiased smoothed derivative: moving average with edge padding,
    then central differences. (np.convolve 'same' pads with zeros,
    which halves the derivative at the boundaries.)
    """
    z = np.asarray(z, dtype=float)
    z_pad = np.pad(z, window // 2, mode="edge")
    z_smooth = np.convolve(z_pad, np.ones(window) / window, mode="valid")
    return np.gradient(z_smooth, dt)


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


