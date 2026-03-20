import numpy as np
import matplotlib.pyplot as plt
import os

from measurments_parameters import dt, h, r0, alpha
def find_constant_region(z, window=152, tol=1.1e-6, min_height=1):
    # Find the first region where the height is constant
    for i in range(window, len(z)):
        
        if np.abs(z[i]-z[i-window]) < tol and  z[i] > min_height:
            return i
    return 0
def find_drop_region(z, window=5, tol=0.005):
    # Find the first region where the height drops
    constant_idx=find_constant_region(z)
    
    for i in range(constant_idx, len(z)-window):
        if  np.abs(z[i]-z[i-window]) > tol:
            return i-window
    return 0
def get_collision_indices(z):
    drop_idx = find_drop_region(z)
    collisions_indexes = []
    idx = drop_idx
    window = 9 
    while idx < len(z) - window:
        # Check if all differences in the window are positive (local minimum)
        diffs = [z[idx - i] - z[idx - i + 1] for i in range(window, 0, -1)] + [z[idx + i] - z[idx + i - 1] for i in range(1, window + 1)]
        if all(d > 0 for d in diffs):
            collisions_indexes.append(idx)
            idx += 10  # skip ahead to avoid close duplicates
        else:
            idx += 1
    return collisions_indexes
def get_concave_regions(z,level_diff_tol=0.1):
    collisions_indices = get_collision_indices(z)
    concave_regions=[]
    for i in range(len(collisions_indices)-1):
        if max(z[collisions_indices[i]:collisions_indices[i+1]])-min(z[collisions_indices[i]:collisions_indices[i+1]]) > level_diff_tol:
            concave_regions.append(z[collisions_indices[i]:collisions_indices[i+1]])   

    return concave_regions
def load_measuerment_and_get_concave_regions(data_dir):
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    all_concave_regions = []
    for fname in files:
        path = os.path.join(data_dir, fname)
        z = np.loadtxt(path)
        all_concave_regions.extend(get_concave_regions(z))
    return all_concave_regions

def get_L(z):
    drop_idx = find_drop_region(z)
    return max(z[drop_idx:]) - np.mean(z[-200:])
def get_h(z):
    drop_idx = find_drop_region(z)
    return max(z[drop_idx:])



def get_z_dots(z):
    z = np.asarray(z)
    z_dots = np.zeros_like(z)

    # Central differences for interior points
    z_dots[1:-1] = (z[2:] - z[:-2]) / (2 * dt)
    # Forward difference for the first point
    z_dots[0] = (z[1] - z[0]) / dt
    # Backward difference for the last point
    z_dots[-1] = (z[-1] - z[-2]) / dt
    return z_dots
def get_theta(z, L, h,r0, alpha):
    return (-r0 + np.sqrt(r0**2 - 4 * ((h - L - z) * alpha / 2))) / (alpha / 2)

def get_theta_dots(z, L, h,r0, alpha):
    theta = get_theta(z, L, h, r0, alpha)
    theta_dots = np.zeros_like(theta)
    # Central differences for interior points
    theta_dots[1:-1] = (theta[2:] - theta[:-2]) / (2 * dt)
    # Forward difference for the first point
    theta_dots[0] = (theta[1] - theta[0]) / dt
    # Backward difference for the last point
    theta_dots[-1] = (theta[-1] - theta[-2]) / dt
    return theta_dots
def get_z(data_dir):
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    z_values = []
    for fname in files:
        path = os.path.join(data_dir, fname)
        z = np.loadtxt(path)
        z_values.append(z)
    return z_values
def average_z_dots(z, window=25):
    z_dots = get_z_dots(z)
    drop_idx = find_drop_region(z)

    # Work only after drop
    z_dots_cut = z_dots[drop_idx:]

    collisions_indices = get_collision_indices(z[drop_idx:])

    z_dots_initial_average = []

    for i in range(len(collisions_indices) - 1):
        start = collisions_indices[i]
        end = collisions_indices[i + 1]

        for j in range(start, end):
            j_end = min(j + window, len(z_dots_cut))
            segment = z_dots_cut[j:j_end]

            if len(segment) > 0:
                z_dots_initial_average.append(np.mean(segment))

    return np.array(z_dots_initial_average)
def plot_all_measurements(data_dir):
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])

    fig, ax = plt.subplots(figsize=(12, 5))

    for fname in [files[5]]:
        path = os.path.join(data_dir, fname)
        z = np.loadtxt(path)

        L = get_L(z)
        drop_idx = find_drop_region(z)
        collisions = get_collision_indices(z)

        z_dots = get_z_dots(z)
        
        t = np.arange(len(z) - collisions[0])
        
        color = "red"

        # Plot z and z_dot
        #ax.plot(t, z[drop_idx:], label=f"{fname} z", color="blue")
        ax.plot(t, z_dots[collisions[0]:], '-', label=f"{fname} z_dot", color="orange")

        # Collision markers
        for c in collisions:
            if c >= drop_idx:
                x = c - drop_idx
                ax.axvline(x=x, color=color, linestyle='--', alpha=0.5)
                ax.plot(x, z[c], 'o', color=color)

    z_dots_mean = average_z_dots(z)
    ax.plot(z_dots_mean, label=f"{fname} z_dot", color="blue")
    # Labels and titles
    ax.set_ylabel("Z / Z dot")
    ax.set_xlabel("Time (frames)")
    ax.set_title("Z dynamics")

    ax.legend()

    plt.tight_layout()
    plt.show()