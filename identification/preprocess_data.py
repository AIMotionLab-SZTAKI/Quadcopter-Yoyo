import numpy as np
import matplotlib.pyplot as plt
import os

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
    drop_idx=find_drop_region(z)
    concave_regions=[]
    for i in range(len(collisions_indices)-1):
        if max(z[collisions_indices[i]:collisions_indices[i+1]])-min(z[collisions_indices[i]:collisions_indices[i+1]]) > level_diff_tol:
            concave_regions.append(z[collisions_indices[i]:collisions_indices[i+1]])    

    return concave_regions
def load_measuerment_and_get_concave_regions(data_dir):
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    all_concave_regions = []
    for fname in [files[1], files[2]]:
        path = os.path.join(data_dir, fname)
        z = np.loadtxt(path)
        print(len(get_concave_regions(z)))
        all_concave_regions.extend(get_concave_regions(z))
        print(len(all_concave_regions))
    return all_concave_regions
def plot_all_measurements(data_dir):
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    plt.figure(figsize=(10, 6))
    for fname in [files[1],files[2]]:
        path = os.path.join(data_dir, fname)
        z = np.loadtxt(path)
        drop_idx = find_drop_region(z)
        collisions = get_collision_indices(z)
       
        t = np.arange(len(z) - drop_idx)
        # Plot and get color
        line, = plt.plot(t, z[drop_idx:], label=fname)
        color = line.get_color()
        # Plot collision points with same color
        for c in collisions:
            if c >= drop_idx:
                plt.axvline(x=c-drop_idx, color=color, linestyle='--', alpha=0.7)
                plt.plot(c-drop_idx, z[c], marker='o', color=color)
    plt.xlabel('Time (frames)')
    plt.ylabel('Z value')
    plt.title('All Measurements (from drop region, collisions marked)')
    plt.legend()
    (load_measuerment_and_get_concave_regions(data_dir))
    plt.show()
