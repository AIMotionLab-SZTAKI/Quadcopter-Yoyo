import numpy as np
import casadi as ca
import math
import os
import csv
# === Physical parameters ===
L = 0.656            # Original is 0.81 # Length of the pendulum or rope (meters)
m = 0.116           # Mass (kg)
r0 = 0.01          # Initial radius or reference length (meters)
J =  8.94683271823097e-05  # Moment of inertia (kg*m^2)
alpha = 9.974811734154164e-05  # Coefficent of the radius function
g = 9.81            # Gravitational acceleration (m/s^2)
beta = 0.8244190948697441        # Damping coefficient, we should decrease, the real measurments are extremely large.
# === MPC parameters ===
dt_max = 0.05       # Maximum allowed time step
dt_min = 0.001      # Minimum allowed time step
N = 100              # Prediction horizon length (number of shooting nodes)

U_min = -g           # Minimum control input
U_max = 5.5          # Maximum control input

h_min = 0.75         # Minimum height
h_max = 1.5         # Maximum height
# 0.1632 is the offset between the yoyo height and the drone height at the initial position 
theta_max=(-r0+np.sqrt(r0**2-2*((0.1632-L)*alpha)))/alpha
theta_min=-100

# === Initial values ===
x0_val = np.array([theta_max,  0,  1, 0, 1.00000000e-03])   # Initial state [theta, theta_dot, h, h_dot, dt]
                                # x0 = [4.20561876e+01 0.00000000e+00 1.06755923e+00 0.00000000e+00 jó
                                # x0 = [-3.87734002e+00  1.61802649e+02  1.06709285e+00 -8.55314870e-03 rossz ez 1.17 és href 1 (1.2 és href 1.1)
                                # x0 = [2.11920300e+00  4.22237063e+01  7.53265315e-01 -4.14155607e-01 1.00000000e-03]
                                # x0 = [-1.42011554e+00  5.23933785e+01  7.48846309e-01  7.96766889e-01 1.00000000e-03]
x0_init = np.ones([N, 5]).flatten()  # Initial guess for the solver (For the Ipopt solver)
x0_init = np.concatenate([x0_init, x0_val.flatten()])  # Append actual initial state
# === Target (reference) state ===
theta_ref = 0
theta_dot_ref = -110
h_ref = 1
h_dot_ref = 0.0
h_tolarance = 0.3

max_computing_time = 0.08     # Max time per ACADOS solve (seconds)
x_target = np.array([theta_ref, theta_dot_ref, h_ref, h_dot_ref])
# === Parameter dictionary for the Controller class ===
params = {
    # Physical parameters
    "L": L,
    "m": m,
    "r0": r0,
    "J": J,
    "alpha": alpha,
    "g": g,
    "beta": beta,

    # MPC parameters
    "dt_min": dt_min,
    "dt_max": dt_max,
    "U_min": U_min,
    "U_max": U_max,
    "h_min": h_min,
    "h_max": h_max,
    "x_target": ca.DM(x_target),   
    # Other settings
    "max_computing_time": max_computing_time
}


simulation_time=5

optitrack_ip = "192.168.2.141"
dt_optitrack=1/120
grav=9.81
measurments_identification="measurements/identification/data/yoyo_v2"
measurments_flight="measurements/real_flights"

# === Parameters for the measurment
measurment_time = 20




process_std = 0.000
process_mean=0


J_e=2e-5
J_mean=J

alpha_e=1e-6
alpha_mean=alpha
def get_betas(data_dir):
    betas = []
    series_ids = []
    types = []

    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))

    for file in files:
        filepath = os.path.join(data_dir, file)

        with open(filepath, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                betas.append(float(row["beta"]))
                series_ids.append(int(row["series_id"]))
                types.append(row["type"].strip().lower())

    betas = np.array(betas)
    series_ids = np.array(series_ids)
    types = np.array(types)

    betas_data = betas[types == "data"]

    results = {
        "beta_min": np.min(betas_data) if len(betas_data) > 0 else None,
        "beta_max": np.max(betas_data) if len(betas_data) > 0 else None,
        "beta_avg": np.mean(betas_data) if len(betas_data) > 0 else None,
        "beta_std": np.std(betas_data) if len(betas_data) > 0 else None,
        "count": len(betas_data)
    }

    return results, betas, types
betas_path="/home/tomi/AIMotionLab-Virtual/scripts/drone yoyo/measurements/identification/betas"
results, betas,types= get_betas(betas_path)
