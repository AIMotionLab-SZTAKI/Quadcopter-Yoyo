import numpy as np
import casadi as ca
import math
import os
import csv
# === Physical parameters ===
L = 0.5             # Length of the pendulum or rope (meters)
m = 0.066           # Mass (kg)
r0 = 0.005          # Initial radius or reference length (meters)
J = 6.908495504678889e-05     # Moment of inertia (kg*m^2)
alpha = 3.72134120688951e-06   # Coefficent of the radius function
g = 9.81            # Gravitational acceleration (m/s^2)
beta = 0.88         # Damping coefficient
# === MPC parameters ===
dt_max = 0.05       # Maximum allowed time step
dt_min = 0.001      # Minimum allowed time step
N = 100              # Prediction horizon length (number of shooting nodes)

U_min = -g           # Minimum control input
U_max = 5.5          # Maximum control input

h_min = 0.7         # Minimum height
h_max = 1.8         # Maximum height
theta_max=(-r0+np.sqrt(r0**2-4*(-L*alpha/2)))/(2*alpha/2)
theta_min=-100
theta_0=theta_max-16

# === Initial values ===
x0_val = np.array([theta_0, 0, 1, 0, dt_min])   # Initial state [theta, theta_dot, h, h_dot, dt]
x0_init = np.ones([N, 5]).flatten()  # Initial guess for the solver (For the Ipopt solver)
x0_init = np.concatenate([x0_init, x0_val.flatten()])  # Append actual initial state
# === Target (reference) state ===
theta_ref = 0
theta_dot_ref = -110
h_ref = 1
h_dot_ref = 0.0
h_tolarance = 0.1

max_computing_time = 0.5     # Max time per ACADOS solve (seconds)
x_target = np.array([theta_ref, theta_dot_ref, h_ref, h_dot_ref])

# === Parameter dictionary for the Controller class ===
params = {

    # --- Physical parameters ---
    "L": 1.213,          # [m] reference height (collision threshold)
    "m": 0.045,          # [kg] mass of the sliding object on the spiral
    "r0": 0.015,         # [m] base radius of the spiral
    "J": 2.5e-5,         # [kg·m²] inertia of the sliding object
    "alpha": 0.12,       # [1/rad] spiral curvature coefficient
    "g": 9.81,           # [m/s²] gravitational acceleration
    "beta": 0.45,        # restitution coefficient (impact bounce)

    # --- MPC parameters ---
    "dt_min": 0.005,     # [s] minimum integration step
    "dt_max": 0.02,      # [s] maximum integration step
    "U_min": -5.0,       # [m/s²] minimum vertical acceleration input
    "U_max":  5.0,       # [m/s²] maximum vertical acceleration input
    "h_min": 0.0,        # [m] minimum allowed drone height
    "h_max": 2.5,        # [m] maximum allowed drone height

    # Target state for MPC (desired final state)
    "x_target": ca.DM([0.0, 0.0, 1, 0.0]),

    # --- Other settings ---
    "max_computing_time": max_computing_time  # [s] maximum allowed MPC solve time
}



simulation_time=5

optitrack_ip = "192.168.2.141"
dt_optitrack=1/120
grav=9.81
measurments="mesurments/data"


# === Parameters for the measurment
measurment_time = 10
z_ref = 0.425
middle = [-0.16, -1.98]
z_min = 0.1
z_max = 1.5
R = 0.15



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

    # 🔥 CSAK DATA szűrés
    betas_data = betas[types == "data"]

    results = {
        "beta_min": np.min(betas_data) if len(betas_data) > 0 else None,
        "beta_max": np.max(betas_data) if len(betas_data) > 0 else None,
        "beta_avg": np.mean(betas_data) if len(betas_data) > 0 else None,
        "beta_std": np.std(betas_data) if len(betas_data) > 0 else None,
        "count": len(betas_data)
    }

    return results, betas, types
betas_path="../mesurments/betas"
results, betas,types= get_betas(betas_path)
