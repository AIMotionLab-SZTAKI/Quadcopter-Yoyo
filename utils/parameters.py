import numpy as np
import casadi as ca
import math
import os
import csv
# === Physical parameters ===
L = 0.5             # Length of the pendulum or rope (meters)
m = 0.066           # Mass (kg)
r0 = 0.005          # Initial radius or reference length (meters)
J = 6.324690966323201e-05     # Moment of inertia (kg*m^2)
alpha = 1.4178651356745504e-06   # Coefficent of the radius function
g = 9.81            # Gravitational acceleration (m/s^2)
beta = 0.90         # Damping coefficient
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
x0_val = np.array([theta_0, 0, 1., 0, dt_min])   # Initial state [theta, theta_dot, h, h_dot, dt]
x0_init = np.ones([N, 5]).flatten()  # Initial guess for the solver (For the Ipopt solver)
x0_init = np.concatenate([x0_init, x0_val.flatten()])  # Append actual initial state
# === Target (reference) state ===
theta_ref = 0
theta_dot_ref = -110 
h_ref = 1
h_dot_ref = 0.0
h_tolarance = 0.1

max_computing_time = 0.1     # Max time per ACADOS solve (seconds)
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
measurments="mesurments/data/"


# === Parameters for the measurment
measurment_time = 10
z_ref = 0.425
middle = [-0.16, -1.98]
z_min = 0.1
z_max = 1.5
R = 0.15


meas_h_std = 0.001
meas_h_dot_std_best = 0.0
meas_h_dot_std_worst = 2 * meas_h_std**2
meas_h_mean=0
meas_h_dot_mean=meas_h_mean

meas_theta_std = 1
meas_theta_dot_std_best = 0.0
meas_theta_dot_std_worst = 2 * meas_theta_std**2
meas_theta_std_mean=0
meas_theta_dot_mean=meas_h_mean


process_std = 0.001
process_mean=0

def get_betas(data_dir):
    betas = []

    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))

    for file in files:
        filepath = os.path.join(data_dir, file)

        with open(filepath, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                betas.append(float(row["beta"]))

    betas = np.array(betas)
    

    results = {
        "beta_min": np.min(betas) if len(betas) > 0 else None,
        "beta_max": np.max(betas) if len(betas) > 0 else None,
        "beta_avg": np.mean(betas) if len(betas) > 0 else None,
        "beta_std": np.std(betas) if len(betas) > 0 else None
       
    }

    return results,betas
betas_path="/home/tomi/AIMotionLab-Virtual/scripts/drone yoyo/mesurments/betas"
stats, betas = get_betas(betas_path)
