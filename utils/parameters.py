import numpy as np
import casadi as ca
# === Physical parameters ===
L = 0.5             # Length of the pendulum or rope (meters)
m = 0.066           # Mass (kg)
r0 = 0.005          # Initial radius or reference length (meters)
J = 0.0000628       # Moment of inertia (kg*m^2)
alpha = 0.0000165   # Coefficent of the radius function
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

d=0.1651
theta_0=(-r0 + np.sqrt(r0**2 - 2*( -(L - d) * alpha)))/ alpha
# === Initial values ===
x0_val = np.array([theta_max, 0, 1., 0, dt_min])   # Initial state [theta, theta_dot, h, h_dot, dt]
x0_init = np.ones([N, 5]).flatten()  # Initial guess for the solver (For the Ipopt solver)
x0_init = np.concatenate([x0_init, x0_val.flatten()])  # Append actual initial state
# === Target (reference) state ===
theta_ref = 0
theta_dot_ref = 80 / (-beta)   # Reference angular velocity computed from initial condition
h_ref = 1
h_dot_ref = 0.0
h_tolarance=0.1
x_target = np.array([theta_ref, theta_dot_ref, h_ref, h_dot_ref])
max_computing_time = 0.1      # Max time per ACADOS solve (seconds)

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


simulation_time=100

optitrack_ip = "192.168.2.141"
dt_optitrack=1/120
grav=9.81
measurments="mesurments/data/"


# === PArameters for the measurment
measurment_time = 10
z_ref = 0.425
middle = [-0.16, -1.98]
z_min = 0.1
z_max = 1.5
R = 0.15