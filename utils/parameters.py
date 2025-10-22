import numpy as np
import casadi as ca

# === Fizikai paraméterek ===
L = 0.6
m = 0.045
r0 = 0.005
J = 0.00003
alpha = 0.0000165
g = 9.81
beta = 0.85

# === MPC paraméterek ===
dt_max = 0.05
dt_min = 0.001
N = 100
M = 1

U_min = -5.
U_max = 5.

h_min = 0.7
h_max = 1.8

# === Kezdőértékek ===
x0_val = np.array([0, 100, 1, 0, dt_min])
x0_init = np.zeros([int(N / M), 5]).flatten()
x0_init = np.concatenate([x0_init, x0_val.flatten()])

# === Célállapot ===
theta_ref = 0
theta_dot_ref = x0_val[1] / (-beta)
h_ref = 1
h_dot_ref = 0

x_target = np.array([theta_ref, theta_dot_ref, h_ref, h_dot_ref])
max_computing_time = 0.45

# === Paraméter-szótár a Controller osztályhoz ===
params = {
    # Fizikai paraméterek
    "L": L,
    "m": m,
    "r0": r0,
    "J": J,
    "alpha": alpha,
    "g": g,
    "beta": beta,

    # MPC paraméterek
    "dt_min": dt_min,
    "dt_max": dt_max,
    "U_min": U_min,
    "U_max": U_max,
    "h_min": h_min,
    "h_max": h_max,
    "x_target": ca.DM(x_target),

    # Egyéb beállítás
    "max_computing_time": max_computing_time
}