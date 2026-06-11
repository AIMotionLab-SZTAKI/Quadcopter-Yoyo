import numpy as np
from matplotlib import pyplot as plt
import casadi as ca
from utils.parameters import dt_optitrack as dt
from identification.dynamics import *
from identification.preprocess_data import (
    compute_L, compute_h, get_collision_indices,
    compute_derivative, find_drop_region, average_z_dot,
    get_final_index
)

class EKF:
    def __init__(self, r0, alpha, m, J, L, h, dt, beta):
        # Model parameters
        self.r0 = r0
        self.alpha = alpha
        self.m = m
        self.J = J
        self.L = L
        self.h = h
        self.dt = dt
        self.beta = beta  # Coefficient of restitution for impact
        self.toggle = True  # Toggle for impact/reset logic

        # Casadi functions for Jacobians
        self.F_ca = self.create_F_function()
        self.H_ca = self.create_H_function()
        self.y = 0

        # State vector and covariance
        self.x = np.array([0.0, 100.0])  # [theta, theta_dot]
        self.P = np.eye(2) * 0.1         # State covariance
        self.Q = np.eye(2) * 1e-5        # Process noise covariance
        self.R = np.array([[1e-6]])      # Measurement noise covariance
        self.I = np.eye(2)

    def reset(self):
        """Reset the velocity during impact and optionally inflate covariance."""
        theta_dot = -self.x[1] * self.beta
        self.x[1] = theta_dot  # Only reset the velocity
        self.P *= 1.5           # Inflate covariance after impact
    def create_F_function(self):
        """Create system Jacobian F(x) using Casadi."""
        x_sym = ca.SX.sym('x', 2)
        x_next = rk4_step(x_sym, self.r0, self.alpha, self.m, self.J, self.dt)
        F_expr = ca.jacobian(x_next, x_sym)
        return ca.Function('F_ca', [x_sym], [F_expr])

    def create_H_function(self):
        """Create measurement Jacobian H(x) using Casadi."""
        x_sym = ca.SX.sym('x', 2)
        z_pred = g(x_sym, self.L, self.h, self.r0, self.alpha)
        H_expr = ca.jacobian(z_pred, x_sym)
        return ca.Function('H_ca', [x_sym], [H_expr])

    def predict(self):
        """EKF prediction step: propagate state and covariance."""
        self.x = np.array(rk4_step(self.x, self.r0, self.alpha, self.m, self.J, self.dt)).flatten()
        F = np.array(self.F_ca(self.x))
        self.P = F @ self.P @ F.T + self.Q



    def update(self, z_meas):
        """EKF update step using measurement z_meas."""
        z_pred = float(g(self.x, self.L, self.h, self.r0, self.alpha))
        self.y = np.array([z_meas - z_pred])
        H = np.array(self.H_ca(self.x))
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)  # Kalman gain
        
        # Check for impact and apply reset logic
        if impact(self.h, z_pred, self.L) and self.toggle:
            self.reset()
            self.toggle = False
        elif not impact(self.h, z_pred, self.L):
            self.toggle = True

        # Standard EKF update
        self.x = self.x + (K @ self.y).flatten()
        self.P = (self.I - K @ H) @ self.P

    def step(self, measurement):
        """One EKF iteration: predict + update."""
        self.predict()
        self.update(measurement)
        return self.x.copy()

    def plot_ekf_results(self, z):
        """Visualize EKF predictions vs measurements."""

        # Focus on the interesting drop region
        self.L = compute_L(z)
        self.h = compute_h(z)
        z = z[find_drop_region(z):get_final_index(z)]

        # Initialize state from first measurement
        theta0 = compute_theta(z[0], self.L, self.h, self.r0, self.alpha)
        theta_dot0 = 0.0
        self.x = np.array([theta0, theta_dot0])

        # Store predictions and measurements
        z_pred_list, z_dot_pred_list, meas_list = [], [], []

        for meas in z:
            x_est = self.step(meas)
            z_pred = g(x_est, self.L, self.h, self.r0, self.alpha)
            z_dot_pred = x_est[1] * radius(x_est[0], self.r0, self.alpha)

            z_pred_list.append(float(z_pred))
            z_dot_pred_list.append(float(z_dot_pred))
            meas_list.append(float(meas))

        # Convert lists to numpy arrays
        z_pred_list = np.array(z_pred_list)
        z_dot_pred_list = np.array(z_dot_pred_list)
        z = np.array(meas_list)

        # Measured velocity
        z_dot = compute_derivative(z)

        # Time axis (dt-based)
        dt = getattr(self, "dt", 1.0)
        t = np.arange(len(z)) * dt

        # Plot
        fig, ax1 = plt.subplots(figsize=(12, 5))

        # Left axis: position
        ax1.plot(t, z, label="Measured z", color="blue", linewidth=1)
        ax1.plot(t, z_pred_list, label="EKF z_pred", color="red", linewidth=1.5)
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel("z [m]")
        ax1.grid(True)

        # Right axis: velocity
        ax2 = ax1.twinx()
        ax2.plot(t, z_dot, label="Numerically differentiated z_dot", color="orange", linewidth=1)
        ax2.plot(t, z_dot_pred_list, label="EKF z_dot_pred", color="green", linestyle="--")
        ax2.set_ylabel("z_dot [m/s]")

        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

        plt.title("EKF State Estimation vs Measurements")
        plt.tight_layout()
        plt.show()