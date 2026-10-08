import numpy as np
from matplotlib import pyplot as plt
import casadi as ca
from identification.dynamics import impact, g, rk4_step, radius, compute_theta
from identification.preprocess_data import (
    compute_derivative, find_drop_region,
    get_final_index
)
class EKF:
    def __init__(self, r0, alpha, m, J, L, dt, beta ,x0):
        """
        Extended Kalman Filter for a nonlinear 4‑state system:
        x = [theta, theta_dot, h, h_dot]

        theta      – angular position of the spiral
        theta_dot  – angular velocity
        h          – vertical position of the drone
        h_dot      – vertical velocity of the drone

        The EKF estimates these states using:
        - nonlinear dynamics f(x, u)
        - nonlinear measurement model g(x)
        - Jacobians F(x,u) and H(x)

        Parameters:
        r0, alpha  – geometric parameters of the spiral
        m, J       – mass and inertia parameters
        L          – reference length (collision threshold)
        dt         – sampling time
        beta       – restitution coefficient for impacts
        x0         – initial state vector
        """
        self.collision_event = False
        self.start_flag=True
        # Store model parameters
        self.r0 = r0
        self.alpha = alpha
        self.m = m
        self.J = J
        self.L = L
        self.dt = dt
        self.beta = beta
  
        # Toggle used to ensure impact reset happens only once per collision
        self.timer = 0
        # Initial state vector
        self.x = x0
        self.h = self.x[2]  # store h for impact detection
        

        # Build Casadi Jacobian functions for F(x,u) and H(x)
        # These are symbolic functions that compute Jacobians efficiently at runtime.
        self.F_ca = self.create_F_function()
        self.H_ca = self.create_H_function()

        # Innovation vector (for debugging)
        self.y = 0

        # Initial state covariance matrix P
        # This encodes how uncertain the filter is about each state.
        # Larger values → EKF trusts measurements more.
        # Smaller values → EKF trusts its model more.
        self.P = np.diag([
            5e+4,   
            5e+5,   
            1e-1,  
            1e+1    
        ])

        # Process noise covariance Q
        # This encodes how uncertain the dynamics model is.
        # Larger Q → EKF allows states to change more freely.
        self.Q = np.diag([
            5e+1,   # theta process noise
            5e+1,   # theta_dot process noise
            1e-3,   # h process noise (very small)
            1e-2    # h_dot process noise (very small)
        ])

        # Measurement noise covariance R
        # Two measurements: z and h
        # The measurement of the h is more accurate
        # (rigidbody vs filtered pointcloud)
        self.R = np.diag([1e-1, 1e-4])

        # Identity matrix for covariance update
        self.I = np.eye(4)

    def reset(self):
        """
        Impact reset logic:
        When the spiral hits the top (collision), the angular velocity theta_dot
        is reversed and scaled by the restitution coefficient beta.

        Only theta_dot is reset; theta, h, and h_dot remain unchanged.

        After the reset, P is inflated to reflect increased uncertainty.
        """
        theta_dot = -self.x[1] * self.beta
        self.x[1] = theta_dot
        
        self.P[0][0] *= 1.1
        self.P[1][1] *= 1.1
        

    def create_F_function(self):
        """
        Create Casadi function for computing the Jacobian F(x,u) = ∂f/∂x.

        IMPORTANT:
        F depends on both x and u, because the dynamics f(x,u) include u.
        Therefore F must be recomputed at every step with the current input u.
        """
        x_sym = ca.SX.sym('x', 4)
        u_sym = ca.SX.sym('u', 1)

        # Nonlinear dynamics
        x_next = rk4_step(x_sym, self.r0, self.alpha, self.m, self.J, u_sym, self.dt)

        # Jacobian wrt state x
        F_expr = ca.jacobian(x_next, x_sym)

        return ca.Function('F_ca', [x_sym, u_sym], [F_expr])


    def create_H_function(self):
        """
        Create Casadi function for computing the measurement Jacobian H(x) = ∂g/∂x.

        Measurement model g(x) returns:
        - z_pred = h - L + r0*theta + 0.5*alpha*theta^2
        - h_pred = h

        H does NOT depend on u, only on x.
        """
        x_sym = ca.SX.sym('x', 4)
        z_pred = g(x_sym, self.L, self.r0, self.alpha)
        H_expr = ca.jacobian(z_pred, x_sym)
        return ca.Function('H_ca', [x_sym], [H_expr])


    def predict(self, u):
        """
        EKF prediction step:
        - propagate state using nonlinear dynamics f(x,u)
        - propagate covariance using linearized dynamics F(x,u)

        x_k+1 = f(x_k, u_k)
        P_k+1 = F_k P_k F_k^T + Q
        """
       
        

        # Linearization at current state and input
        F = np.array(self.F_ca(self.x, u))
        # Nonlinear state propagation
      
        self.x = np.array(rk4_step(self.x, self.r0, self.alpha, self.m, self.J, u, self.dt)).flatten()
        # Covariance propagation
        self.P = F @ self.P @ F.T + self.Q


    def update(self, z_measurement, h_measurement):
        """
        EKF update step:
        - compute predicted measurement g(x)
        - compute innovation y = z_meas - z_pred
        - compute Kalman gain K
        - update state and covariance

        Measurements:
        z_meas – spiral vertical position
        h_meas – drone vertical position
        """
        # Predicted measurement
        
        pred = g(self.x, self.L, self.r0, self.alpha)
        z_pred = float(pred[0])
        h_pred = float(pred[1])

        # Innovation vector
        self.y = np.array([
            z_measurement - z_pred,
            h_measurement - h_pred
        ])

        # Measurement Jacobian
        H = np.array(self.H_ca(self.x))

        # Innovation covariance
        S = H @ self.P @ H.T + self.R

        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)

        # Impact detection and reset
       
        if impact(h_measurement, z_measurement ,self.L)  and self.timer > 10 and not self.start_flag:
            self.timer = 0
            self.reset()
            
            self.collision_event = True
           
        else:
            self.collision_event = False
        self.timer += 1
        self.start_flag = False
        # State update
        self.x = self.x + (K @ self.y)

        # Covariance update
        self.P = (self.I - K @ H) @ self.P


    def step(self, z_measurement, h_measurement, u):
        """
        One full EKF iteration:
        - prediction using input u
        - update using measurements z and h
        
        """
        
        self.predict(u)
        self.update(z_measurement, h_measurement)
        
        
        
       
        return self.x.copy()
    def plot_ekf_results_identification(self, z_meas, h_meas, h_ddot):
        """
        Visualize EKF predictions vs measurements.
        z: measured spiral position
        h_meas: measured drone height (same length as z)
        Red dotted vertical lines mark the time steps where the EKF
        detected an impact and applied the reset.
        """
        plt.rcParams.update({
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
        })
        # Cut region
        start = find_drop_region(z_meas)
        end = get_final_index(z_meas)

        z_meas = z_meas[start:end]
        h_meas = h_meas[start:end]
        h_ddot = h_ddot[start:end]

        # Initial state
        theta0 = compute_theta(z_meas[0], self.L, self.h, self.r0, self.alpha)
        theta_dot0 = 0
        h0 = h_meas[0]
        h_dot0 = 0.0

        self.x = np.array([theta0, theta_dot0, h0, h_dot0])

        # Reset impact-detection bookkeeping so repeated calls start clean
        self.timer = 0
        self.start_flag = True
        self.collision_event = False

        # Storage
        z_pred_list = []
        h_pred_list = []
        z_dot_pred_list = []
        z_meas_list = []
        h_meas_list = []
        collision_indices = []

        # EKF loop
        for k in range(len(z_meas)):
            x_est = self.step(z_meas[k], h_meas[k], h_ddot[k])

            # Record when the estimator triggered an impact reset
            if self.collision_event:
                collision_indices.append(k)
            
            # Predicted measurement (2D)
            pred_vec = np.array(g(x_est, self.L, self.r0, self.alpha)).flatten()
            z_pred = pred_vec[0]
            h_pred = pred_vec[1]

            # Predicted z_dot
            z_dot_pred = x_est[1] * radius(x_est[0], self.r0, self.alpha)

            # Store
            z_pred_list.append(z_pred)
            h_pred_list.append(h_pred)
            z_dot_pred_list.append(z_dot_pred)
            z_meas_list.append(z_meas[k])
            h_meas_list.append(h_meas[k])

        # Convert to arrays
        z_pred_list = np.array(z_pred_list)
        h_pred_list = np.array(h_pred_list)
        z_dot_pred_list = np.array(z_dot_pred_list)
        z_meas_list = np.array(z_meas_list)
        h_meas_list = np.array(h_meas_list)

        # Measured z velocity
        z_dot_meas = compute_derivative(z_meas_list)

        # Time axis
        t = np.arange(len(z_meas_list)) * self.dt
        t_collisions = t[collision_indices]
                # RMS error of the yoyo height estimate
        z_err = z_meas_list - z_pred_list
        rms_z = np.sqrt(np.mean(z_err**2))
        print(f"RMS yoyo height error: {rms_z * 1000:.2f} mm")
        # Plot
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        # --- Position plot ---
        ax[0].plot(t, z_meas_list, label="Measured z", color="blue")
        ax[0].plot(t, z_pred_list, label="EKF z_pred", color="red")
        ax[0].plot(t, h_meas_list, label="Measured h", color="green")
        ax[0].plot(t, h_pred_list, label="EKF h_pred", color="orange")
        ax[0].set_title("EKF – Yoyo Height Tracking")
        ax[0].set_ylabel("Position [m]")
        ax[0].grid(True)

        # --- Velocity plot ---
        ax[1].plot(t, z_dot_meas, label="Measured z_dot", color="purple")
        ax[1].plot(t, z_dot_pred_list, label="EKF z_dot_pred", color="black")
        ax[1].set_ylabel("Velocity [m/s]")
        ax[1].set_xlabel("Time [s]")
        ax[1].grid(True)

        # --- Detected impacts (red dotted vertical lines) ---
        for a in ax:
            for j, tc in enumerate(t_collisions):
                a.axvline(tc, color="red", linestyle=":", linewidth=1.5,
                          label="Detected impact" if j == 0 else None)

        ax[0].legend(loc="upper right")
        ax[1].legend(loc="upper right")

        plt.tight_layout()
        plt.show()
    def plot_ekf_states(self, z_meas, h_meas, h_ddot):
        """
        Plot EKF estimated states.

        State vector:
            x = [theta, theta_dot, h, h_dot]

        theta     : yoyo angular position [rad]
        theta_dot : yoyo angular velocity [rad/s]
        h         : drone height [m]
        h_dot     : drone vertical velocity [m/s]
        """
        
        # Cut region
        start = find_drop_region(z_meas)
        end = get_final_index(z_meas)

        z_meas = z_meas[start:end]
        h_meas = h_meas[start:end]
        h_ddot = h_ddot[start:end]

        # Initial state
        theta0 = compute_theta(
            z_meas[0],
            self.L,
            self.h,
            self.r0,
            self.alpha
        )

        theta_dot0 = 0.0
        h0 = h_meas[0]
        h_dot0 = 0.0

        self.x = np.array([
            theta0,
            theta_dot0,
            h0,
            h_dot0
        ])

        # Storage for EKF states
        theta_list = []
        theta_dot_list = []
        h_list = []
        h_dot_list = []

        # EKF loop
        for k in range(len(z_meas)):

            x_est = self.step(
                z_meas[k],
                h_meas[k],
                h_ddot[k]
            )

            # Store estimated states
            theta_list.append(x_est[0])
            theta_dot_list.append(x_est[1])
            h_list.append(x_est[2])
            h_dot_list.append(x_est[3])

        # Convert to numpy arrays
        theta_list = np.array(theta_list)
        theta_dot_list = np.array(theta_dot_list)
        h_list = np.array(h_list)
       
        # Time axis
        t = np.arange(len(theta_list)) * self.dt

        # Plot
        fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

        # --- Theta ---
        ax[0].plot(
            t,
            theta_list,
            label=r"$\theta$"
        )
        ax[0].set_ylabel(r"$\theta$ [rad]")
        ax[0].grid(True)
        ax[0].legend()

        # --- Theta dot ---
        ax[1].plot(
            t,
            theta_dot_list,
            label=r"$\dot{\theta}$"
        )
        ax[1].set_ylabel(r"$\dot{\theta}$ [rad/s]")
        ax[1].grid(True)
        ax[1].legend()

        # --- Height ---
        ax[2].plot(
            t,
            h_list,
            label="$h$"
        )
        ax[2].set_ylabel("$h$ [m]")
        ax[2].grid(True)
        ax[2].legend()

        # --- Height velocity ---
        ax[3].plot(
            t,
            h_dot_list,
            label=r"$\dot{h}$"
        )
        ax[3].set_ylabel(r"$\dot{h}$ [m/s]")
        ax[3].set_xlabel("Time [s]")
        ax[3].grid(True)
        ax[3].legend()
        plt.rcParams.update({
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
        })

        TEXTWIDTH_IN = 6.3  # set this to your \textwidth in inches (pt / 72.27)
        plt.tight_layout()
        plt.show()
    def plot_ekf_results_flight(self, z_meas, h_meas, h_ddot):
        """
        Visualize EKF flight results.
        Figure 1: Measured vs EKF-predicted height (h)
        Figure 2: Applied acceleration (h_ddot) as a separate plot
        The simulation stops at the first time step where the EKF
        prediction becomes NaN.
        """
        plt.rcParams.update({
            "font.size": 16,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
        })

        # Initial state
        theta0 = compute_theta(z_meas[0], self.L, self.h, self.r0, self.alpha)
        theta_dot0 = 0.0
        h0 = h_meas[0]
        h_dot0 = 0.0

        self.x = np.array([theta0, theta_dot0, h0, h_dot0])

        # Reset impact-detection bookkeeping so repeated calls start clean
        self.timer = 0
        self.start_flag = True
        self.collision_event = False

        # --- Storage arrays ---
        h_pred_list = []
        h_meas_list = []

        # --- EKF loop over the flight data, stop at the first NaN ---
        for k in range(len(h_meas)):
            x_est = self.step(z_meas[k], h_meas[k], h_ddot[k])

            # EKF-predicted measurement (z, h)
            pred_vec = np.array(g(x_est, self.L, self.r0, self.alpha)).flatten()
            h_pred = pred_vec[1]

            if np.isnan(h_pred):
                print(f"EKF prediction became NaN at step {k} "
                      f"(t = {k * self.dt:.3f} s), stopping.")
                break

            # Store results
            h_pred_list.append(h_pred)
            h_meas_list.append(h_meas[k])

        # --- Convert lists to numpy arrays ---
        h_pred_list = np.array(h_pred_list)
        h_meas_list = np.array(h_meas_list)
        n = len(h_pred_list)            # number of valid steps
        h_ddot_valid = np.asarray(h_ddot)[:n]

        # RMS error of the drone height estimate
        h_err = h_meas_list - h_pred_list
        rms_h = np.sqrt(np.mean(h_err**2))
        print(f"RMS drone height error: {rms_h * 1000:.2f} mm")

        # Time axis
        t = np.arange(n) * self.dt

        # ============================================================
        # FIGURE 1 — Height tracking (Measured vs EKF)
        # ============================================================
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        ax[0].plot(t, h_meas_list, label="Measured h", color="green")
        ax[0].plot(t, h_pred_list, label="EKF h_pred", color="orange")
        ax[0].set_ylabel("Height [m]")
        ax[0].set_title(f"EKF – Drone Height Tracking")
        ax[0].grid(True)
        ax[0].legend(loc="upper right")

        # ============================================================
        # FIGURE 2 — Acceleration (h_ddot)
        # ============================================================
        ax[1].plot(t, h_ddot_valid, label="Applied acceleration (h_ddot)", color="red")
        ax[1].set_xlabel("Time [s]")
        ax[1].set_ylabel("Acceleration [m/s²]")
        ax[1].set_title("Applied acceleration signal")
        ax[1].grid(True)
        ax[1].legend(loc="upper right")

        plt.tight_layout()
        plt.show()

