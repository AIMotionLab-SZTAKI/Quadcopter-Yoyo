import numpy as np
from matplotlib import pyplot as plt
import casadi as ca
from utils.measurments_parameters import *
from identification.dynamics import *
from identification.preprocess_data import get_concave_regions,compute_derivative
from identification.model_fitting import compute_theta

class EKF:
    def __init__(self, r0, alpha, m, J, L, h, dt):
        # Modellparaméterek
        self.r0 = r0
        self.alpha = alpha
        self.m = m
        self.J = J
        self.L = L
        self.h = h
        self.dt = dt

        # CasADi funkciók
        self.F_ca = self.create_F_function()
        self.H_ca = self.create_H_function()

        # Állapot és kovariancia
        self.x = np.array([0.0, 100])  
        self.P = np.eye(2) * 0.1

        # Zajok (hangold a szenzorodhoz)
        self.Q = np.eye(2) * 1e-5      # process noise
        self.R = np.array([[1e-6]])    # measurement noise

        self.I = np.eye(2)

    def reset(self, theta0=0.0):
        beta=-0.85
        theta_dot0=self.x[1]*beta
        self.x = np.array([theta0, theta_dot0])
        self.P = np.eye(2) * 0.1
        
    # =====================
    # 🔹 CasADi Jacobianok
    # =====================
    def create_F_function(self):
        x_sym = ca.SX.sym('x', 2)
        x_next = rk4_step(x_sym, self.r0, self.alpha, self.m, self.J, self.dt)
        F_expr = ca.jacobian(x_next, x_sym)
        return ca.Function('F_ca', [x_sym], [F_expr])

    def create_H_function(self):
        x_sym = ca.SX.sym('x', 2)
        z_pred = g(x_sym, self.L, self.h, self.r0, self.alpha)
        H_expr = ca.jacobian(z_pred, x_sym)
        return ca.Function('H_ca', [x_sym], [H_expr])

    # =====================
    # 🔹 Predict lépés
    # =====================
    def predict(self):
        self.x = np.array(rk4_step(self.x, self.r0, self.alpha, self.m, self.J, self.dt)).flatten()
        F = np.array(self.F_ca(self.x))
        self.P = F @ self.P @ F.T + self.Q

    # =====================
    # 🔹 Update lépés
    # =====================
    def update(self, z_meas):
        z_pred = float(g(self.x, self.L, self.h, self.r0, self.alpha))
        y = np.array([z_meas - z_pred])
        H = np.array(self.H_ca(self.x))
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y).flatten()
        self.P = (self.I - K @ H) @ self.P


    def step(self,measurement):
        

       
        self.predict()
        self.update(measurement)
        return self.x.copy()
def plot_ekf_results(ekf, measurements):

    regions = get_concave_regions(measurements)

    z_pred_list = []
    z_dot_pred_list = []
    meas_list = []

    for region in regions:
        theta0 = compute_theta(region[0], ekf.L, ekf.h, ekf.r0, ekf.alpha)
        theta_dot0 = 150
        ekf.reset(theta0=theta0)
        for z_meas in region:
            # Step predikció az EKF-ben
            x_est = ekf.step(z_meas)

            # z és z_dot becslés az aktuális állapotból
            z_pred = g(x_est, ekf.L, ekf.h, ekf.r0, ekf.alpha)
            z_dot_pred = x_est[1] * radius(x_est[0], ekf.r0, ekf.alpha) # Plus hdot

            z_pred_list.append(float(z_pred))
            z_dot_pred_list.append(float(z_dot_pred))
            meas_list.append(float(z_meas))

    # Konvertáljuk numpy array-re
    z_pred_list = np.array(z_pred_list)
    z_dot_pred_list = np.array(z_dot_pred_list)
    z = np.array(meas_list)
   
    z_dot=compute_derivative(z)
    t = np.arange(len(meas_list))
    # Ábrázolás
    plt.figure(figsize=(12, 5))
    plt.plot(t, z, label="Measured z", color="blue", linewidth=1)
    plt.plot(t, z_dot, label="Measured z dot", color="orange", linewidth=1)
    plt.plot(t, z_pred_list, label="EKF z_pred", color="red", linewidth=1.5)
    plt.plot(t, z_dot_pred_list, label="EKF z_dot_pred", color="green", linestyle="--")

    plt.xlabel("Sample index")
    plt.ylabel("z / z_dot")
    plt.title("EKF Step-by-Step State Estimation by Region")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()