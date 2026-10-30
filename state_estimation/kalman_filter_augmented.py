import numpy as np
import casadi as ca
from identification.dynamics import g
from state_estimation.kalman_filter import EKF

# Same drone response as trajectory_optimization/controller_Acados_Augmented.py:
#   h_ddot = d + K * u_f + Kp * (h_sp - h) + Kd * (h_dot_sp - h_dot)
DRONE_IDENTIFIED = {"K": 0.85, "tau": 0.04, "Kp": 10.5, "Kd": 2.8, "d": -0.65}
# Drone follows u exactly and d is frozen at 0 -> identical to EKF
DRONE_NEUTRAL = {"K": 1.0, "tau": 0.0, "Kp": 0.0, "Kd": 0.0, "d": 0.0}


class EKF_Augmented(EKF):
    """
    EKF with the identified drone response and an acceleration bias state:
    x = [theta, theta_dot, h, h_dot, d]

    d is a random walk (process noise q_d), it learns the slowly varying
    acceleration the drone misses (uncompensated yoyo weight). The impact
    detection / reset and the measurement model are inherited from EKF.
    """

    def __init__(self, r0, alpha, m, J, L, dt, beta, x0,
                 drone=DRONE_IDENTIFIED, q_d=2.5e-3, p_d0=1e-1):
        self.drone = dict(drone)
        self.u_f = 0.0                   # low-pass filtered command
        super().__init__(r0, alpha, m, J, L, dt, beta, x0)

        x0 = np.asarray(x0, dtype=float).flatten()
        d0 = x0[4] if len(x0) == 5 else self.drone["d"]
        self.x = np.append(x0[:4], d0)

        # Extend the EKF matrices with the bias state
        self.P = np.diag(np.append(np.diag(self.P), p_d0))
        self.Q = np.diag(np.append(np.diag(self.Q), q_d))
        self.I = np.eye(5)

    # ------------------------------------------------------------------
    def f(self, x, w):
        """Continuous dynamics, w = [a_cmd, h_sp, h_dot_sp] held over the step."""
        theta, theta_dot, h, h_dot, d = (x[i] for i in range(5))
        a_cmd, h_sp, h_dot_sp = w[0], w[1], w[2]
        dr = self.drone
        h_ddot = d + dr["K"] * a_cmd + dr["Kp"] * (h_sp - h) + dr["Kd"] * (h_dot_sp - h_dot)
        r = self.r0 + self.alpha * theta
        theta_ddot = -self.m * r * (9.81 + h_ddot) / (self.J + self.m * r**2)
        return ca.vertcat(theta_dot, theta_ddot, h_dot, h_ddot, 0)

    def rk4(self, x, w):
        dt = self.dt
        k1 = self.f(x, w)
        k2 = self.f(x + dt/2 * k1, w)
        k3 = self.f(x + dt/2 * k2, w)
        k4 = self.f(x + dt * k3, w)
        return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    def create_F_function(self):
        x_sym = ca.SX.sym('x', 5)
        w_sym = ca.SX.sym('w', 3)
        x_next = self.rk4(x_sym, w_sym)
        self.f_ca = ca.Function('f_ca', [x_sym, w_sym], [x_next])
        return ca.Function('F_ca', [x_sym, w_sym], [ca.jacobian(x_next, x_sym)])

    def create_H_function(self):
        x_sym = ca.SX.sym('x', 5)
        z_pred = g(x_sym, self.L, self.r0, self.alpha)
        return ca.Function('H_ca', [x_sym], [ca.jacobian(z_pred, x_sym)])

    # ------------------------------------------------------------------
    def predict(self, u, h_sp=None, h_dot_sp=None):
        """
        u: commanded h_ddot, h_sp / h_dot_sp: streamed setpoints. Without
        setpoints the drone is assumed to be on its reference (no feedback).
        """
        tau = self.drone["tau"]
        if tau > 0:
            self.u_f += (1 - np.exp(-self.dt / tau)) * (float(u) - self.u_f)
        else:
            self.u_f = float(u)
        if h_sp is None:
            h_sp, h_dot_sp = self.x[2], self.x[3]
        w = np.array([self.u_f, float(h_sp), float(h_dot_sp)])

        F = np.array(self.F_ca(self.x, w))
        self.x = np.array(self.f_ca(self.x, w)).flatten()
        self.P = F @ self.P @ F.T + self.Q

    def step(self, z_measurement, h_measurement, u, h_sp=None, h_dot_sp=None):
        self.predict(u, h_sp, h_dot_sp)
        self.update(z_measurement, h_measurement)
        return self.x.copy()
