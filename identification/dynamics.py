from utils.parameters import dt_optitrack as dt
from utils.parameters import grav
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt


# =========================
# 🔹 GEOMETRY AND COLLISION HELPERS
# =========================

def radius(theta, r0, alpha):
    """
    Compute effective radius given angle theta.
    
    r(theta) = r0 + alpha * theta
    """
    return r0 + alpha * theta


def impact(h_measurement, z_measurement, z_prev, z_dot_prev):
    """
    Check if a collision occurs.
    
    Collision happens if the distance from z to the top h exceeds L.
    """
    if z_prev is None:
        return False
    z_dot = (z_measurement - z_prev) / dt
    if z_dot is None or z_dot_prev is None or z_prev is None:
        return False
    return z_dot - z_dot_prev > 0.3


def compute_theta(z, L, h, r0, alpha):
    """
    Compute theta from vertical position z using the quadratic model.
    
    Solves h - L + r0*theta + 0.5*alpha*theta^2 = z for theta.
    """
    return (-r0 + np.sqrt(r0**2 - 2 * alpha * (h - L - z))) / alpha





# =========================
# 🔹 MEASUREMENT FUNCTION
# =========================

def g_theta(x, L,h , r0, alpha):
    theta = x[0]
    return (h - L + r0 * theta + 0.5 * alpha * theta**2)


def g(x, L, r0, alpha):
    """
    Compute predicted measurement z from state x = [theta, theta_dot ,h ,h_dot].
    
    z = h - L + r0*theta + 0.5*alpha*theta^2

    of course we can meassure the height of the drone as well as h
    """
    theta = x[0]
    h = x[2]
    return ca.vertcat(h - L + r0 * theta + 0.5 * alpha * theta**2, h)


# =========================
# 🔹 SYSTEM DYNAMICS
# =========================

def f(x, r0, alpha, m, J, u=0):
    """
    Continuous-time dynamics of the system.
    
    x = [theta, theta_dot ,h ,h_dot]
    theta_dot_dot = - m * r * (grav + u) / I
    I = J + m * r^2 (moment of inertia with added radius)
    """
    theta = x[0]
    theta_dot = x[1]
    h=x[2]
    h_dot=x[3]
    r = radius(theta, r0, alpha)
    I = J + m * r**2

    theta_ddot = -m * r * (grav + u) / I

    return ca.vertcat(theta_dot, theta_ddot, h_dot, u)


def f_theta(x, r0, alpha, m, J, u=0):
    """
    Continuous-time dynamics of the system.
    
    x = [theta, theta_dot ,h ,h_dot]
    theta_dot_dot = - m * r * (grav + u) / I
    I = J + m * r^2 (moment of inertia with added radius)
    """
    theta = x[0]
    theta_dot = x[1]
    r = radius(theta, r0, alpha)
    I = J + m * r**2

    theta_ddot = -m * r * (grav + u) / I

    return ca.vertcat(theta_dot, theta_ddot)
# =========================
# 🔹 NUMERICAL INTEGRATION
# =========================

def rk4_step(x, r0, alpha, m, J, u):
    """
    Single Runge-Kutta 4th order step for integrating dynamics.
    
    x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    k1 = f(x, r0, alpha, m, J, u)
    k2 = f(x + dt/2 * k1, r0, alpha, m, J, u)
    k3 = f(x + dt/2 * k2, r0, alpha, m, J, u)
    k4 = f(x + dt * k3, r0, alpha, m, J, u)

    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

def rk4_step_theta(x, r0, alpha, m, J, u):
    """
    Single Runge-Kutta 4th order step for integrating dynamics.
    
    x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    k1 = f_theta(x, r0, alpha, m, J, u)
    k2 = f_theta(x + dt/2 * k1, r0, alpha, m, J, u)
    k3 = f_theta(x + dt/2 * k2, r0, alpha, m, J, u)
    k4 = f_theta(x + dt * k3, r0, alpha, m, J, u)

    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)