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


def impact(h, z, L):
    """
    Check if a collision occurs.
    
    Collision happens if the distance from z to the top h exceeds L.
    """
    return (h - z) > L


def compute_theta(z, L, h, r0, alpha):
    """
    Compute theta from vertical position z using the quadratic model.
    
    Solves h - L + r0*theta + 0.5*alpha*theta^2 = z for theta.
    """
    return (-r0 + np.sqrt(r0**2 - 2 * alpha * (h - L - z))) / alpha


def beta_model(theta_dot, beta_m, beta_b):
    """
    Compute collision coefficient beta based on angular velocity.
    
    beta = beta_m * theta_dot^2 + beta_b
    """
    return theta_dot**2 * beta_m + beta_b 


# =========================
# 🔹 MEASUREMENT FUNCTION
# =========================

def g(x, L, h, r0, alpha):
    """
    Compute predicted measurement z from state x = [theta, theta_dot].
    
    z = h - L + r0*theta + 0.5*alpha*theta^2
    """
    theta = x[0]
    return h - L + r0 * theta + 0.5 * alpha * theta**2


# =========================
# 🔹 SYSTEM DYNAMICS
# =========================

def f(x, r0, alpha, m, J, u=0):
    """
    Continuous-time dynamics of the system.
    
    x = [theta, theta_dot]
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

def rk4_step(x, r0, alpha, m, J, u=0):
    """
    Single Runge-Kutta 4th order step for integrating dynamics.
    
    x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    k1 = f(x, r0, alpha, m, J, u)
    k2 = f(x + dt/2 * k1, r0, alpha, m, J, u)
    k3 = f(x + dt/2 * k2, r0, alpha, m, J, u)
    k4 = f(x + dt * k3, r0, alpha, m, J, u)

    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)