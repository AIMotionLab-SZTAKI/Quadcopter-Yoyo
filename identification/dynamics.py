from utils.measurments_parameters import grav,dt
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
def radius(theta, r0, alpha):
    return r0 + alpha * theta
def beta(Theta_neg,Theta_pos):
    betas=-1*np.array([Theta_pos]).flatten()/np.array([Theta_neg]).flatten()
    plt.plot(betas)
    plt.show()

def g(x, L, h, r0, alpha):
    theta = x[0]
    return h - L + r0 * theta + 0.5 * alpha * theta**2


def f(x, r0, alpha, m, J, u=0):
    theta = x[0]
    theta_dot = x[1]

    r = radius(theta, r0, alpha)
    I = J + m * r**2

    theta_ddot = -m * r * (grav + u) / I

    return ca.vertcat(theta_dot, theta_ddot)
def create_F_function(r0, alpha, m, J, u=0):
    x = ca.SX.sym('x', 2)
    x_dot = f(x, r0, alpha, m, J, u)
    F_expr = ca.jacobian(x_dot, x)
    return ca.Function('F_ca', [x], [F_expr]) 

def create_H_function(L, h, r0, alpha):
    x = ca.SX.sym('x', 2)
    x_dot = g(x, L, h, r0, alpha)
    H_expr = ca.jacobian(x_dot, x)
    return ca.Function('H_ca', [x], [H_expr])

def rk4_step(x, r0, alpha, m, J,u=0):
    k1 = f(x, r0, alpha, m, J,u)
    k2 = f(x + dt/2 * k1, r0, alpha, m, J,u)
    k3 = f(x + dt/2 * k2, r0, alpha, m, J,u)
    k4 = f(x + dt * k3, r0, alpha, m, J,u)

    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)