import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from identification.dynamics import *
from identification.preprocess_data import (
    get_concave_regions,
    compute_L,
    compute_h,
    get_collision_indices,
    compute_derivative,
    find_drop_region
)

from utils.measurments_parameters import dt, r0, alpha, m, J,grav


# =========================
# 🔹 MODEL FUNCTIONS
# =========================

def compute_theta(z, L, h, r0, alpha):
    return (-r0 + np.sqrt(r0**2 - 2 * alpha * (h - L - z))) / alpha


# =========================
# 🔹 SIMULATION
# =========================

def simulate_region(x0, steps, L, h, r0, alpha, m, J):
    x = np.array(x0)
    X, Z = [], []

    for _ in range(steps):
        X.append(np.array(x).flatten())
        Z.append(float(g(x, L, h, r0, alpha)))
        x = rk4_step(x, r0, alpha, m, J)

    return np.array(X), np.array(Z)


# =========================
# 🔹 VISUALIZATION
# =========================

def check_data_fitting(z, X, r0, alpha):
    plt.figure()

    collision_idx = get_collision_indices(z)
    z = z[collision_idx[0]:]

    L = compute_L(z)
    h = compute_h(z)
    z_dot = compute_derivative(z)

    z_model, z_dot_model = [], []

    for iter,val in enumerate(X):
        z_model.append(g(val, L, h, r0, alpha))
        z_dot_model.append(val[1] * radius(val[0], r0, alpha))

    z_model = np.concatenate(z_model)
    z_dot_model = np.concatenate(z_dot_model)

    end = len(z) - len(z_model)

    plt.plot(z[:-end], label="Measured z")
    plt.plot(z_model, label="Identified z")
    plt.plot(z_dot[:-end], label="Measured z_dot")
    plt.plot(z_dot_model, label="Identified z_dot")

    plt.legend()
    plt.title("Data Fit")
    plt.xlabel("Sample index")
    plt.ylabel("z / z_dot")
    plt.show()


# =========================
# 🔹 PARAMETER FITTING
# =========================

def fit_parameters(z_list):
    opti = ca.Opti()

    # Optimization variables
    alpha_var = opti.variable()
    J_var = opti.variable()
    r0_var = r0
    m_var = m

    total_error = 0
    X_all = []

    Theta_neg = []
    Theta_pos = []


    for z in z_list:
        L = compute_L(z)
        h = compute_h(z)

        concave_regions = get_concave_regions(z)
        X_regions = []

        for itr, region in enumerate(concave_regions):
            K = len(region)

            x = opti.variable(2, K)

            # Initial condition
            theta0 = compute_theta(region[0], L, h, r0_var, alpha_var)
            opti.subject_to(x[0, 0] == theta0)
            opti.set_initial(x[1, 0], 0)

            for k in range(K - 1):
                x_k = x[:, k]
                if itr!=0 and k==0:
                    Theta_pos.append(x[1,0])
                if itr!=len(concave_regions)-1 and k==0:
                    Theta_neg.append(x[1,-1])
                # Measurement error
                z_pred = g(x_k, L, h, r0_var, alpha_var)
                total_error += (region[k] - z_pred)**2

                # Dynamics constraint
                x_next = rk4_step(x_k, r0_var, alpha_var, m_var, J_var)
                opti.subject_to(x[:, k+1] == x_next)

            X_regions.append(x)

        X_all.append(X_regions)

    # Objective
    opti.minimize(total_error)

    # Initial guesses
    opti.set_initial(alpha_var, alpha)
    opti.set_initial(J_var, J)
    #opti.set_initial(r0_var, r0)
    #opti.set_initial(m_var, m)

    # Constraints
    opti.subject_to(alpha_var > 1e-6)

    #opti.subject_to(1e-6 < m_var)
    #opti.subject_to(m_var < 0.1)
    
    opti.subject_to(1e-6 < J_var)
    opti.subject_to(J_var<0.01)
    
    #opti.subject_to(0 < r0_var )
    #opti.subject_to(r0_var < 0.01)

    opti.solver("ipopt", {}, {"print_level": 5})

    try:
        sol = opti.solve()
    except RuntimeError:
        print("Debugging...")
        print("alpha:", opti.debug.value(alpha_var))
        print("J:", opti.debug.value(J_var))
        raise

    X_all = [[sol.value(xi) for xi in Xr] for Xr in X_all]
    Theta_neg=[sol.value(theta_neg) for theta_neg in Theta_neg]
    Theta_pos=[sol.value(theta_pos) for theta_pos in Theta_pos]
    


    return (
        sol.value(alpha_var),
        m_var,
        sol.value(J_var),
        r0_var,
        X_all,
        Theta_neg,
        Theta_pos
    )