import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from identification.dynamics import *
from identification.preprocess_data import (
    compute_L,
    compute_h,
    get_collision_indices,
    compute_derivative,
    find_drop_region,
    average_z_dot,
    compute_theta_dot
)
from measurments_parameters import dt, r0, alpha, m, J, grav

# =========================
# 🔹 MODEL FUNCTIONS
# =========================
def compute_theta(z, L, h, r0, alpha):
    """Compute theta from z using the model."""
    return (-r0 + np.sqrt(r0**2 - 2 * alpha * (h - L - z))) / alpha





# =========================
# 🔹 UTILITY FUNCTION
# =========================
def get_final_index(z, level_diff_tol=0.3):
    """Return the last index in z where the amplitude is above a threshold."""
    collisions = get_collision_indices(z)
    for i in reversed(range(len(collisions) - 1)):
        segment = z[collisions[i]:collisions[i + 1]]
        if np.ptp(segment) > level_diff_tol:
            return collisions[i + 1] - 1
    return collisions[0]  # fallback


# =========================
# 🔹 DATA FIT CHECKER
# =========================
def check_data_fitting(z_i, alpha, m, J, r0, beta_m, beta_b):
    """Simulate the model and plot it against measured z."""
    
    # Preprocess
    drop_index = find_drop_region(z_i)
    final_index = get_final_index(z_i)
    

    z = z_i[drop_index:final_index]
    z_dot = compute_derivative(z)
    L = compute_L(z_i)
    h = compute_h(z_i)
    collision_indices = get_collision_indices(z)

    # Initial conditions
    theta_0 = compute_theta(z[0], L, h, r0, alpha)
    z_dot_0 = z_dot[0]
    theta_dot_0 = z_dot_0 / radius(compute_theta(z, L, h, r0, alpha), r0, alpha)[0]
    x = np.array([theta_0, theta_dot_0])

    # Simulation
    z_model, z_dot_model = [], []
    for k in range(len(z)):
        z_model.append(float(g(x, L, h, r0, alpha)))
        z_dot_model.append(float(x[1] * radius(x[0], r0, alpha)))
        
        if k < len(z) - 1:
            x_next = rk4_step(x, r0, alpha, m, J)
            if k in collision_indices:
                
                beta = beta_model(x_next[1], beta_m, beta_b)
                x_next[1] = -x_next[1] * beta

            x = np.array(x_next).flatten()

    # Plot
    plt.figure()
    plt.plot(z, label="Measured z")
    plt.plot(z_model, "--", label="Model z")
    plt.plot(z_dot, label="Measured z_dot")
    plt.plot(z_dot_model, "--", label="Model z_dot")
    plt.legend()
    plt.title("Data Fit Validation")
    plt.xlabel("Sample index")
    plt.ylabel("z / z_dot")
    plt.grid()
    plt.show()


# =========================
# 🔹 PARAMETER FITTING
# =========================
def fit_parameters(Z_list):
    """Fit model parameters alpha, J, and beta to a list of measured signals."""
    
    opti = ca.Opti()

    # Optimization variables
    alpha_var = opti.variable()
    J_var = opti.variable()
    beta_m = opti.variable()
    beta_b = opti.variable()
    r0_var = r0
    m_var = m

    total_error = 0

    for z in Z_list:
        # Preprocess
        drop_index = find_drop_region(z)
        final_index = get_final_index(z)
        z_flat = z[drop_index:final_index-1]
        L = compute_L(z)
        h = compute_h(z)
        collision_indices = get_collision_indices(z_flat)

      
        # Decision variable for states
        x = opti.variable(2, len(z_flat))
        beta = opti.variable(1, len(collision_indices))
        z_dot_0 = compute_derivative(z_flat)
        theta_dot_0 = z_dot_0[0] / radius(compute_theta(z_flat[0], L, h, r0_var, alpha_var), r0_var, alpha_var)[0]


        

        collision_counter=0
        for k, z_k in enumerate(z_flat):
            if k == 0:
                theta_0 = compute_theta(z_k, L, h, r0_var, alpha_var)
                opti.subject_to(x[0, k] == theta_0)
                opti.subject_to(x[1, k] == theta_dot_0)

            x_k = x[:, k]
            
          

            z_pred = g(x_k, L, h, r0_var, alpha_var)
            total_error += (z_k - z_pred) ** 2
            if k < len(z_flat) - 1:
                x_next = rk4_step(x_k, r0_var, alpha_var, m_var, J_var)
                if k in collision_indices:
                    # Use unique beta variable for this collision
                    beta_k = beta[:,collision_counter]

                    # Constrain it according to the linear model
                    opti.subject_to(beta_k == beta_model(x_next[1], beta_m, beta_b))
                    opti.subject_to(beta_k > 0.8)
                    opti.subject_to(beta_k < 1)

                    # Apply collision effect
                    x_next = ca.vertcat(x_next[0], -x_next[1] * beta_k)

                    collision_counter += 1
                opti.subject_to(x[:, k + 1] == x_next)

    # Objective
    opti.minimize(total_error)

    # Initial guesses
    opti.set_initial(alpha_var, alpha)
    opti.set_initial(J_var, J)

    # Constraints
    opti.subject_to(alpha_var > 1e-9)
    opti.subject_to(1e-6 < J_var)
    opti.subject_to(J_var < 0.01)
    opti.subject_to(beta_b > 0)
    opti.subject_to(beta_b < 1)
    opti.subject_to(beta_m < 0)
    opti.subject_to(beta_m > -1)

    # Solve
    opti.solver("ipopt", {}, {"print_level": 5})
    try:
        sol = opti.solve()
    except RuntimeError:
        print("Debugging...")
        print("alpha:", opti.debug.value(alpha_var))
        print("J:", opti.debug.value(J_var))
        print("betas:", opti.debug.value(beta))
        raise
  
    return (
        sol.value(alpha_var),
        m_var,
        sol.value(J_var),
        r0_var,
        sol.value(beta_m),
        sol.value(beta_b)
    )