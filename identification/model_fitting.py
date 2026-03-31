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
    get_final_index,
    compute_minimum_z
)
from utils.parameters import dt_optitrack as dt
from utils.parameters import r0,m,alpha,J
from state_estimation.kalman_filter import EKF


# =========================
# 🔹 SYSTEM VALIDATION
# =========================
def closed_loop_validation(z_i, alpha, m, J, r0, beta_m, beta_b):
    """
    Closed-loop validation with EKF synchronization markers and error plotting.
    """

    # === Preprocessing ===
    drop_index = find_drop_region(z_i)
    final_index = get_final_index(z_i)

    z = z_i[drop_index:final_index]
    z_dot = compute_derivative(z)

    L = compute_L(z_i)
    h = compute_h(z_i)

    # === EKF init ===
    filter = EKF(r0, alpha, m, J, L, h, dt, beta_m, beta_b)

    theta_0 = compute_theta(z[0], L, h, r0, alpha)
    theta_dot_0 = z_dot[0] / radius(theta_0, r0, alpha)

    filter.x = np.array([theta_0, theta_dot_0])
    x = np.array([theta_0, theta_dot_0])
    x_est = x.copy()  # 🔥 FIX: ne legyen undefined

    # === Storage ===
    z_model, z_dot_model = [], []
    err = []
    sync_indices = []  # 🔥 ide gyűjtjük a szinkron pontokat

    # Time axis
    t = np.arange(len(z)) * dt

    # === Simulation loop ===
    for k in range(len(z)):

        # --- EKF update ---
        x_est = filter.step(z[k])

        # --- Error (state vagy measurement error is lehet) ---
        z_pred_model = g(x, L, h, r0, alpha)
        z_pred_ekf = g(x_est, L, h, r0, alpha)
        err.append(np.abs(z_pred_model - z_pred_ekf))

        # --- Synchronization decision ---
        if np.abs(z_pred_model - z_pred_ekf) > 0.15 and x[0] < 10:
            x = x_est
            sync_indices.append(k) 
            

        # --- Propagation ---
        if k < len(z) - 1:
            x_next = rk4_step(x, r0, alpha, m, J)

        # --- Output ---
        z_pred = g(x, L, h, r0, alpha)
        z_dot_pred = x[1] * radius(x[0], r0, alpha)

        z_model.append(float(z_pred))
        z_dot_model.append(float(z_dot_pred))

        # --- State update ---
        x = np.array(x_next).flatten()

    # === Plot: position ===
    plt.figure()
    plt.plot(t, z, label="Measured z")
    plt.plot(t, z_model, "--", label="Model z")

    # 🔥 Synchronization markers
    plt.scatter(
        t[sync_indices],
        np.array(z_model)[sync_indices],
        marker="o",
        label="Sync (model → EKF)"
    )

    plt.legend()
    plt.title("Data Fit Validation")
    plt.xlabel("Time [s]")
    plt.ylabel("z")
    plt.grid()

    # === Plot: error ===
    plt.figure()
    plt.plot(t, err, label="|z_model - z_EKF|")

    plt.scatter(
        t[sync_indices],
        np.array(err)[sync_indices],
        marker="o",
        label="Sync points"
    )

    plt.title("Model vs EKF Error")
    plt.xlabel("Time [s]")
    plt.ylabel("Error")
    plt.legend()
    plt.grid()

    plt.show()

    return np.array(z_model), np.array(z_dot_model)


# =========================
# 🔹 DATA FIT CHECKER
# =========================
def open_loop_validation(z_i, alpha, m, J, r0, beta_m, beta_b):
    """
    Simulate the model in open-loop and compare to measured z_i.
    """
    
    # Preprocess drop region
    drop_index = find_drop_region(z_i)
    final_index = get_final_index(z_i)
    
    toggle = False
    z = z_i[drop_index:final_index]
    z_dot = compute_derivative(z)
    L = compute_L(z_i)
    h = compute_h(z_i)

    # Initialize state from first measurement
    theta_0 = compute_theta(z[0], L, h, r0, alpha)
    z_dot_0 = z_dot[0]
    theta_dot_0 = z_dot_0 / radius(compute_theta(z, L, h, r0, alpha), r0, alpha)[0]
    x = np.array([theta_0, theta_dot_0])

    # Storage for predictions
    z_model, z_dot_model = [], []

    for k in range(len(z)):
        # Store model predictions
        z_model.append(float(g(x, L, h, r0, alpha)))
        z_dot_model.append(float(x[1] * radius(x[0], r0, alpha)))
        
        # Advance state using RK4 if not at last sample
        if k < len(z) - 1:
            x_next = rk4_step(x, r0, alpha, m, J)
            
            # Handle collision logic
            if impact(h, z_model[k], L) and toggle:
                toggle = False
                beta = beta_model(x_next[1], beta_m, beta_b)
                x_next[1] = -x_next[1] * beta
            elif not impact(h, z_model[k], L):
                toggle = True
            
            x = np.array(x_next).flatten()

    # Plot measured vs model
    plt.figure()
    plt.plot(z, label="Measured z")
    plt.plot(z_model, "--", label="Model z")
    # Optional: velocities
    # plt.plot(z_dot, label="Measured z_dot")
    # plt.plot(z_dot_model, "--", label="Model z_dot")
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
    """
    Fit model parameters alpha, J, beta_m, beta_b to multiple measured signals.
    
    Returns optimized parameters.
    """
    
    opti = ca.Opti()

    # === Global optimization variables ===
    alpha_var = opti.variable()
    opti.set_initial(alpha_var, alpha)

    J_var = opti.variable()
    opti.set_initial(J_var, J)

    beta_m = opti.variable()
    opti.set_initial(beta_m, 0)

    beta_b = opti.variable()
    opti.set_initial(beta_b, 1)

    # Constants
    r0_var = r0
    m_var = m

    total_error = 0

    # === Loop over measurements ===
    for z in Z_list:

        # --- Preprocessing ---
        drop_index = find_drop_region(z)
        final_index = get_final_index(z)
        z_min = compute_minimum_z(z)

        z_flat = z[drop_index:final_index-1]

        L = compute_L(z)
        h = compute_h(z)

        theta_min = compute_theta(z_min, L, h, r0_var, alpha_var)
        collision_indices = get_collision_indices(z_flat)

        # --- State variables ---
        x = opti.variable(2, len(z_flat))

        theta_initial = compute_theta(z_flat, L, h, r0, alpha)
        theta_dot_initial = (
            average_z_dot(z_flat) /
            radius(compute_theta(z_flat, L, h, r0, alpha), r0, alpha)
        )

        opti.set_initial(x, np.array([theta_initial, theta_dot_initial]))

        # --- Collision parameters ---
        beta = opti.variable(1, len(collision_indices))
        opti.set_initial(beta, np.ones(len(collision_indices)) * 0.85)

        # --- Initial derivatives ---
        z_dot_0 = average_z_dot(z_flat)
        theta_dot_0 = (
            z_dot_0[0] /
            radius(
                compute_theta(z_flat[0], L, h, r0_var, alpha_var),
                r0_var, alpha_var
            )[0]
        )

        collision_counter = 0

        # Constraint: theta above minimum
        opti.subject_to(x[0, :] > theta_min)

        # === Time stepping ===
        for k, z_k in enumerate(z_flat):

            # --- Initial state constraint ---
            if k == 0:
                theta_0 = compute_theta(z_k, L, h, r0_var, alpha_var)

                opti.subject_to(x[0, k] == theta_0)
                opti.subject_to(x[1, k] == theta_dot_0)

            x_k = x[:, k]

            # --- Measurement model ---
            z_pred = g(x_k, L, h, r0_var, alpha_var)
            total_error += (z_k - z_pred) ** 2

            # --- Dynamics ---
            if k < len(z_flat) - 1:
                x_next = rk4_step(x_k, r0_var, alpha_var, m_var, J_var)

                # --- Collision handling ---
                if k in collision_indices:
                    beta_k = beta[:, collision_counter]

                    opti.subject_to(
                        beta_k == beta_model(x_next[1], beta_m, beta_b)
                    )
                    opti.subject_to(beta_k > 0.75)
                    opti.subject_to(beta_k < 1)

                    x_next = ca.vertcat(x_next[0], -x_next[1] * beta_k)
                    collision_counter += 1

                # --- State continuity ---
                opti.subject_to(x[:, k + 1] == x_next)

    # === Objective ===
    opti.minimize(total_error)

    # === Constraints ===
    opti.subject_to(alpha_var > 1e-9)
    opti.subject_to(1e-6 < J_var)
    opti.subject_to(J_var < 0.01)

    opti.subject_to(beta_b>0)

    # === Solver ===
    opti.solver("ipopt", {}, {"print_level": 5})

    try:
        sol = opti.solve()
    except RuntimeError:
        print("Debugging IPOPT solution...")
        print("alpha:", opti.debug.value(alpha_var))
        print("J:", opti.debug.value(J_var))
        print("betas:", opti.debug.value(beta))
        raise

    # === Plot ===
    plt.plot(sol.value(x[0, :]))
    plt.plot(sol.value(x[1, :]))
    plt.show()

    return (
        sol.value(alpha_var),
        m_var,
        sol.value(J_var),
        r0_var,
        sol.value(beta_m),
        sol.value(beta_b),
    )