import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from identification.dynamics import *
from identification.preprocess_data import (
    extract_drop,
    split_into_arcs,
    smooth_derivative
)
from utils.parameters import r0,m,alpha,J,beta
from state_estimation.kalman_filter import EKF





# =========================
# 🔹 DATA FIT CHECKER
# =========================
def simulate_open_loop(x0, n_steps, L, h, alpha, m, J, r0, beta, dt):
    """
    Simulate theta dynamics from x0 for n_steps samples.

    A bounce is triggered by the model state itself (theta crossing 0, the
    bottom of the string), using the same bounce law as fit_parameters:
        theta_dot_after = -beta * theta_dot_before
    Returns z_model, z_dot_model and the sample indices of the bounces.
    """
    x = np.array(x0, dtype=float)

    z_model = []
    z_dot_model = []
    bounce_indices = []

    for k in range(n_steps):

        theta, theta_dot = x

        # Measurement prediction
        z_model.append(float(g_theta(x, L, h, r0, alpha)))
        z_dot_model.append(float(theta_dot * radius(theta, r0, alpha)))

        # State propagation
        if k < n_steps - 1:
            x_next = np.asarray(
                rk4_step_theta(x, r0, alpha, m, J, 0, dt), dtype=float
            ).flatten()

            # Bounce: reflect the overshoot and apply restitution
            if x_next[0] < 0 and x_next[1] < 0:
                x_next[0] = -beta * x_next[0]
                x_next[1] = -beta * x_next[1]
                bounce_indices.append(k + 1)

            x = x_next

    return np.array(z_model), np.array(z_dot_model), bounce_indices


def open_loop_validation(z_i, alpha, m, J, r0, beta, dt):
    """
    Simulate the model in open-loop and compare to measured z_i.

    The yoyo is held at rest until the release (extract_drop), then
    simulated from theta_0 = theta(z_release), theta_dot_0 = 0. Only this
    initial state comes from the data.
    """
    plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 16,   # plot title 12 pt
    "axes.labelsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
    })

    drop = extract_drop(z_i, dt)
    z, h, L = drop["z"], drop["h"], drop["L"]
    release_index = drop["release_index"]
    t = np.arange(len(z)) * dt

    print(f"Release at t = {t[release_index]:.3f} s")

    # ---------------------------
    # Initial state: released from rest
    # ---------------------------
    theta_0 = max(compute_theta(z[release_index], L, h, r0, alpha), 0.0)

    # ---------------------------
    # Simulation (held until release)
    # ---------------------------
    z_free, z_dot_free, bounce_free = simulate_open_loop(
        [theta_0, 0.0], len(z) - release_index, L, h, alpha, m, J, r0, beta, dt
    )
    z_model = np.concatenate([np.full(release_index, z_free[0]), z_free])
    z_dot_model = np.concatenate([np.zeros(release_index), z_dot_free])
    bounce_indices = [k + release_index for k in bounce_free]

    rms = np.sqrt(np.mean((z - z_model) ** 2))
    print(f"Open-loop RMS error: {rms * 1000:.1f} mm")

    # ---------------------------
    # Plot
    # ---------------------------
    measured_bounces = drop["bounces"]

    plt.figure()
    plt.plot(t, z, label="Measured z")
    plt.plot(t, z_model, "--", label="Model z")
    plt.axvline(t[release_index], color="gray", linestyle=":", label="Release")
    plt.plot(t[measured_bounces], z[measured_bounces], "ro", label="Measured bounces")
    plt.plot(t[bounce_indices], z_model[bounce_indices], "kx", label="Model bounces")
    plt.legend()
    plt.title(f"Model validation on trajectory 5 (RMS error: {rms * 1000:.1f} mm)")
    plt.xlabel("Time [s]")
    plt.ylabel("z [m]")
    plt.grid()
    plt.show()

    return z_model, z_dot_model


# =========================
# 🔹 PARAMETER FITTING
# =========================
def fit_parameters(Z_list, dt, sigma_z=0.005, sigma_v=0.05):
    """
    Fit model parameters alpha, J, beta to multiple measured signals.

    Multiple shooting per arc:
      - every arc between two bounces has its own state trajectory,
      - arc 0 starts at the release (extract_drop) from rest,
      - every later arc starts at the bottom (theta = 0) with free velocity,
      - arcs are linked only by the soft bounce law
            theta_dot_start(i) = -beta * theta_dot_end(i-1),
        so model errors do not propagate through the whole drop.

    sigma_z [m] and sigma_v [m/s] weight the position residuals and the
    bounce-law residuals in the cost.

    Returns optimized parameters.
    """

    opti = ca.Opti()

    # === Scaling (decision variables are O(1)) ===
    alpha_scale = 1e-5
    J_scale = 1e-4

    # === Global optimization variables ===
    alpha_s = opti.variable()
    opti.set_initial(alpha_s, alpha / alpha_scale)
    alpha_var = alpha_scale * alpha_s

    J_s = opti.variable()
    opti.set_initial(J_s, J / J_scale)
    J_var = J_scale * J_s

    beta_var = opti.variable()
    opti.set_initial(beta_var, beta)

    # Constants
    r0_var = r0
    m_var = m

    total_error = 0

    # === Loop over measurements ===
    for z in Z_list:

        # --- Preprocessing ---
        drop = extract_drop(z, dt)
        h, L = drop["h"], drop["L"]

        # Start at the release: before it the yoyo is still held
        z_flat = drop["z"][drop["release_index"]:]
        arcs = split_into_arcs(z_flat, h, L)

        # State scaling: theta spans roughly L / r0 radians
        theta_scale = L / r0
        x_scale = ca.DM([theta_scale, theta_scale])

        # --- Initial guess from data ---
        theta_guess = np.maximum(compute_theta(z_flat, L, h, r0, alpha), 0.0)
        theta_dot_guess = smooth_derivative(z_flat, dt) / radius(theta_guess, r0, alpha)
        theta_dot_end_prev = None

        # === Arcs ===
        for arc_index, (start, end) in enumerate(arcs):
            n_arc = end - start + 1

            x_s = opti.variable(2, n_arc)
            x = x_s * ca.repmat(x_scale, 1, n_arc)

            guess = np.vstack([
                theta_guess[start:end+1],
                theta_dot_guess[start:end+1]
            ])
            if arc_index == 0:
                guess[1, 0] = 0.0
            else:
                guess[0, 0] = 0.0
            opti.set_initial(x_s, guess / theta_scale)

            # --- Arc start ---
            if arc_index == 0:
                # Released from rest
                theta_0 = compute_theta(z_flat[0], L, h, r0_var, alpha_var)
                opti.subject_to(x[0, 0] == theta_0)
                opti.subject_to(x[1, 0] == 0)
            else:
                # Bounce happens at the bottom
                opti.subject_to(x[0, 0] == 0)

                # Soft bounce law, expressed as a z-velocity residual
                bounce_res = r0_var * (x[1, 0] + beta_var * theta_dot_end_prev)
                total_error += (bounce_res / sigma_v) ** 2

            # --- Measurement model + dynamics ---
            for k in range(n_arc):
                x_k = x[:, k]

                z_pred = g_theta(x_k, L, h, r0_var, alpha_var)
                total_error += ((z_flat[start + k] - z_pred) / sigma_z) ** 2

                if k < n_arc - 1:
                    x_next = rk4_step_theta(x_k, r0_var, alpha_var, m_var, J_var, 0, dt)
                    opti.subject_to(x_s[:, k + 1] == x_next / x_scale)

            theta_dot_end_prev = x[1, n_arc - 1]

    # === Objective ===
    opti.minimize(total_error)

    # === Constraints ===
    # Bounds on the scaled variables: IPOPT tolerances and bound relaxation
    # are absolute (~1e-8), which is ~1% of alpha in physical units.
    opti.subject_to(alpha_s >= 1e-6 / alpha_scale)
    opti.subject_to(1e-5 / J_scale <= J_s)
    opti.subject_to(J_s <= 0.01 / J_scale)

    opti.subject_to(0.6 <= beta_var)
    opti.subject_to(beta_var <= 1)

    # === Solver ===
    opti.solver("ipopt", {}, {"print_level": 5})

    try:
        sol = opti.solve()
    except RuntimeError:
        print("Debugging IPOPT solution...")
        print("alpha:", opti.debug.value(alpha_var))
        print("J:", opti.debug.value(J_var))
        print("beta:", opti.debug.value(beta_var))
        raise

    return (
        sol.value(alpha_var),
        m_var,
        sol.value(J_var),
        r0_var,
        sol.value(beta_var)
    )
