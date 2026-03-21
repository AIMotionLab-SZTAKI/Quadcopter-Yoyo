from .parameters import *                  # Import all physical and model parameters
import csv                                 # CSV file handling
from scipy.interpolate import interp1d     # Interpolation utilities
import matplotlib.pyplot as plt            # Plotting and visualization
import casadi as ca                        # CasADi symbolic framework
from acados_template import AcadosOcpSolver, AcadosCasadiOcpSolver
import numpy as np
from typing import Union

# --- Dynamics: RK4 integrator ---
def rk4_step(state, u, dt):
    # Unpack state vector
    theta     = state[0]   # angular position
    theta_dot = state[1]   # angular velocity
    h         = state[2]   # vertical position
    h_dot     = state[3]   # vertical velocity

    # Radius as a function of angle
    r = lambda xx: r0 + alpha * xx

    # Moment of inertia as a function of angle
    I = lambda xx: J + m * r(xx)**2

    # Angular acceleration dynamics
    dy_dt = lambda xx, yy: -m * r(xx) * (g + u) / I(xx)

    # --- RK4 for angular dynamics ---
    k1x = dt * theta_dot
    k1y = dt * dy_dt(theta, theta_dot)

    k2x = dt * (theta_dot + 0.5 * k1y)
    k2y = dt * dy_dt(theta + 0.5 * k1x, theta_dot + 0.5 * k1y)

    k3x = dt * (theta_dot + 0.5 * k2y)
    k3y = dt * dy_dt(theta + 0.5 * k2x, theta_dot + 0.5 * k2y)

    k4x = dt * (theta_dot + k3y)
    k4y = dy_dt(theta + k3x, theta_dot + k3y) * dt

    # Next angular state
    x_next = theta + (1/6) * (k1x + 2*k2x + 2*k3x + k4x)
    y_next = theta_dot + (1/6) * (k1y + 2*k2y + 2*k3y + k4y)

    # --- RK4 for vertical dynamics ---
    k1_h = dt * h_dot
    k1_hdot = dt * u

    k2_h = dt * (h_dot + 0.5*k1_hdot)
    k2_hdot = dt * u  # control input assumed constant

    k3_h = dt * (h_dot + 0.5*k2_hdot)
    k3_hdot = dt * u

    k4_h = dt * (h_dot + k3_hdot)
    k4_hdot = dt * u

    # Height update
    h_next = h + (1/6)*(k1_h + 2*k2_h + 2*k3_h + k4_h)
    h_dot_next = h_dot + (1/6)*(k1_hdot + 2*k2_hdot + 2*k3_hdot + k4_hdot)

    # Stage cost (quadratic control effort)
    L_step = (u)**2

    # Assemble next state vector
    state_next = ca.vertcat(x_next, y_next, h_next, h_dot_next)
    return state_next, L_step


# --- Open-loop simulation ---
def simulate(state_init, T, dt):
    states = []
    state_k = state_init

    # Store timestep and initial state
    states.append(np.array(dt).flatten())
    states.append(np.array(state_k).flatten())

    # Time integration loop
    for _ in range(int(T/dt)):
        state_k, _ = rk4_step(state_k, 0, dt)   # zero control input
        vec = ca.vertcat(state_k, 0)
        states.append(np.array(vec).flatten())

    # Concatenate all stored states
    states = np.concatenate(states)
    return states


# Yoyo vertical position as a function of angle and drone height
yoyo_height = lambda theta, h: h - L + r0*theta + (alpha/2)*theta**2


# Disassemble optimization vector into individual trajectories
def disassemble(opt):
    dt_opt = opt[0]                 # optimized timestep
    theta_opt = opt[1::5]           # angle trajectory
    theta_dot_opt = opt[2::5]       # angular velocity trajectory
    h_opt = opt[3::5]               # height trajectory
    h_dot_opt = opt[4::5]           # vertical velocity trajectory
    h_ddot_opt = opt[5::5]          # vertical acceleration trajectory
    
    return [theta_opt, theta_dot_opt, h_opt, h_dot_opt, h_ddot_opt, dt_opt]


# Compare simulations with two different timesteps
def simualtion_verdict(state_init, T, dt_1, dt_2):
    states_1 = simulate(state_init, T, dt_1)
    states_2 = simulate(state_init, T, dt_2)

    [theta_opt_1, _, _, _, _, _] = disassemble(states_1)
    [theta_opt_2, _, _, _, _, _] = disassemble(states_2)

    tgrid_1 = np.linspace(0, T, int(T/dt_1)+1)
    tgrid_2 = np.linspace(0, T, int(T/dt_2)+1)

    plt.figure()
    plt.plot(tgrid_1, theta_opt_1, '-', label=f"theta with dt_1={dt_1}")
    plt.plot(tgrid_2, theta_opt_2, '-', label=f"theta with dt_2={dt_2}")
    plt.grid()
    plt.legend()
    plt.show()


# Visualization of CasADi MPC results
def visualize_results_casadi(w_opt, N, cyclenumber, Tf, dt_opt_cat, u_opt):
    """
    Visualize MPC results with multiple dt_opt periods.
    """
    # Split optimization vector
    [theta_opt, theta_dot_opt, h_opt, h_dot_opt, h_ddot_opt, _] = disassemble(w_opt)

    # Global time grid
    tgrid = np.linspace(0, Tf, len(theta_opt))

    # Create 4 subplots with shared x-axis
    fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    fig.suptitle("Optimized Trajectories", fontsize=16)

    # Compute MPC cycle boundaries
    mpc_times = []
    cumulative_time = 0.0
    for dt in dt_opt_cat:
        cumulative_time += 100 * dt
        mpc_times.append(cumulative_time)

    # Angular dynamics
    axs[0].plot(tgrid, theta_opt, '--', label="Angle")
    axs[0].plot(tgrid, theta_dot_opt, '--', label="Angular velocity")
    axs[0].set_ylabel(r"$\theta$ [rad], $\dot{\theta}$ [rad/s]")
    axs[0].set_title("Yoyo angular dynamics")
    axs[0].legend()

    # Height trajectories
    axs[1].plot(tgrid, h_opt, '--', label="Drone height")
    axs[1].plot(tgrid, yoyo_height(theta_opt, h_opt), '--', label="Yoyo height")
    axs[1].set_ylabel(r"$h$ [m], $z$ [m]")
    axs[1].set_title("Yoyo height and drone height")
    axs[1].legend()

    # Vertical velocity
    axs[2].plot(tgrid, h_dot_opt, '--', label="Vertical velocity")
    axs[2].set_ylabel(r"$\dot{h}$ [m/s]")
    axs[2].set_title("Vertical velocity")
    axs[2].legend()

    # Control input
    axs[3].step(tgrid[:-cyclenumber], u_opt, where="post", label="Control input")
    axs[3].set_ylabel(r"$\ddot{h}$ [m/s$^2$]")
    axs[3].set_title("Control input")
    axs[3].set_xlabel("Time [s]")
    axs[3].legend()

    # Draw MPC cycle boundaries
    for ax in axs:
        for t in mpc_times:
            ax.axvline(t, color="red", linestyle="--", alpha=0.5)

    plt.savefig("casadi_optimized_trajectories.svg", format="svg")
    plt.show()


# Visualization of ACADOS results
def visualize_results_acados(x_opt, u_opt, N, cycle_times, Tf, dt_opt_cat):
    tgrid = np.linspace(0, Tf, len(x_opt))

    theta_opt     = x_opt[:, 0]
    theta_dot_opt = x_opt[:, 1]
    h_opt         = x_opt[:, 2]
    h_dot_opt     = x_opt[:, 3]

    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    fig.suptitle("Optimized Trajectories", fontsize=16)

    # MPC cycle boundaries
    mpc_times = []
    cumulative_time = 0.0
    for dt in dt_opt_cat.flatten():
        cumulative_time += 100 * dt
        mpc_times.append(cumulative_time)

    # Angular dynamics
    axs[0].plot(tgrid, theta_opt, '--', label="Angle")
    axs[0].plot(tgrid, theta_dot_opt, '--', label="Angular velocity")
    axs[0].set_title("Yoyo angular dynamics")
    axs[0].legend()

    # Height dynamics
    axs[1].plot(tgrid, h_opt, '--', label="Drone height")
    axs[1].plot(tgrid, yoyo_height(theta_opt, h_opt), '--', label="Yoyo height")
    axs[1].set_title("Yoyo height and drone height")
    axs[1].legend()

    # Control input
    axs[2].step(tgrid[:-cycle_times], u_opt, where="post", label="Control input")
    axs[2].set_title("Control input")
    axs[2].set_xlabel("Time [s]")
    axs[2].legend()

    # Draw MPC cycle boundaries
    for ax in axs:
        for t in mpc_times:
            ax.axvline(t, color="red", linestyle="--", alpha=0.5)

    plt.savefig("acados_optimized_trajectories.svg", format="svg")
    plt.show()


# Save optimized trajectories to CSV
def save_data(w_opt):
    h_opt = w_opt[2::5]
    h_dot_opt = w_opt[3::5]
    h_ddot_opt = w_opt[4::5]

    head = ["h_opt", "h_dot_opt", "h_ddot_opt"]
    csvdata = list(zip(h_opt, h_dot_opt, h_ddot_opt))

    with open('MPC_input.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(head)
        writer.writerows(csvdata)


# Interpolation of trajectories with changing timestep
def interpolation(h_opt, h_dot_opt, h_ddot_opt, dt_opt, dt_old, N):

    # --- First iteration: very large dt ---
    if dt_old > 100:
        T = len(h_opt) * dt_opt
        time = np.linspace(0, T, N+1)

        s_1 = interp1d(time, h_opt, kind='cubic')
        s_2 = interp1d(time, h_dot_opt, kind='cubic')
        s_3 = interp1d(np.linspace(0, T, N), h_ddot_opt, kind='cubic')

        time_sample = np.linspace(0, T, int(T/0.001))
        return [s_1(time_sample), s_2(time_sample), s_3(time_sample)]

    # --- Subsequent iterations ---
    T_old = 0.0
    N_old = 0
    while T_old < max_computing_time:
        T_old += dt_old
        N_old += 1

    time_old = np.linspace(0, T_old, N_old)

    # Interpolation of old segment
    s_1_old = interp1d(time_old, h_opt[:N_old], kind='linear')
    s_2_old = interp1d(time_old, h_dot_opt[:N_old], kind='linear')
    s_3_old = interp1d(time_old, h_ddot_opt[:N_old], kind='linear')

    time_sample_old = np.linspace(0, T_old, int(T_old/0.001))

    # Interpolation of new segment
    T_new = len(h_opt)*dt_opt - T_old
    N_new = N - N_old

    time_new_h = np.linspace(0, T_new, N_new+1)
    time_new_h_ddot = np.linspace(0, T_new, N_new)

    s_1_new = interp1d(time_new_h, h_opt[N_old:], kind='cubic')
    s_2_new = interp1d(time_new_h, h_dot_opt[N_old:], kind='cubic')
    s_3_new = interp1d(time_new_h_ddot, h_ddot_opt[N_old:], kind='cubic')

    time_sample_new = np.linspace(0, T_new, int(T_new/0.001))

    return [
        np.concatenate([s_1_old(time_sample_old), s_1_new(time_sample_new)]),
        np.concatenate([s_2_old(time_sample_old), s_2_new(time_sample_new)]),
        np.concatenate([s_3_old(time_sample_old), s_3_new(time_sample_new)]),
    ]


# Extract state, control and parameter trajectories from ACADOS solver
def get_x_u_traj(ocp_solver: Union[AcadosOcpSolver, AcadosCasadiOcpSolver], N_horizon: int):
    ocp = ocp_solver.acados_ocp if isinstance(ocp_solver, AcadosOcpSolver) else ocp_solver.ocp

    simX = np.zeros((N_horizon+1, ocp.dims.nx))
    simU = np.zeros((N_horizon, ocp.dims.nu))
    simP = np.zeros((N_horizon, ocp.dims.np))

    for i in range(N_horizon):
        simX[i, :] = ocp_solver.get(i, "x")
        simU[i, :] = ocp_solver.get(i, "u")
        simP[i, :] = ocp_solver.get(i, "p")

    simX[N_horizon, :] = ocp_solver.get(N_horizon, "x")
    return simX, simU, simP


# Construct vertical acceleration trajectory considering dead time
def get_hddot_opt_from_simU_and_simP(simU, simP, N, dead_time, dt_old):
    h_ddot_opt = np.zeros(N)
    print(simU.shape)
    for i in range(N):
        if dt_old * (i + 0.05) < dead_time:
            h_ddot_opt[i] = simP[i, 1]   # parameter-based acceleration
        else:
            h_ddot_opt[i] = simU[i]      # control-based acceleration

    h_ddot_opt.squeeze()
    return h_ddot_opt
def V(x):
    return 1/2 * params["J"] * (x[1])**2 + 1/2 * params["m"] * (x[3] + x[0]* (params["r0"] +  params["alpha"] * x[0]) )**2 +params["m"] * params["g"] * (params["r0"] * x[0] + params["alpha"]/2 * x[0]**2)