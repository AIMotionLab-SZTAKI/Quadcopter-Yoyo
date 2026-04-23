from .parameters import *                  # Import all physical and model parameters
import csv                                 # CSV file handling
import matplotlib.pyplot as plt            # Plotting and visualization
import casadi as ca                        # CasADi symbolic framework
from acados_template import AcadosOcpSolver, AcadosCasadiOcpSolver
import numpy as np
from typing import Union
from scipy.interpolate import CubicSpline

# --- Dynamics: RK4 integrator ---
def rk4_step(state, u, dt,J=J,alpha=alpha):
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


def robust_simulate_one(x0, U, dt_old, dt_new,J_sim=J,alpha_sim=alpha):

    if hasattr(x0, "full"):
        x0 = np.array(x0.full()).flatten()

    X = [x0.copy()]
    X_meas = []

    x = x0.copy()

    if dt_old > 1:
        dt = dt_new
    else:
        dt = dt_old

    for node_index in range(N):

        if node_index * dt > max_computing_time:
            dt = dt_new

        u = U[node_index]

        # --- tiszta dinamika ---
        x, _ = rk4_step(x, float(u), dt,J_sim,alpha_sim)
        x = np.array(x).flatten()

        # =========================
        # PROCESS NOISE
        # =========================
        process_noise = np.random.normal(process_mean, process_std, size=x.shape)
        x = x + process_noise

       


        X.append(x.copy())
        
   

      

    return np.array(X)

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




def build_time_grid(n_points, dt_opt_cat):

    dt_opt_cat = np.array(dt_opt_cat).flatten()

    t = [0.0]
    t_ends = []

    current_time = 0.0

    N = 101
    i_cycle = 0

    while len(t) < n_points:

        dt_new = dt_opt_cat[i_cycle]
        dt_old = dt_opt_cat[max(i_cycle - 1, 0)]

        for j in range(N):

            if (j * dt_old) < max_computing_time:
                dt_used = dt_old
            else:
                dt_used = dt_new

            current_time += dt_used
            t.append(current_time)

        t_ends.append(current_time)

        i_cycle += 1
        if i_cycle >= len(dt_opt_cat):
            i_cycle = len(dt_opt_cat) - 1

    return np.array(t_ends), np.array(t[:n_points])

# Visualization of ACADOS results
def visualize_results_acados(x_opt, u_opt, N, cycle_times, dt_opt_cat):
    t_ends,tgrid = build_time_grid(len(x_opt), dt_opt_cat)
    theta_opt     = x_opt[:, 0]
    theta_dot_opt = x_opt[:, 1]
    h_opt         = x_opt[:, 2]
    h_dot_opt     = x_opt[:, 3]

    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    fig.suptitle("Optimized Trajectories", fontsize=16)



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
        for t in t_ends:
            ax.axvline(t, color="red", linestyle="--", alpha=0.5)

    plt.savefig("acados_optimized_trajectories.svg", format="svg")
    plt.show()


def robust_visualize_results_acados(modelX_cat, simX_cat, simU_cat, dt_opt_cat):
    """
    Visualize ACADOS model vs robust simulation trajectories and control inputs.
    Plots yoyo height instead of drone height.
    """

    # --- Model time grid ---
    t_ends_model,tgrid_model = build_time_grid(len(modelX_cat), dt_opt_cat)
    t_ends_sim,tgrid_sim = build_time_grid(len(simX_cat), dt_opt_cat)
    # Extract model states
    theta_model     = modelX_cat[:, 0]
    theta_dot_model = modelX_cat[:, 1]
    h_model         = modelX_cat[:, 2]
    h_dot_model     = modelX_cat[:, 3]

    # Extract simulation states
    theta_sim     = simX_cat[:, 0]
    theta_dot_sim = simX_cat[:, 1]
    h_sim         = simX_cat[:, 2]
    h_dot_sim     = simX_cat[:, 3]

    # --- Compute yoyo height ---
    yoyo_model = yoyo_height(theta_model,h_model)
    yoyo_sim   =yoyo_height(theta_sim,h_sim)

    fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
    fig.suptitle("Robust MPC: Model vs Simulation", fontsize=16)

  

    # --- Angular dynamics ---
    axs[0].plot(tgrid_model, theta_model, '--', label="Model angle")
    axs[0].plot(tgrid_model, theta_dot_model, '--', label="Model angular velocity")
    axs[0].plot(tgrid_sim, theta_sim, '-', label="Simulated angle")
    axs[0].plot(tgrid_sim, theta_dot_sim, '-', label="Simulated angular velocity")
    axs[0].set_title("Yoyo angular dynamics")
    axs[0].legend()

    # --- Yoyo height dynamics ---
    axs[1].plot(tgrid_model, yoyo_model, '--', label="Model yoyo height")
    axs[1].plot(tgrid_sim, yoyo_sim, '-', label="Simulated yoyo height")
    axs[1].set_title("Yoyo height comparison")
    axs[1].legend()

    ''''
    axs[2].plot(tgrid_model, h_model, '--', label="Model drone height")
    axs[2].plot(tgrid_sim, h_sim, '-', label="Simulated drone height")
    axs[2].plot(tgrid_model, h_dot_model, '--', label="Model drone height")
    axs[2].plot(tgrid_sim, h_dot_sim, '-', label="Simulated drone height")
    axs[2].set_title("drone height comparison")
    axs[2].legend()
    '''
    # --- Control input ---
    axs[2].step(tgrid_sim[:len(simU_cat)], simU_cat, where="post", label="Control input")
    axs[2].set_title("Control input")
    axs[2].set_xlabel("Time [s]")
    axs[2].legend()

    # --- Draw MPC cycle boundaries ---
    for ax in axs:
        for t in t_ends_model:
            ax.axvline(t, color="red", linestyle="--", alpha=0.5)

    plt.savefig("robust_acados_comparison.svg", format="svg")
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


def interpolation(h_opt, h_dot_opt, h_ddot_opt, dt_opt, dt_old, dt_target=0.001):
    """
    Interpolate MPC trajectories using CubicSpline to a fixed simulation timestep (dt_target).
    Handles old dt_old segment separately for limited computation time.
    
    Args:
        h_opt, h_dot_opt, h_ddot_opt: arrays from OCP
        dt_opt: new optimal timestep
        dt_old: previous timestep
        dt_target: desired simulation timestep
        max_computing_time: threshold to switch from old dt to new dt

    Returns:
        [h_i, h_dot_i, h_ddot_i]: interpolated trajectories
    """
    # --- First iteration: very large dt_old, use dt_opt for entire traj ---
    if dt_old > 100:
        T = len(h_opt) * dt_opt
        time_pos = np.linspace(0, T, len(h_opt))
        time_ddot = np.linspace(0, T, len(h_ddot_opt))
        time_sample = np.arange(0, T + dt_target, dt_target)

        s_1 = CubicSpline(time_pos, h_opt, extrapolate=True)
        s_2 = CubicSpline(time_pos, h_dot_opt, extrapolate=True)
        s_3 = CubicSpline(time_ddot, h_ddot_opt, extrapolate=True)

        return [s_1(time_sample), s_2(time_sample), s_3(time_sample)]

    # --- Compute number of old steps ---
    N_old = int(np.floor(max_computing_time / dt_old))
    T_old = N_old * dt_old

    time_old = np.linspace(0, T_old, N_old)
    time_old_ddot = np.linspace(0, T_old, max(1, N_old-1))

    # Old segment splines
    s_1_old = CubicSpline(time_old, h_opt[:N_old], extrapolate=True)
    s_2_old = CubicSpline(time_old, h_dot_opt[:N_old], extrapolate=True)
    s_3_old = CubicSpline(time_old_ddot, h_ddot_opt[:len(time_old_ddot)], extrapolate=True)
    time_sample_old = np.arange(0, T_old, dt_target)

    # --- New segment ---
    N_new= N-N_old
    T_new = N_new * dt_opt

    time_new = np.linspace(0, T_new, N_new)
    time_new_ddot = np.linspace(0, T_new, max(1, N_new-1))
    s_1_new = CubicSpline(time_new, h_opt[-N_new:], extrapolate=True)
    s_2_new = CubicSpline(time_new, h_dot_opt[-N_new:], extrapolate=True)
    s_3_new = CubicSpline(time_new_ddot, h_ddot_opt[-len(time_new_ddot):], extrapolate=True)
    time_sample_new = np.arange(dt_target, T_new + dt_target, dt_target) 

    # Concatenate old + new
    h_i = np.concatenate([s_1_old(time_sample_old), s_1_new(time_sample_new)])
    h_dot_i = np.concatenate([s_2_old(time_sample_old), s_2_new(time_sample_new)])
    h_ddot_i = np.concatenate([s_3_old(time_sample_old), s_3_new(time_sample_new)])

    return [h_i, h_dot_i, h_ddot_i]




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
def get_hddot_opt_from_simU_and_simP(simU, simP, N, dt_old,dt_new):
    h_ddot_opt = np.zeros(N)
    if dt_old>1:
        dt=dt_new
    else:
        dt=dt_old
    for i in range(N):
        if dt *i < max_computing_time and dt !=dt_new:
            h_ddot_opt[i] = simP[i, 1]   
        else:
            h_ddot_opt[i] = simU[i,0]      # control-based acceleration

    h_ddot_opt.squeeze()
    return h_ddot_opt
def V(x):
    
    theta, theta_dot, h, h_dot = x
    z_dot = h_dot + (r0+alpha*theta) * theta_dot
    kinetic = 0.5 * J * theta_dot**2 + 0.5 * m * (z_dot**2 + (r0 + alpha*theta)**2 * theta_dot**2)
    potential = m * g * yoyo_height(theta,h)
    return kinetic,potential,kinetic+potential

def get_energies(x_opt):
    K = []
    P=[]
    L=[]
    for x in x_opt:
        
        k, p, l = V(x)
        K.append(k)
        P.append(p)
        L.append(l)
    plt.plot(K)
    plt.plot(P)
    plt.plot(L)
    plt.title("Energies over time")

    plt.ylabel("Energy (Joules)")
    plt.legend(["Kinetic Energy", "Potential Energy", "Total Energy"])
    plt.grid()
    plt.show()
    return np.array(K), np.array(P), np.array(L)
def plot_trajectory_experiments(B, E, Js, alphas):
    """
    B: list of lists (beta samples per run)
    E: list (error per run)
    Js: list (J per run)
    alphas: list (alpha per run)
    """

    # --- Flatten beta ---
    B_flat = np.concatenate(B)

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)

    # =========================
    # 1. Error per run
    # =========================
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(E, marker='o')
    ax1.set_title("Error per run")
    ax1.set_xlabel("Run index")
    ax1.set_ylabel("Error")
    ax1.grid()

    # =========================
    # 2. Beta distribution
    # =========================
    ax2 = plt.subplot(2, 2, 2)
    ax2.hist(B_flat, bins=30)
    ax2.axvline(stats["beta_avg"], color='red', linestyle='--', label=f"Beta avg: {stats["beta_avg"]:.4f}")
    ax2.set_title("Beta distribution")
    ax2.set_xlabel("beta")
    ax2.set_ylabel("count")
    ax2.grid()

    ax3 = plt.subplot(2, 2, 3)

    runs = np.arange(len(Js))

    ax3.plot(runs, Js, marker='o', label="J_k")
    ax3.axhline(J_mean, color='red', linestyle='--')
    ax3.set_xlabel("Run index")
    ax3.set_ylabel("Parameter value")
    ax3.set_title("J over runs")
    ax3.legend()
    ax3.grid()
    
    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(runs, alphas, marker='o', label="alpha_k")
    ax4.axhline(alpha_mean, color='red', linestyle='--')
    ax4.set_title("alpha over runs")
    ax4.set_xlabel("Run index")
    ax4.set_ylabel("Parameter value")
    ax4.legend()
    ax4.grid()

    plt.show()