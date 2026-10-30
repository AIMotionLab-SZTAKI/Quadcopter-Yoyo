from .parameters import *                  # Import all physical and model parameters
import csv                                 # CSV file handling
import matplotlib.pyplot as plt            # Plotting and visualization
import casadi as ca                        # CasADi symbolic framework
from acados_template import AcadosOcpSolver, AcadosCasadiOcpSolver
import numpy as np
from typing import Union
from scipy.interpolate import CubicSpline
from datetime import datetime
from utils.parameters import params
# --- Dynamics: RK4 integrator --- # Casadi compatible rk4 stepper function
def rk4_step_CasADi(state, u, dt,J=J,alpha=alpha):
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
        x, _ = rk4_step_CasADi(x, float(u), dt,J_sim,alpha_sim)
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




def ts():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def build_time_grid(n_points, dt_opt_cat):

    dt_opt_cat = np.array(dt_opt_cat).flatten()

    t = [0.0]
    t_ends = []

    current_time = 0.0

    N = 100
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
def visualize_results(x_opt, u_opt, Tf, dt_opt_cat, cyclenumber=None, mode="casadi",
                      filename=None):
    """
    Unified visualization for CasADi and acados results.
    Colors and axis layout match robust_visualize_results_acados.

    Parameters:
    - x_opt: state vector (CasADi: w_opt, acados: x_opt)
    - u_opt: control input (drone vertical acceleration)
    - Tf: final time
    - dt_opt_cat: time steps
    - cyclenumber: only needed for CasADi
    - mode: "casadi" or "acados"
    - filename: output file (default: "figures/<mode>_optimized_trajectories.pdf")
    """
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    })

    # --- Extract states ---
    if mode == "casadi":
        theta_opt, theta_dot_opt, h_opt, h_dot_opt, _, _ = disassemble(x_opt)
        t_ends, tgrid = build_time_grid(len(theta_opt), dt_opt_cat)
    elif mode == "acados":
        theta_opt     = x_opt[:, 0]
        theta_dot_opt = x_opt[:, 1]
        h_opt         = x_opt[:, 2]
        t_ends, tgrid = build_time_grid(len(x_opt), dt_opt_cat)
    else:
        raise ValueError("mode must be 'casadi' or 'acados'")

    tgrid = np.asarray(tgrid)
    u_opt = np.asarray(u_opt).flatten()
    t_u = tgrid[:len(u_opt)]           # inputs may have one sample fewer than states

    # Same colors as in robust_visualize_results_acados
    color_theta = "tab:blue"
    color_theta_dot = "tab:orange"

    fig, axs = plt.subplots(3, 1, figsize=(12, 6), sharex=True, constrained_layout=True)

    # --- Angular dynamics ---
    ax1 = axs[0]

    # Left y-axis: angular velocity
    ax1.plot(tgrid, theta_dot_opt, '-', color=color_theta_dot, label="Angular velocity")
    ax1.set_ylabel(r'$\dot{\theta}\,[\mathrm{rad/s}]$')

    # Right y-axis: angle
    ax2 = ax1.twinx()
    ax2.plot(tgrid, theta_opt, '-', color=color_theta, label="Angle")
    ax2.set_ylabel(r'$\theta\,[\mathrm{rad}]$')

    ax1.set_title("Yoyo angular dynamics")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="center left", bbox_to_anchor=(1.05, 1))

    # --- Yoyo height ---
    axs[1].plot(tgrid, yoyo_height(theta_opt, h_opt), '-', color="tab:blue",
                label="Yoyo height")
    axs[1].set_title("Yoyo height")
    axs[1].set_ylabel(r'$z\,[\mathrm{m}]$')
    axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    # --- Control input ---
    axs[2].step(t_u, u_opt, where="post", color="tab:blue", label="Control input")
    axs[2].set_title("Control input")
    axs[2].set_xlabel("Time [s]")
    axs[2].set_ylabel(r'$u\,[\mathrm{m/s^2}]$')
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    # --- MPC cycle boundaries ---
    for ax in axs:
        for t_end in t_ends:
            ax.axvline(t_end, color="red", linestyle="--", alpha=0.5)
            ax.grid(True, alpha=0.6)

    # --- Save ---
    if filename is None:
        filename = f"figures/{mode}_optimized_trajectories.pdf"
    plt.savefig(filename, bbox_inches="tight")
    plt.show()

def robust_visualize_results_acados(modelX_cat, simX_cat, simU_cat, dt_opt_cat,
                                    filename="figures/robust_acados_comparison.pdf"):
    plt.rcParams.update({
            "font.size": 14,
            "axes.titlesize": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        })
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

    fig, axs = plt.subplots(3, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    

  

   # --- Angular dynamics ---
    ax1 = axs[0]

    # Colors
    color_theta = "tab:blue"
    color_theta_dot = "tab:orange"

    # Left y-axis: angular velocity
    ax1.plot(tgrid_model, theta_dot_model, '--', color=color_theta_dot,
            label="Controller angular velocity")
    ax1.plot(tgrid_sim, theta_dot_sim, '-', color=color_theta_dot,
            label="Simulated angular velocity")
    ax1.set_ylabel(r'$\dot{\theta}\,[\mathrm{rad/s}]$')

    # Right y-axis: angle
    ax2 = ax1.twinx()
    ax2.plot(tgrid_model, theta_model, '--', color=color_theta,
            label="Controller angle")
    ax2.plot(tgrid_sim, theta_sim, '-', color=color_theta,
            label="Simulated angle")
    ax2.set_ylabel(r'$\theta\,[\mathrm{rad}]$')

    ax1.set_title("Yoyo angular dynamics")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
           loc="center left", bbox_to_anchor=(1.05, 1))

    # --- Yoyo height dynamics ---
    axs[1].plot(tgrid_model, yoyo_model, '--', label="Controller yoyo height")
    axs[1].plot(tgrid_sim, yoyo_sim, '-', label="Simulated yoyo height")
    axs[1].set_title("Yoyo height comparison")
    axs[1].set_ylabel(r'$z\,[\mathrm{m}]$')
    axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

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
    axs[2].set_ylabel(r'$u\,[\mathrm{m/s^2}]$')
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    # --- Draw MPC cycle boundaries ---
    for ax in axs:
        for t in t_ends_model:
            ax.axvline(t, color="red", linestyle="--", alpha=0.5)
            ax.grid(True, alpha=0.6)
    plt.savefig(filename, bbox_inches="tight")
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
def ocp_node_dts(N, dt_old, dt_new):
    """
    Length of each OCP shooting interval, same rule as the activation in
    Controller_Acados.create_model: node i still runs with the previous
    dt_old (and u_old) while (i + 0.05) * dt_old < max_computing_time.
    With dt_old = 1000 (first cycle) every node uses dt_new.
    """
    i = np.arange(N)
    old = (i + 0.05) * dt_old < max_computing_time
    return np.where(old, dt_old, dt_new), old

def get_hddot_opt_from_simU_and_simP(simU, simP, N, dt_old,dt_new):
    _, old = ocp_node_dts(N, dt_old, dt_new)
    # old nodes: previous control (parameter), others: control-based acceleration
    h_ddot_opt = np.where(old, simP[:N, 1], simU[:N, 0])
    return h_ddot_opt

def interpolation(h_opt, h_dot_opt, h_ddot_opt, dt_opt, dt_old, dt_target=0.001):
    """
    Sample the OCP trajectory on a fixed time grid (dt_target).
    Uses the OCP's own node times (old dt_old nodes, then dt_opt nodes) and
    its piecewise-constant acceleration, so h and h_dot are integrated
    exactly between the nodes, like the ERK integrator does.

    Args:
        h_opt, h_dot_opt: node states from the OCP (N+1 values)
        h_ddot_opt: acceleration applied on each interval (N values)
        dt_opt: new optimal timestep
        dt_old: previous timestep (1000 in the first cycle)
        dt_target: desired sampling timestep

    Returns:
        [h_i, h_dot_i, h_ddot_i]: sampled trajectories, sample k at k*dt_target
    """
    h_opt = np.asarray(h_opt, dtype=float).ravel()
    h_dot_opt = np.asarray(h_dot_opt, dtype=float).ravel()
    u = np.asarray(h_ddot_opt, dtype=float).ravel()
    n = len(u)

    dts, _ = ocp_node_dts(n, dt_old, dt_opt)
    t_nodes = np.concatenate([[0.0], np.cumsum(dts)])

    n_samples = int(np.floor(t_nodes[-1] / dt_target + 1e-9)) + 1
    t = np.arange(n_samples) * dt_target

    i = np.clip(np.searchsorted(t_nodes, t, side="right") - 1, 0, n - 1)
    tau = t - t_nodes[i]

    h_i = h_opt[i] + h_dot_opt[i] * tau + 0.5 * u[i] * tau**2
    h_dot_i = h_dot_opt[i] + u[i] * tau
    h_ddot_i = u[i]

    return [h_i, h_dot_i, h_ddot_i]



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
