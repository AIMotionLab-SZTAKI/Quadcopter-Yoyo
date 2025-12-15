from .parameters import *
import csv
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import casadi as ca
from acados_template import AcadosOcpSolver,AcadosCasadiOcpSolver
import numpy as np
from typing import Union
# --- Dinamika: RK4 integrátor ---
def rk4_step(state, u,dt):
    theta     = state[0]
    theta_dot = state[1]
    h         = state[2]
    h_dot     = state[3]
    r = lambda xx: r0 + alpha * xx
    I = lambda xx: J + m * r(xx)**2
    dy_dt = lambda xx, yy: -m * r(xx) * (g + u) / I(xx)

    k1x = dt * theta_dot
    k1y = dt * dy_dt(theta, theta_dot)

    k2x = dt * (theta_dot + 0.5 * k1y)
    k2y = dt * dy_dt(theta + 0.5 * k1x, theta_dot + 0.5 * k1y)

    k3x = dt * (theta_dot + 0.5 * k2y)
    k3y = dt * dy_dt(theta + 0.5 * k2x, theta_dot + 0.5 * k2y)

    k4x = dt * (theta_dot + k3y)
    k4y = dy_dt(theta + k3x, theta_dot + k3y) * dt

    x_next = theta + (1/6) * (k1x + 2*k2x + 2*k3x + k4x)
    y_next = theta_dot + (1/6) * (k1y + 2*k2y + 2*k3y + k4y)




    k1_h = dt * h_dot
    k1_hdot = dt * u

    k2_h = dt * (h_dot + 0.5*k1_hdot)
    k2_hdot = dt * u  # u konstans

    k3_h = dt * (h_dot + 0.5*k2_hdot)
    k3_hdot = dt * u

    k4_h = dt * (h_dot + k3_hdot)
    k4_hdot = dt * u
    # Magasság update
    h_next = h + (1/6)*(k1_h + 2*k2_h + 2*k3_h + k4_h)
    h_dot_next = h_dot + (1/6)*(k1_hdot + 2*k2_hdot + 2*k3_hdot + k4_hdot)

    L_step = (u)**2
    state_next=state_next = ca.vertcat(x_next, y_next, h_next, h_dot_next)
    return state_next, L_step




def simulate(state_init, T, dt):
    states = []
    state_k = state_init
    states.append(np.array(dt).flatten()) 
    states.append(np.array(state_k).flatten())

    for _ in range(int(T/dt)):
        state_k, _ = rk4_step(state_k, 0, dt)
        vec = ca.vertcat( state_k,0,)
        states.append(np.array(vec).flatten())
    states=np.concatenate(states)
    return states

yoyo_height = lambda theta, h: h - L + r0*theta + (alpha/2)*theta**2
def disassemble(opt):
    dt_opt=opt[0]
    theta_opt = opt[1::5]
    theta_dot_opt = opt[2::5]
    h_opt = opt[3::5]
    h_dot_opt = opt[4::5]
    h_ddot_opt = opt[5::5]
    
    return [theta_opt,theta_dot_opt,h_opt,h_dot_opt,h_ddot_opt,dt_opt]
def simualtion_verdict(state_init, T, dt_1,dt_2):

    states_1=simulate(state_init,T,dt_1)
    states_2=simulate(state_init,T,dt_2)
   
    [theta_opt_1,theta_dot_opt_1,h_opt_1,h_dot_opt_1,h_ddot_opt_1,dt_opt_1]=disassemble(states_1)
    [theta_opt_2,theta_dot_opt_2,h_opt_2,h_dot_opt_2,h_ddot_opt_2,dt_opt_2]=disassemble(states_2)
    tgrid_1 =np.linspace(0,T,int(T/dt_1)+1)
    
    tgrid_2 =np.linspace(0,T,int(T/dt_2)+1)
    plt.figure()
    plt.plot(tgrid_1, theta_opt_1, '-', label="theta with dt_1={}".format(dt_1))
    plt.plot(tgrid_2, theta_opt_2, '-', label="theta with dt_2={}".format(dt_2))

    plt.grid()
    plt.legend()
    plt.show()




def visualize_results_casadi(w_opt, N, cyclenumber, Tf, dt_opt_cat, u_opt):
    """
    Visualize MPC results with multiple dt_opt periods.

    Args:
        w_opt: concatenated optimization vector from all cycles
        N: number of steps per cycle
        cyclenumber: total number of cycles
        Tf: total time
        dt_opt_cat: array of dt_opt values per cycle (1D)
        u_opt: concatenated control inputs
    """
    # Feldarabolás
    [theta_opt, theta_dot_opt, h_opt, h_dot_opt, h_ddot_opt, _] = disassemble(w_opt)

    tgrid = np.linspace(0, Tf, len(theta_opt))

    # --- 4 subplot, közös x tengely ---
    fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    fig.suptitle("Optimized Trajectories", fontsize=16)

    # --- MPC ciklushatárok (függőleges vonalak) ---
    mpc_times = []
    cumulative_time = 0.0
    for dt in dt_opt_cat:
        cumulative_time += 100 * dt
        mpc_times.append(cumulative_time)

    # --- 1. subplot ---
    axs[0].plot(tgrid, theta_opt, '--', label="Angle")
    axs[0].plot(tgrid, theta_dot_opt, '--', label="Angular velocity")
    axs[0].set_ylabel(r"$\theta$ [rad],  $\dot{\theta}$ [rad/s]")
    axs[0].set_title("Yoyo angular dynamics")
    axs[0].legend(loc="upper left", fontsize=8, framealpha=0.6)

    # --- 2. subplot ---
    axs[1].plot(tgrid, h_opt, '--', label="Drone height")
    axs[1].plot(tgrid, yoyo_height(theta_opt, h_opt), '--', label="Yoyo height")
    axs[1].set_ylabel(r"$h$ [m], $z$ [m]")
    axs[1].set_title("Yoyo height and drone height")
    axs[1].legend(loc="upper left", fontsize=8, framealpha=0.6)

    # --- 3. subplot ---
    axs[2].plot(tgrid, h_dot_opt, '--', label="Vertical velocity")
    axs[2].set_ylabel(r"$\dot{h}$ [m/s]")
    axs[2].set_title("Vertical velocity")
    axs[2].legend(loc="upper left", fontsize=8, framealpha=0.6)

    # --- 4. subplot ---
    axs[3].step(tgrid[:-cyclenumber], u_opt, where="post", label="Control input")
    axs[3].set_ylabel(r"$\ddot{h}$ [m/s^2]")
    axs[3].set_title("Control input")
    axs[3].legend(loc="upper left", fontsize=8, framealpha=0.6)
    axs[3].set_xlabel("Time [s]")

    # --- MPC ciklushatárok berajzolása ---
    for ax in axs:
        for t in mpc_times:
            ax.axvline(
                t,
                color="red",
                linestyle="--",
                linewidth=1.0,
                alpha=0.5  # halvány piros
            )

    # --- Save ---
    plt.savefig("casadi_optimized_trajectories.svg", format="svg")
    plt.show()






def visualize_results_acados(x_opt, u_opt, N, cycle_times, Tf, dt_opt_cat):

   
    tgrid = np.linspace(0, Tf, len(x_opt))  

    theta_opt      = x_opt[:, 0]
    theta_dot_opt  = x_opt[:, 1]
    h_opt          = x_opt[:, 2]
    h_dot_opt      = x_opt[:, 3]

    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    fig.suptitle("Optimized Trajectories", fontsize=16)
    mpc_times = []
    cumulative_time = 0.0
    for dt in dt_opt_cat.flatten():  # flatten vagy dt.item()
        cumulative_time += 100 * dt   # N=100 példa
        mpc_times.append(cumulative_time)

    # --- 1. subplot: yoyo angular dynamics ---
    axs[0].plot(tgrid, theta_opt, '--', label="Angle")
    axs[0].plot(tgrid, theta_dot_opt, '--', label="Angular velocity")
    axs[0].set_ylabel(r"$\theta$ [rad],  $\dot{\theta}$ [rad/s]")
    axs[0].set_title("Yoyo angular dynamics")
    axs[0].legend(loc="upper left", fontsize=8, framealpha=0.6)

    # --- 2. subplot: yoyo height and drone height ---
    axs[1].plot(tgrid, h_opt, '--', label="Drone height")
    axs[1].plot(tgrid, yoyo_height(theta_opt, h_opt), '--', label="Yoyo height")
    axs[1].set_ylabel(r"$h$ [m], $z$ [m]")
    axs[1].set_title("Yoyo height and drone height")
    axs[1].legend(loc="upper left", fontsize=8, framealpha=0.6)

    # --- 3. subplot: control input ---
    axs[2].step(tgrid[:-cycle_times], u_opt, where="post", label="Control input")
    axs[2].set_ylabel(r"$\ddot{h}$ [m/s$^2$],  $u$ [m/s$^2$]")
    axs[2].set_title("Control input")
    axs[2].legend(loc="upper left", fontsize=8, framealpha=0.6)
    axs[2].set_xlabel("Time [s]")

    # --- Függőleges vonalak az N-es ciklusoknál ---
    for ax in axs:
        for t in mpc_times:
            ax.axvline(
                t,
                color="red",
                linestyle="--",
                linewidth=1.0,
                alpha=0.5
            )

    # --- Save as SVG ---
    plt.savefig("acados_optimized_trajectories.svg", format="svg")
    plt.show()







def save_data(w_opt):
    h_opt = w_opt[2::5]
    h_dot_opt = w_opt[3::5]
    h_ddot_opt = w_opt[4::5]
    csvdata=[]
    head = ["h_opt", "h_dot_opt", "h_ddot_opt"]

    csvdata = list(zip(h_opt, h_dot_opt, h_ddot_opt))

    with open('MPC_input.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(head)      
        writer.writerows(csvdata)  
def interpolation(h_opt, h_dot_opt, h_ddot_opt, dt_opt, dt_old, N):

    # ======== 1) Első iteráció, nagy dt_old ========
    if dt_old > 100:
        
        T = len(h_opt) * dt_opt
        
        time = np.linspace(0, T, N+1)

        s_1 = interp1d(time, h_opt, kind='cubic')
        s_2 = interp1d(time, h_dot_opt, kind='cubic')
        s_3 = interp1d(np.linspace(0, T, N), h_ddot_opt, kind='cubic')

        time_sample = np.linspace(0, T, int(T/0.001))

        return [
            s_1(time_sample),
            s_2(time_sample),
            s_3(time_sample),
        ]


    # ======== 2) Második és további iterációk ========
    # régi dt szerinti hossz meghatározása
    T_old = 0.0
    N_old = 0
    while T_old < max_computing_time:
        T_old += dt_old
        N_old += 1

    # time régi dt-hez
    time_old = np.linspace(0, T_old, N_old)

    # Interpoláció régi részre
    s_1_old = interp1d(time_old, h_opt[:N_old],  kind='linear')
    s_2_old = interp1d(time_old, h_dot_opt[:N_old], kind='linear')
    s_3_old = interp1d(time_old, h_ddot_opt[:N_old], kind='linear')

    time_sample_old = np.linspace(0, T_old, int(T_old/0.001))

    h_opt_interp_old   = s_1_old(time_sample_old)
    h_dot_interp_old   = s_2_old(time_sample_old)
    h_ddot_interp_old  = s_3_old(time_sample_old)

    # ===== 3) új dt szerinti rész interpoláció =====
    T_new = len(h_opt)*dt_opt - T_old
    N_new = N - N_old

    time_new_h      = np.linspace(0, T_new, N_new+1)
    time_new_h_ddot = np.linspace(0, T_new, N_new)

    s_1_new = interp1d(time_new_h,      h_opt[N_old:],      kind='cubic')
    s_2_new = interp1d(time_new_h,      h_dot_opt[N_old:],  kind='cubic')
    s_3_new = interp1d(time_new_h_ddot, h_ddot_opt[N_old:], kind='cubic')

    time_sample_new = np.linspace(0, T_new, int(T_new/0.001))

    h_opt_interp_new   = s_1_new(time_sample_new)
    h_dot_interp_new   = s_2_new(time_sample_new)
    h_ddot_interp_new  = s_3_new(time_sample_new)

    # ===== 4) végeredmény összefűzése =====
    return [
        np.concatenate([h_opt_interp_old,  h_opt_interp_new]),
        np.concatenate([h_dot_interp_old,  h_dot_interp_new]),
        np.concatenate([h_ddot_interp_old, h_ddot_interp_new]),
    ]
    
def get_x_u_traj(ocp_solver: Union[AcadosOcpSolver, AcadosCasadiOcpSolver], N_horizon: int):
    ocp = ocp_solver.acados_ocp if isinstance(ocp_solver, AcadosOcpSolver) else ocp_solver.ocp
    simX = np.zeros((N_horizon+1, ocp.dims.nx))
    simU = np.zeros((N_horizon, ocp.dims.nu))
    simP = np.zeros((N_horizon, ocp.dims.np))
    for i in range(N_horizon):
        simX[i,:] = ocp_solver.get(i, "x")
        simU[i,:] = ocp_solver.get(i, "u")
        simP[i,:] = ocp_solver.get(i, "p")
    simX[N_horizon,:] = ocp_solver.get(N_horizon, "x")

    return simX, simU, simP

def get_hddot_opt_from_simU_and_simP(simU,simP,N,dead_time,dt_old):
    h_ddot_opt=np.zeros(N)
    for i in range(N):

        if dt_old*(i+0.05)<dead_time:
            h_ddot_opt[i]=simP[i,1]
        else:
            h_ddot_opt[i]=simU[i]
    h_ddot_opt.squeeze()
    return h_ddot_opt
        
