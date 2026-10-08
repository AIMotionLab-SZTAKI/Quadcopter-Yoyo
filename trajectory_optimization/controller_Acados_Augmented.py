from trajectory_optimization.controller import Controller
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from utils.parameters import *
import utils.parameters as parameters
from utils.support import (
    get_x_u_traj,
    visualize_results,
    interpolation,
    get_hddot_opt_from_simU_and_simP,
    robust_visualize_results_acados
)

import hashlib
import numpy as np

# Drone (closed-loop Crazyflie) response model, identified from the OCP
# flights #1 and #2 (R2 ~ 0.85):
#   h_ddot = d + K * u_f + Kp * (h_ref - h) + Kd * (h_dot_ref - h_dot)
#   u_f    = first-order low-pass (tau) of the commanded h_ddot u
# h_ref, h_dot_ref are the streamed setpoints (double integral of u), d is a
# slowly varying acceleration bias (uncompensated yoyo weight), estimated by
# EKF_Augmented. The 60-80 ms dead time is handled by streaming the reference
# tracking_lag ahead, so it is not part of the model.
DRONE_IDENTIFIED = {"K": 0.85, "tau": 0.04, "Kp": 10.5, "Kd": 2.8, "d": -0.65}

# With these values the drone follows u exactly (h = h_ref), so the augmented
# OCP and EKF reduce to Controller_Acados and EKF.
DRONE_NEUTRAL = {"K": 1.0, "tau": 0.0, "Kp": 0.0, "Kd": 0.0, "d": 0.0}


def drone_yoyo_f(x, v, d, drone, theta_m=None):
    """
    Continuous dynamics of x = [theta, theta_dot, h, h_dot, h_ref, h_dot_ref, u_f]
    for the commanded acceleration v. Works with CasADi and NumPy.
    theta_m = (m, J, alpha) of the yoyo, defaults to the identified values.
    """
    m_, J_, alpha_ = theta_m if theta_m is not None else (m, J, alpha)
    theta, theta_dot, h, h_dot, h_ref, h_dot_ref, u_f = (x[i] for i in range(7))

    if drone["tau"] > 0:
        a_cmd = u_f
        u_f_dot = (v - u_f) / drone["tau"]
    else:
        a_cmd = v
        u_f_dot = 0 * u_f

    h_ddot = (d + drone["K"] * a_cmd
              + drone["Kp"] * (h_ref - h) + drone["Kd"] * (h_dot_ref - h_dot))
    r = r0 + alpha_ * theta
    theta_ddot = -m_ * r * (g + h_ddot) / (J_ + m_ * r**2)

    return [theta_dot, theta_ddot, h_dot, h_ddot, h_dot_ref, v, u_f_dot]


def rk4_step_augmented(x, v, dt, d, drone, theta_m=None):
    """One RK4 step of drone_yoyo_f (NumPy), same scheme as the ACADOS ERK."""
    f = lambda xx: np.array(drone_yoyo_f(xx, v, d, drone, theta_m), dtype=float)
    k1 = f(x)
    k2 = f(x + dt / 2 * k1)
    k3 = f(x + dt / 2 * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def augment_x0(x0, d_unused=None):
    """
    Extend [theta, theta_dot, h, h_dot(, dt)] to the augmented state
    [theta, theta_dot, h, h_dot, h_ref, h_dot_ref, u_f(, dt)], assuming the
    drone is on its reference (h_ref = h) and u_f = 0. Augmented vectors are
    returned unchanged.
    """
    x0 = np.asarray(x0, dtype=float).flatten()
    if len(x0) in (7, 8):
        return x0
    ext = np.concatenate([x0[:4], [x0[2], x0[3], 0.0]])
    return np.append(ext, x0[4]) if len(x0) == 5 else ext


class Controller_Acados_Augmented(Controller):
    """
    Controller_Acados with the identified drone response in the model.
    The OCP plans the streamed reference (h_ref, h_dot_ref, u) so that the
    real drone height h (and so the yoyo) does what the OCP wants.
    """

    def __init__(self, x0_val, N, params, drone=DRONE_IDENTIFIED):
        # x0_val may be None (flight worker), the solver is then built with
        # the default initial state and x0 is set before every solve
        if x0_val is None:
            x0_val = parameters.x0_val
        super().__init__(augment_x0(x0_val), N, params)
        self.drone = dict(drone)
        self.d = self.drone["d"]                 # acceleration bias, from EKF_Augmented
        # The drone constants are compiled into the solver, so every drone
        # model needs its own name: a second solver with the same name in one
        # process would load the already opened shared library
        key = repr(sorted((k, v) for k, v in self.drone.items() if k != "d"))
        self.model_name = "yoyo_model_aug_" + hashlib.md5(key.encode()).hexdigest()[:8]
        self.ocp = self.formulate_ocp()
        self.ocp_solver = AcadosOcpSolver(
            self.ocp, json_file=f"{self.model_name}_ocp.json", verbose=False)
        self.dt_old_param = 1000                 # Previously optimized time step
        self.u_old_param = np.zeros(N)           # Previously optimized control inputs
        self.x_init = np.ones((N+1, 8))
        self.u_init = np.zeros(N+1)

    def create_model(self):
        """
        ACADOS model with the same switching dynamics as Controller_Acados,
        extended with the drone response states.
        """
        model = AcadosModel()
        model.name = self.model_name

        # --- State variables ---
        theta     = ca.SX.sym("theta")
        theta_dot = ca.SX.sym("theta_dot")
        h         = ca.SX.sym("h")
        h_dot     = ca.SX.sym("h_dot")
        h_ref     = ca.SX.sym("h_ref")           # streamed setpoint
        h_dot_ref = ca.SX.sym("h_dot_ref")
        u_f       = ca.SX.sym("u_f")             # low-pass filtered command
        dt        = ca.SX.sym("dt")

        # --- Parameters ---
        node_index = ca.SX.sym("node_index")
        u_old      = ca.SX.sym("u_old")
        dt_old     = ca.SX.sym("dt_old")
        d          = ca.SX.sym("d")              # acceleration bias

        # --- Control: commanded (streamed) acceleration ---
        h_ddot_cmd = ca.SX.sym("h_ddot_cmd")

        p = ca.vertcat(node_index, u_old, dt_old, d)
        x = ca.vertcat(theta, theta_dot, h, h_dot, h_ref, h_dot_ref, u_f, dt)
        x_dot = ca.SX.sym("x_dot", 8)

        activation = 0.5 * (
            1 + ca.tanh(((node_index + 0.05) * dt_old - max_computing_time) / 0.0001)
        )

        x7 = x[0:7]
        f_old = ca.vertcat(*drone_yoyo_f(x7, u_old, d, self.drone), 0)
        f_new = ca.vertcat(*drone_yoyo_f(x7, h_ddot_cmd, d, self.drone), 0)
        f_expl = (1 - activation) * dt_old * f_old + activation * dt * f_new

        model.x = x
        model.xdot = x_dot
        model.f_expl_expr = f_expl
        model.u = h_ddot_cmd
        model.p = p

        return model

    def formulate_ocp(self):
        """
        Same OCP as Controller_Acados: cost and constraints act on the real
        drone states, the extra states are only constrained at the start.
        """
        ocp = AcadosOcp()
        ocp.code_gen_options.code_export_directory = "c_generated_code_aug"
        ocp.dims.np = 4
        ocp.parameter_values = np.array([0, 0, 0, 0])

        model = self.create_model()
        ocp.model = model

        nx = model.x.rows()
        nu = model.u.rows()

        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = N

        # --- Cost (identical to Controller_Acados on [theta, theta_dot, h, h_dot, dt]) ---
        Q_mat = 100 * np.diag([1, 0.01, 10, 1, 0])
        R_mat = np.diag([1])

        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.Vx = np.zeros((nu, nx))
        ocp.cost.Vu = np.eye(nu)
        ocp.cost.W = R_mat
        ocp.cost.yref = np.zeros(nu)

        Vx_e = np.zeros((5, nx))
        for row, col in enumerate([0, 1, 2, 3, 7]):
            Vx_e[row, col] = 1
        ocp.cost.cost_type_e = 'LINEAR_LS'
        ocp.cost.Vx_e = Vx_e
        ocp.cost.W_e = Q_mat
        ocp.cost.yref_e = np.append(x_target, [0])

        # --- Input constraints ---
        ocp.constraints.lbu = np.array([U_min])
        ocp.constraints.ubu = np.array([U_max])
        ocp.constraints.idxbu = np.array([0])

        # --- Initial state constraints (excluding dt) ---
        ocp.constraints.idxbx_0 = np.arange(7)
        ocp.constraints.lbx_0 = self.x0_val[:7]
        ocp.constraints.ubx_0 = self.x0_val[:7]

        # --- State constraints ---
        ocp.constraints.idxbx = np.array([0, 2, 7])   # theta, h, dt
        ocp.constraints.lbx = np.array([theta_min, h_min, dt_min])
        ocp.constraints.ubx = np.array([theta_max, h_max, dt_max])

        # --- Terminal constraints ---
        ocp.constraints.idxbx_e = np.array([2])
        ocp.constraints.lbx_e = np.array([x_target[2]-h_tolarance])
        ocp.constraints.ubx_e = np.array([x_target[2]+h_tolarance])

        # --- Solver settings ---
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP'
        ocp.solver_options.nlp_solver_max_iter = 50000
        ocp.solver_options.nlp_solver_tol_stat = 1e-6
        ocp.solver_options.qp_solver_iter_max = 2000

        return ocp

    def _solve_ocp(self):
        x0 = augment_x0(self.x0_val)
        self.ocp_solver.set(0, "lbx", x0[:7])
        self.ocp_solver.set(0, "ubx", x0[:7])
        for node_idx in range(self.N):
            self.ocp_solver.set(
                node_idx, "p",
                np.array([node_idx, self.u_old_param[node_idx], self.dt_old_param, self.d])
            )
        status = self.ocp_solver.solve()
        if status != 0:
            raise Exception(f"ACADOS returned status {status}.")

    def solve(self):
        """
        Single MPC step, same interface as Controller_Acados.solve().
        Returns the reference to stream: [h_ref, h_dot_ref, u] sampled at 1 ms.
        """
        self._solve_ocp()

        t_total = self.ocp_solver.get_stats("time_tot")
        print(f"Total solution time: {t_total * 1000:.3f} ms")

        simX, simU, simP = get_x_u_traj(self.ocp_solver, self.N)
        simU_opt = get_hddot_opt_from_simU_and_simP(
            simU, simP, self.N, self.dt_old_param, simX[0, -1])
        dt_opt = simX[0, -1]

        self.x_init = simX
        self.u_init = simU

        # The reference is a double integrator of u, so interpolation is exact
        h_i, h_dot_i, h_ddot_i = interpolation(
            simX[:, 4], simX[:, 5], simU_opt, dt_opt, self.dt_old_param, 0.001)

        self.dt_old_param = dt_opt
        self.u_old_param = np.squeeze(simU_opt)
        return [h_i, h_dot_i, h_ddot_i]

    def reset(self, x0):
        super().__init__(augment_x0(x0), N, params)
        self.dt_old_param = 1000
        self.u_old_param = np.zeros(N)
        self.x_init = np.ones((N+1, 8))
        self.u_init = np.zeros(N+1)

    def control_loop_reset(self):
        self.E = None
        self.B = []

    def simulate_one(self, x0, U, dt_old, dt_new, d, drone, theta_m):
        """
        Plant simulation of one cycle (augmented counterpart of
        robust_simulate_one, same node timing rule and the same random draws).
        """
        dt = dt_new if dt_old > 1 else dt_old
        x = np.array(x0, dtype=float)
        X = [x.copy()]
        for node_index in range(N):
            if node_index * dt > max_computing_time:
                dt = dt_new
            x = rk4_step_augmented(x, float(U[node_index]), dt, d, drone, theta_m)
            x[:4] += np.random.normal(process_mean, process_std, size=4)
            X.append(x.copy())
        return np.array(X)

    def control_loop(
        self,
        cycle_times,
        x0,
        robust: bool = False,
        beta_avg: float = None,
        beta_min: float = None,
        beta_max: float = None,
        plot: bool = True,
        drone_sim: dict = None,
    ):
        """
        Same loop as Controller_Acados.control_loop. drone_sim is the drone
        response of the simulated plant (robust mode), default: the model's.
        """
        modelX_all, simX_all, simU_all, dt_opt_all = [], [], [], []
        Tf_total = 0

        x0_sim = augment_x0(x0)[:7]
        self.reset(x0)
        self.J_sim = np.random.uniform(J_mean-J_e, J_mean+J_e)
        self.alpha_sim = np.random.uniform(alpha_mean-alpha_e, alpha_mean+alpha_e)
        self.B = []
        drone_sim = dict(drone_sim if drone_sim is not None else self.drone)
        theta_m_sim = (m, float(self.J_sim), float(self.alpha_sim))

        for _ in range(cycle_times):

            beta_real = None
            if robust:
                beta_real = np.random.uniform(beta_min, beta_max)

            self._solve_ocp()
            self.ocp_solver.print_statistics()

            modelX, solverU, solverP = get_x_u_traj(self.ocp_solver, self.N)
            dt_opt = modelX[0, -1]
            Tf_total += dt_opt * self.N

            simU_opt = get_hddot_opt_from_simU_and_simP(
                solverU, solverP, self.N, self.dt_old_param, dt_opt)

            if robust:
                simX = self.simulate_one(x0_sim, simU_opt, self.dt_old_param, dt_opt,
                                         drone_sim["d"], drone_sim, theta_m_sim)
            else:
                simX = modelX[:, :7]

            modelX_all.append(modelX[:-1, :])
            simX_all.append(simX[:-1, :])
            simU_all.append(simU_opt.flatten())
            dt_opt_all.append(dt_opt)

            self.dt_old_param = dt_opt
            self.u_old_param = np.squeeze(simU_opt)

            # --- Bounce: only theta_dot is reset, the drone states carry over ---
            beta_used = beta_avg if robust else beta
            x_next = simX[-1, :7].copy()
            x_next[1] *= -beta_used
            self.x0_val = np.append(x_next, modelX[-1, 7])

            if robust:
                x0_sim = simX[-1, :7].copy()
                x0_sim[1] *= -beta_real
                self.B.append(beta_real)

            t_total = self.ocp_solver.get_stats("time_tot")
            print(f"Total solution time: {t_total * 1000:.3f} ms")

        modelX_cat = np.vstack(modelX_all)
        simX_cat = np.vstack(simX_all)
        simU_cat = np.hstack(simU_all)
        dt_opt_cat = np.vstack(dt_opt_all)

        # Kept for comparison with Controller_Acados (same state layout in 0:4)
        self.modelX_cat, self.simX_cat = modelX_cat, simX_cat
        self.simU_cat, self.dt_opt_cat = simU_cat, dt_opt_cat

        self.E = np.sum(np.abs(simX_cat[:, 0:4] - modelX_cat[:, 0:4])) if robust else 0
        if plot:
            if robust:
                robust_visualize_results_acados(
                    modelX_cat[:, [0, 1, 2, 3, 7]], simX_cat[:, 0:4], simU_cat, dt_opt_cat)
            else:
                visualize_results(
                    simX_cat[:, 0:4], simU_cat, self.N * cycle_times, dt_opt_cat,
                    cycle_times, "acados", filename="acados_augmented_optimized_trajectories.pdf")
