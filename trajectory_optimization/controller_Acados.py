from trajectory_optimization.controller import Controller
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from utils.parameters import *
from utils.support import (
    get_x_u_traj,
    plot_trajectory_experiments,
    visualize_results,
    interpolation,
    get_hddot_opt_from_simU_and_simP,
    robust_simulate_one,
    robust_visualize_results_acados
)

import numpy as np

class Controller_Acados(Controller):
    def __init__(self, x0_val, N, params):
        """
        Initialize the ACADOS-based MPC controller.

        Args:
            x0_val: Initial state and parameter values
            N: Prediction horizon length
            params: System parameters
        """
        super().__init__(x0_val, N, params)
        self.ocp = self.formulate_ocp()
        self.ocp_solver = AcadosOcpSolver(self.ocp, verbose=False)
        self.dt_old_param = 1000                 # Previously optimized time step
        self.u_old_param = np.zeros(N)           # Previously optimized control inputs
        self.x_init = np.ones((N+1, 5))  
        self.u_init=np.zeros(N+1) 

    def create_model(self):
        """
        Create the ACADOS dynamic model with switching dynamics
        based on available computation time.
        """
        model = AcadosModel()
        model.name = "yoyo_model"

        # --- State variables ---
        theta     = ca.SX.sym("theta")
        theta_dot = ca.SX.sym("theta_dot")
        h         = ca.SX.sym("h")
        h_dot     = ca.SX.sym("h_dot")

        # --- Parameters ---
        node_index = ca.SX.sym("node_index")   # Node index in the horizon
        u_old      = ca.SX.sym("u_old")        # Previous control input
        dt_old     = ca.SX.sym("dt_old")       # Previous time step

        # --- Accelerations ---
        theta_ddot = ca.SX.sym("theta_ddot")
        h_ddot     = ca.SX.sym("h_ddot")

        # --- Time step state ---
        dt     = ca.SX.sym("dt")
        dt_dot = ca.SX.sym("dt_dot")

        # Concatenate parameters
        p = ca.vertcat(node_index, u_old, dt_old)

        # State vector and its derivative
        x     = ca.vertcat(theta, theta_dot, h, h_dot, dt)
        x_dot = ca.vertcat(theta_dot, theta_ddot, h_dot, h_ddot, dt_dot)

        # --- Activation function for switching dynamics ---
        # Switches between fixed previous control and optimized control
        activation = 0.5 * (
            1 + ca.tanh(((node_index + 0.05) * dt_old - max_computing_time) / 0.0001)
        )

        # --- Explicit dynamics ---
        f_expl = (
            (1 - activation) * dt_old * ca.vertcat(
                theta_dot,
                -m * (r0 + alpha * theta) * (g + u_old)
                / (J + m * (r0 + alpha * theta) ** 2),
                h_dot,
                u_old,
                0     # dt is constant within one cycle
            )
            + activation * dt * ca.vertcat(
                theta_dot,
                -m * (r0 + alpha * theta) * (g + h_ddot)
                / (J + m * (r0 + alpha * theta) ** 2),
                h_dot,
                h_ddot,
                0
            )
        )

        # Assign model components
        model.x = x
        model.xdot = x_dot
        model.f_expl_expr = f_expl
        model.u = h_ddot
        model.p = p

        return model

    def formulate_ocp(self):
        """
        Formulate the ACADOS optimal control problem.
        """
        ocp = AcadosOcp()
        ocp.dims.np = 3
        ocp.parameter_values = np.array([0, 0, 0])

        model = self.create_model()
        ocp.model = model

        nx = model.x.rows()
        nu = model.u.rows()

        # --- Horizon definition ---
        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = N

        # --- Cost matrices ---
        Q_mat = 100 * np.diag([1, 0.01, 10, 1, 0])   # Terminal state cost
        R_mat = np.diag([1])                       # Control effort cost

        # --- Running cost (linear least squares) ---
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.Vx = np.zeros((nu, nx))           # No state penalty
        ocp.cost.Vu = np.eye(nu)                   # Penalize control
        ocp.cost.W = R_mat
        ocp.cost.yref = np.zeros(nu)

        # --- Terminal cost ---
        ocp.cost.cost_type_e = 'LINEAR_LS'
        ocp.cost.Vx_e = np.eye(nx)
        ocp.cost.W_e = Q_mat
        ocp.cost.yref_e = np.append(x_target, [0])  # Target + dt

        # --- Input constraints ---
        ocp.constraints.lbu = np.array([U_min])
        ocp.constraints.ubu = np.array([U_max])
        ocp.constraints.idxbu = np.array([0])

        # --- Initial state constraints (excluding dt) ---
        ocp.constraints.idxbx_0 = np.array([0, 1, 2, 3])
        ocp.constraints.lbx_0 = x0_val[:4]
        ocp.constraints.ubx_0 = x0_val[:4]

        # --- State constraints ---
        ocp.constraints.Jbx = np.array([
            [1, 0, 0, 0, 0],  # theta
            [0, 0, 1, 0, 0],  # h
            [0, 0, 0, 0, 1],  # dt
        ])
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

    def solve(self):
        """
        Single MPC step (CONTROL-LOOP compatible version).
        Behaves exactly like one iteration of control_loop().
        """

        # --- Set initial state ---
        self.ocp_solver.set(0, "lbx", self.x0_val[:4])
        self.ocp_solver.set(0, "ubx", self.x0_val[:4])

        # --- Set parameters for each node ---
        for node_idx in range(self.N):
            self.ocp_solver.set(
                node_idx,
                "p",
                np.array([
                    node_idx,
                    self.u_old_param[node_idx],
                    self.dt_old_param
                ])
            )



        # --- Solve ---
        status = self.ocp_solver.solve()

        if status != 0:
            raise Exception(f"ACADOS returned status {status}.")

        t_total = self.ocp_solver.get_stats("time_tot")
        print(f"Total solution time: {t_total * 1000:.3f} ms")

        # --- Extract trajectories ---
        simX, simU, simP = get_x_u_traj(self.ocp_solver, self.N)

        # --- reconstruct consistent control (same as control_loop) ---
        simU_opt = get_hddot_opt_from_simU_and_simP(
            simU,
            simP,
            self.N,
            self.dt_old_param,
            simX[0, -1]
        )

        dt_opt = simX[0, -1]



        self.x_init = simX
        self.u_init = simU

        h_opt = simX[:, 2]
        h_dot_opt = simX[:, 3]
        dt_target=0.001
        h_i, h_dot_i, h_ddot_i = interpolation(
                h_opt,
                h_dot_opt,
                simU_opt,
                dt_opt,
                self.dt_old_param,
                dt_target
            )

        self.dt_old_param = dt_opt
        self.u_old_param = np.squeeze(simU_opt)
        return [h_i, h_dot_i, h_ddot_i]
   
    def reset(self):
        """
        Reset the controller state (e.g., after an impact).
        """
        super().__init__(x0_val, N, params)
        self.dt_old_param = 1000
        self.u_old_param = np.zeros(N)
        self.x_init = np.ones((N+1, 5))
        self.u_init = np.zeros(N+1)
    def control_loop_reset(self):
        self.E=None
        self.B=[]
    def control_loop(
        self,
        cycle_times,
        x0,
        robust: bool = False,
        beta_avg: float = None,
        beta_min: float = None,
        beta_max: float = None,
        plot: bool = True
    ):
        """
        Unified ACADOS MPC loop.

        Args:
            cycle_times: Number of MPC iterations
            robust: Whether to run robust simulation (with model mismatch)
            beta_avg: Average beta (used for OCP state update)
            beta_min, beta_max: Range for real system beta (robust mode)
        """

        # --- Storage ---
        modelX_all = []
        simX_all = []
        simU_all = []
        dt_opt_all = []
        Tf_total = 0
        
        # --- Initial simulation state (only used in robust mode) ---
        x0_sim = x0.copy()
        self.reset()
        self.J_sim=np.random.uniform(J_mean-J_e,J_mean+J_e)
        self.alpha_sim=np.random.uniform(alpha_mean-alpha_e,alpha_mean+alpha_e)
        self.B=[]
        J_sim=np.copy(self.J_sim)
        alpha_sim=np.copy(self.alpha_sim)
        for _ in range(cycle_times):

            # --- Sample uncertainty if robust ---
            beta_real = None
            if robust:
                beta_real = np.random.uniform(beta_min, beta_max)
               

            # --- Set initial state in OCP ---
            self.ocp_solver.set(0, "lbx", self.x0_val[:4])
            self.ocp_solver.set(0, "ubx", self.x0_val[:4])

            # --- Set parameters ---
            for node_idx in range(self.N):
                self.ocp_solver.set(
                    node_idx,
                    "p",
                    np.array([
                        node_idx,
                        self.u_old_param[node_idx],
                        self.dt_old_param
                    ])
                )

            # --- Solve OCP ---
            status = self.ocp_solver.solve()
            if status != 0:
                raise Exception(f"ACADOS returned status {status}.")
            self.ocp_solver.print_statistics()

            # --- Extract trajectories ---
            modelX, solverU, solverP = get_x_u_traj(self.ocp_solver, self.N)
            dt_opt = modelX[0, -1]
            Tf_total += dt_opt * self.N

            # --- Compute control trajectory ---
            simU_opt = get_hddot_opt_from_simU_and_simP(
                solverU, solverP, self.N, self.dt_old_param, dt_opt
            )

            # --- Simulation ---
            if robust:
                simX = robust_simulate_one(
                    x0_sim,
                    simU_opt,
                    self.dt_old_param,
                    dt_opt,
                    J_sim,
                    alpha_sim
                )
            else:
                simX = modelX  # no mismatch


            modelX_all.append(modelX[:-1, :])
            simX_all.append(simX[:-1, :])
            simU_all.append(simU_opt.flatten())
            dt_opt_all.append(dt_opt)

            # --- Update params ---
            self.dt_old_param = dt_opt
            self.u_old_param = np.squeeze(simU_opt)

            # --- Update OCP state ---
            beta_used = beta_avg if robust else beta

            self.x0_val = np.array([
                simX[-1, 0],
                simX[-1, 1] * -beta_used,
                simX[-1, 2],
                simX[-1, 3],
                modelX[-1, 4]
            ])

            # --- Update simulation state (robust only) ---
            if robust:
                x0_sim = np.array([
                    simX[-1, 0],
                    simX[-1, 1] * -beta_real,
                    simX[-1, 2],
                    simX[-1, 3]
                ])
                self.B.append(beta_real)
               
            # --- Timing ---
            t_total = self.ocp_solver.get_stats("time_tot")
            print(f"Total solution time: {t_total * 1000:.3f} ms")

        # --- Concatenate ---
        modelX_cat = np.vstack(modelX_all)
        simX_cat = np.vstack(simX_all)
        simU_cat = np.hstack(simU_all)
        dt_opt_cat = np.vstack(dt_opt_all)

        #K, P, L = get_energies(modelX_cat[:,0:4])
        # --- Visualization ---
        if robust:
            self.E=np.sum(np.abs(simX_cat-modelX_cat[:,0:4]))
        else:
            self.E=0
        if plot:
            if robust:
                robust_visualize_results_acados(
                    modelX_cat,
                    simX_cat,
                    simU_cat,
                    dt_opt_cat
                )
                
            else:
                visualize_results(
                simX_cat,
                simU_cat,
                self.N * cycle_times,
                dt_opt_cat,
                cycle_times,
                "acados"
                
                )
        
    def trajectories(self, cycle_times, super_cyles, x0,
        beta_avg=None, beta_min=None, beta_max=None):
        self.control_loop_reset()
        B, E, Js, alphas = [], [], [], []

        for i in range(super_cyles):
            self.control_loop(cycle_times, x0, True, beta_avg, beta_min, beta_max,False)

            B.append(self.B)
            E.append(self.E)
            Js.append(self.J_sim)
            alphas.append(self.alpha_sim)

            self.control_loop_reset()
        plot_trajectory_experiments(B, E, Js, alphas)
        return B, E, Js, alphas