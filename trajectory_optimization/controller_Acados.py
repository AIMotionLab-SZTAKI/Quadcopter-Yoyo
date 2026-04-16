from trajectory_optimization.controller import Controller
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from utils.parameters import *
from utils.support import (
    get_x_u_traj,
    visualize_results_acados,
    interpolation,
    get_hddot_opt_from_simU_and_simP,
    robust_simulate_one,
    robust_visualize_results_acados
)
import numpy as np

# Multiphase Optimal Control Problem (OCP)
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
        ocp.constraints.lbx = np.array([-100, h_min, dt_min])
        ocp.constraints.ubx = np.array([theta_max, h_max, dt_max])

        # --- Terminal constraints ---
        #ocp.constraints.idxbx_e = np.array([2])
        #ocp.constraints.lbx_e = np.array([x_target[2]-h_tolarance])
        #ocp.constraints.ubx_e = np.array([x_target[2]+h_tolarance])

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

        h_i, h_dot_i, h_ddot_i = interpolation(
            h_opt,
            h_dot_opt,
            simU_opt,
            dt_opt,
            self.dt_old_param,
        )

        self.dt_old_param = dt_opt
        self.u_old_param = np.squeeze(simU_opt)
        return [h_i, h_dot_i, h_ddot_i]

    def control_loop(self, cycle_times):
        """
        Execute the ACADOS MPC loop for a given number of cycles.

        Args:
            cycle_times: Number of MPC iterations
        """
        # --- Initialize storage ---
        simX_all = []
        simU_all = []
        dt_opt_all = []
        Tf_total = 0

        # Loop over MPC cycles
        for _ in range(cycle_times):
            # --- Set initial state in OCP ---
            self.ocp_solver.set(0, "lbx", self.x0_val[:4])
            self.ocp_solver.set(0, "ubx", self.x0_val[:4])

            # --- Update parameters for each node ---
            for node_idx in range(self.N):
                self.ocp_solver.set(
                    node_idx, 
                    "p", 
                    np.array([node_idx, self.u_old_param[node_idx], self.dt_old_param])
                )

            # --- Solve OCP ---
            status = self.ocp_solver.solve()
            if status != 0:
                raise Exception(f"ACADOS returned status {status}.")
            self.ocp_solver.print_statistics()

            # --- Extract trajectories ---
            simX, solverU, solverP = get_x_u_traj(self.ocp_solver, self.N)
            dt_opt = simX[0, -1]
            Tf_total += dt_opt * self.N

            # --- Construct vertical acceleration trajectory consistent with OCP ---
            simU_opt = get_hddot_opt_from_simU_and_simP(
                solverU, solverP, self.N, self.dt_old_param, dt_opt
            )
            # --- Store trajectories ---
            simX_all.append(simX)
            simU_all.append(simU_opt.flatten())
            dt_opt_all.append(dt_opt)

            # --- Update dt and control for next iteration ---
            self.dt_old_param = dt_opt
            self.u_old_param = np.squeeze(simU_opt)

            # --- Update state for next iteration ---
            self.x0_val = np.array([
                simX[-1, 0],
                simX[-1, 1] * -beta,  
                simX[-1, 2],
                simX[-1, 3],
                simX[-1, 4]
            ])

            # --- Print timing ---
            t_total = self.ocp_solver.get_stats("time_tot")
            print(f"Total solution time: {t_total * 1000:.3f} ms")

        # --- Concatenate results ---
        simX_cat = np.vstack(simX_all)
        simU_cat = np.hstack(simU_all)
        dt_opt_cat = np.vstack(dt_opt_all)
        # --- Visualize results ---
        visualize_results_acados(
            simX_cat,
            simU_cat,
            self.N * cycle_times,
            cycle_times,
            dt_opt_cat
        )
    def robust_control_loop(self, cycle_times, beta_avg, beta_std, beta_min, beta_max):
        """
        Execute a robust ACADOS MPC loop, simulating with RK4
        and constructing vertical acceleration trajectories consistent with OCP.

        Args:
            cycle_times: Number of MPC iterations
            beta_min: Minimum beta factor for velocity sign inversion
            beta_max: Maximum beta factor
            beta_avg: Average beta (not currently used)
        """
        # --- Initialize storage ---
        modelX_all = []
        simX_all = []
        simU_all = []
        dt_opt_all = []
        Tf_total = 0

        # Initial simulation state
        x0_sim = self.x0_val[:4].copy()
        

        # --- MPC loop ---
        for _ in range(cycle_times):
            beta_real = np.random.uniform(beta_min,beta_max)
            # --- Set initial state in OCP ---
            self.ocp_solver.set(0, "lbx", self.x0_val[:4])
            self.ocp_solver.set(0, "ubx", self.x0_val[:4])

            # --- Set parameters for each node ---
            for node_idx in range((self.N)):
                self.ocp_solver.set(
                    node_idx, 
                    "p", 
                    np.array([node_idx, self.u_old_param[node_idx], self.dt_old_param])
                )

            # --- Solve OCP ---
            status = self.ocp_solver.solve()
            if status != 0:
                raise Exception(f"ACADOS returned status {status}.")
            self.ocp_solver.print_statistics()

            # --- Extract trajectories from solver ---
            modelX, solverU, solverP = get_x_u_traj(self.ocp_solver, self.N)
            dt_opt = modelX[0, -1]
            Tf_total += dt_opt * self.N

            # --- Construct vertical acceleration trajectory consistent with OCP ---
            simU_opt = get_hddot_opt_from_simU_and_simP(
                solverU, solverP, self.N, self.dt_old_param, dt_opt
            )
            # --- Simulate system using RK4 ---
            simX = robust_simulate_one(
                x0_sim,
                simU_opt,          # control sequence
                self.dt_old_param, # previous dt
                dt_opt,            # new dt from OCP
            )

            # --- Store trajectories ---
            modelX_all.append(modelX)
            simX_all.append(simX)
            simU_all.append(simU_opt.flatten())
            dt_opt_all.append(dt_opt)

            # --- Update internal state for next iteration ---
            self.dt_old_param = dt_opt
            self.u_old_param = np.squeeze(simU_opt)

            # --- Next initial states for OCP and simulation ---
            self.x0_val = np.array([
                simX[-1, 0],
                simX[-1, 1] * -beta_avg,
                simX[-1, 2],
                simX[-1, 3],
                modelX[-1, 4]
            ])
            x0_sim = np.array([
                simX[-1, 0],
                simX[-1, 1] * -beta_real,
                simX[-1, 2],
                simX[-1, 3]
            ])
            # --- Print timing ---
            t_total = self.ocp_solver.get_stats("time_tot")
            print(f"Total solution time: {t_total * 1000:.3f} ms")

        # --- Concatenate results ---
        modelX_cat = np.vstack(modelX_all)
        simX_cat = np.vstack(simX_all)
        simU_cat = np.hstack(simU_all)
        dt_opt_cat = np.vstack(dt_opt_all)
        # --- Visualize results ---
        robust_visualize_results_acados(
            modelX_cat,
            simX_cat,
            simU_cat,
            dt_opt_cat
        )