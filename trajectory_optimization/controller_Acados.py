from trajectory_optimization.controller import Controller
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from utils.parameters import *
from utils.support import (
    get_x_u_traj,
    visualize_results_acados,
    interpolation,
    get_hddot_opt_from_simU_and_simP,
    simulate_one,
    robost_visualize_results_acados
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
            1 + ca.tanh(((node_index + 0.05) * dt_old - max_computing_time) / 0.005)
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
        Q_mat = 100 * np.diag([0, 10, 0, 100, 0])   # Terminal state cost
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
        ocp.constraints.lbx = np.array([0, h_min, dt_min])
        ocp.constraints.ubx = np.array([100, h_max, dt_max])

        # --- Terminal constraints ---
        ocp.constraints.idxbx_e = np.array([0, 2])
        ocp.constraints.lbx_e = np.array([x_target[0], x_target[2]])
        ocp.constraints.ubx_e = np.array([x_target[0], x_target[2]])

        # --- Solver settings ---
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP'
        ocp.solver_options.nlp_solver_max_iter = 5000
        ocp.solver_options.nlp_solver_tol_stat = 1e-6
        ocp.solver_options.qp_solver_iter_max = 1000

        return ocp

    def solve(self):
        """
        Solve the ACADOS OCP and return interpolated optimal trajectories.
        """
        # Set initial state
        self.ocp_solver.set(0, "lbx", self.x0_val[0:4])
        self.ocp_solver.set(0, "ubx", self.x0_val[0:4])
        
        # Set parameters for each node
        for i in range(self.N):
            self.ocp_solver.set(i, "p", np.array([i, self.u_old_param[i], self.dt_old_param]))
            self.ocp_solver.set(i, "x", self.x_init[i])
        for i in range(self.N-1):
            self.ocp_solver.set(i, "u", self.u_init[i])

        status = self.ocp_solver.solve()
        t_total = self.ocp_solver.get_stats('time_tot')
        print(f"Total solution time: {t_total * 1000:.3f} ms")

        if status != 0:
            raise Exception(f'ACADOS returned status {status}.')

        # Extract trajectories
        simX, simU, simP = get_x_u_traj(self.ocp_solver, self.N)
        self.x_init=simX
        self.u_init=simU
        h_opt = simX[:, 2]
        h_dot_opt = simX[:, 3]

        simU = get_hddot_opt_from_simU_and_simP(
            simU, simP, N, max_computing_time, self.dt_old_param
        )

        dt_opt = simX[0, -1]
        self.dt_old_param = dt_opt
        self.u_old_param = np.squeeze(simU)
        self.x0_val[-1] = dt_opt

        # Interpolate trajectories
        h_i, h_dot_i, h_ddot_i = interpolation(
            h_opt, h_dot_opt, simU, dt_opt, self.dt_old_param, self.N
        )

        return [h_i, h_dot_i, h_ddot_i]

    def control_loop(self, cycle_times):
        """
        Execute the ACADOS MPC loop for a given number of cycles.

        Args:
            cycle_times: Number of MPC iterations
        """
        simX_all = []
        simU_all = []
        Tf = 0
        dt_opt_all = []

        for _ in range(cycle_times):
            # Update initial state
            self.ocp_solver.set(0, "lbx", self.x0_val[0:4])
            self.ocp_solver.set(0, "ubx", self.x0_val[0:4])

            # Update parameters
            for i in range(N):
                self.ocp_solver.set(i, "p", np.array([i, self.u_old_param[i], self.dt_old_param]))

            status = self.ocp_solver.solve()
            if status != 0:
                raise Exception(f'ACADOS returned status {status}.')

            self.ocp_solver.print_statistics()

            simX, simU, simP = get_x_u_traj(self.ocp_solver, self.N)
            simX_all.append(simX)
            simU_all.append(simU)

            Tf += simX[0, -1] * N

            # Update state for next iteration
            self.x0_val = np.array([
                simX[-1, 0],
                simX[-1, 1] * -beta,
                simX[-1, 2],
                simX[-1, 3],
                simX[-1, 4]
            ])

            simU = get_hddot_opt_from_simU_and_simP(
                simU, simP, N, max_computing_time, self.dt_old_param
            )

            dt_opt = simX[0, -1]
            self.dt_old_param = dt_opt
            self.u_old_param = np.squeeze(simU)
            dt_opt_all.append(dt_opt)

            t_total = self.ocp_solver.get_stats('time_tot')
            print(f"Total solution time: {t_total * 1000:.3f} ms")

        simX_cat = np.vstack(simX_all)
        simU_cat = np.vstack(simU_all)
        dt_opt_cat = np.vstack(dt_opt_all)

        visualize_results_acados(
            simX_cat,
            simU_cat,
            N * cycle_times,
            cycle_times,
            Tf,
            dt_opt_cat
        )
    def robost_control_loop(self, cycle_times,beta_min,beta_max,beta_avg):
            
            simX_all = []
            modelX_all = []
            simU_all = []
            Tf = 0
            dt_opt_all = []
            x0_sim=x0_val[0:4]
            beta=beta_min
            for _ in range(cycle_times):
                # Update initial state
                self.ocp_solver.set(0, "lbx", self.x0_val[0:4])
                self.ocp_solver.set(0, "ubx", self.x0_val[0:4])

                # Update parameters
                for i in range(N):
                    self.ocp_solver.set(i, "p", np.array([i, self.u_old_param[i], self.dt_old_param]))

                status = self.ocp_solver.solve()
                if status != 0:
                    raise Exception(f'ACADOS returned status {status}.')

                self.ocp_solver.print_statistics()

                modelX, simU, simP = get_x_u_traj(self.ocp_solver, self.N)
                Tf += modelX[0, -1] * N
 

                simU = get_hddot_opt_from_simU_and_simP(
                    simU, simP, N, max_computing_time, self.dt_old_param
                )
                simX = simulate_one(
                    x0_sim,
                    simU,                   # kezdeti állapot a szimulációhoz
                    self.dt_old_param,        # előző d                     # új U az aktuális OCP-ből
                    modelX[0,-1],
                    N,
                    max_computing_time              # új dt a modellből
                )
                modelX_all.append(modelX)
                simX_all.append(simX)
                simU_all.append(simU.flatten()) 
                dt_opt = modelX[0, -1]
                self.dt_old_param = dt_opt
                self.u_old_param = np.squeeze(simU)
                dt_opt_all.append(dt_opt)
                
                
            
                

                # Update state for next iteration
                self.x0_val = np.array([
                    modelX[-1, 0],
                    modelX[-1, 1] * -beta,
                    modelX[-1, 2],
                    modelX[-1, 3],
                    modelX[-1, 4]
                ])
                x0_sim=np.array([
                    simX[-1, 0],
                    simX[-1, 1] * -beta,
                    simX[-1, 2],
                    simX[-1, 3],

                ])

                t_total = self.ocp_solver.get_stats('time_tot')
                print(f"Total solution time: {t_total * 1000:.3f} ms")

            modelX_cat = np.vstack(modelX_all)
            simX_cat = np.vstack(simX_all)
            simU_cat = np.hstack(simU_all)
            dt_opt_cat = np.vstack(dt_opt_all)
            robost_visualize_results_acados(
                modelX_cat,
                simX_cat,
                simU_cat,
                N * cycle_times,
                cycle_times,
                Tf,
                dt_opt_cat
            )