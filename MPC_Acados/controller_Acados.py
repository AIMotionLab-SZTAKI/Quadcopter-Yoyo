from controller import Controller
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from utils.parameters import *
from utils.support import get_x_u_traj, visualize_results_acados,interpolation
import numpy as np
#Multiphase ocp 
class Controller_Acados(Controller):
    def __init__(self, x0_val, N, M, params):
        """
        Initialize the ACADOS-based controller.
        """
        
        super().__init__(x0_val, N, M, params)
        self.ocp=self.formulate_ocp()
        self.ocp_solver = AcadosOcpSolver(self.ocp, verbose=False)
    def create_model(self):
        """
        Create the ACADOS model for the system dynamics.
        Returns:
            model: AcadosModel object
        """
        model = AcadosModel()
        model.name = "yoyo_model"

        # --- State variables ---
        theta     = ca.SX.sym("theta")
        theta_dot = ca.SX.sym("theta_dot")
        h         = ca.SX.sym("h")
        h_dot     = ca.SX.sym("h_dot")
        p         = ca.SX.sym("p")
        # Accelerations (auxiliary symbolic variables)
        theta_ddot = ca.SX.sym("theta_ddot")
        h_ddot = ca.SX.sym("h_ddot")
    
        # Control and time step
        dt = ca.SX.sym("dt")
        dt_dot = ca.SX.sym("dt_dot")

       

        # Combine states into a vector
        x = ca.vertcat(theta, theta_dot, h, h_dot, dt)
        x_dot = ca.vertcat(theta_dot, theta_ddot, h_dot, h_ddot, dt_dot)


        # --- Activation for the control input
        activation =  0.5*(1 + ca.tanh((p * dt - max_computing_time_acados)/0.005))


        # --- Dynamics equation ---
        theta_ddot = -m * (r0 + alpha * theta) * (g + activation*h_ddot) / (J + m * (r0 + alpha * theta)**2)
        # f_disc (disc_dyn_expr)
        f_expl = dt * ca.vertcat(
            theta_dot,
            theta_ddot,
            h_dot,
            h_ddot*activation,
            0           # dt derivative is zero (fixed within one cycle)
        )

        # Assign to ACADOS model
        model.x = x
        model.xdot = x_dot
        model.f_expl_expr = f_expl
        
        model.u = h_ddot
        model.p = p
        return model

    def formulate_ocp(self):
        """
        Formulate the ACADOS Optimal Control Problem (OCP) for the system.
        Returns:
            ocp: AcadosOcp object ready to create a solver
        """
        ocp = AcadosOcp()
        ocp.dims.np = 1
        ocp.parameter_values = np.array([0])
        model = self.create_model()
        ocp.model = model
        
        nx = model.x.rows()
        nu = model.u.rows()

        # --- Horizon setup ---
        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = N

        # --- Cost function weights ---
        Q_mat =  100*np.diag([1, 10, 100, 10, 0])   # Terminal state weights
        R_mat = np.diag([1])                              # Running cost weight on control input

        # --- Path cost (LINEAR_LS) ---
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.Vx = np.zeros((nu, nx))   # Map state to cost (none here)
        ocp.cost.Vu = np.eye(nu)           # Map input to cost (only control penalized)
        ocp.cost.W = R_mat
        ocp.cost.yref = np.zeros(nu)

        # --- Terminal cost ---
        ocp.cost.cost_type_e = 'LINEAR_LS'
        ocp.cost.Vx_e = np.eye(nx)         # Penalize all states at terminal step
        ocp.cost.W_e = Q_mat
        ocp.cost.yref_e = np.append(x_target, [0])  # target states + dt

        # --- Input constraints ---
        ocp.constraints.lbu = np.array([U_min])
        ocp.constraints.ubu = np.array([U_max])
        ocp.constraints.idxbu = np.array([0])

        # --- Initial state constraints (only real states, not dt) ---
        ocp.constraints.idxbx_0 = np.array([0, 1, 2, 3])
        ocp.constraints.lbx_0 = x0_val[:4]
        ocp.constraints.ubx_0 = x0_val[:4]

        # --- State constraints for specific indices ---
        ocp.constraints.Jbx = np.array([
            [1, 0, 0, 0, 0],  # theta
            [0, 0, 1, 0, 0],  # h
            [0, 0, 0, 0, 1],  # dt
        ])
        ocp.constraints.lbx = np.array([0, h_min, dt_min])
        ocp.constraints.ubx = np.array([105, h_max, dt_max])

        # --- Solver options ---
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP'
        #ocp.solver_options.globalization = 'MERIT_BACKTRACKING'
        ocp.solver_options.nlp_solver_max_iter = 5000
        ocp.solver_options.nlp_solver_tol_stat = 1e-6
        #ocp.solver_options.sim_method_num_steps = 15
        ocp.solver_options.qp_solver_iter_max = 1000

        return ocp

    def solve(self):
        """
        Create and return an ACADOS solver object.
        """
        # Solve the OCP
        self.ocp_solver.set(0, "lbx", self.x0_val[0:4])
        self.ocp_solver.set(0, "ubx", self.x0_val[0:4])
        for i in range (N):
            self.ocp_solver.set(i, "p", i)
        


        status = self.ocp_solver.solve()
        t_total = self.ocp_solver.get_stats('time_tot')
        print(f"Összes megoldási idő: {t_total*1000:.3f} ms")
        if status != 0:
           raise Exception(f'ACADOS returned status {status}.')

        simX, simU = get_x_u_traj(self.ocp_solver, self.N)
        
        h_opt=simX[:,2]
        h_dot_opt=simX[:,3]
        h_ddot_opt=np.squeeze(simU[:])
        dt_opt=simX[0,-1]
        self.x0_val[-1]=dt_opt
        [h_opt_interp,h_dot_opt_interp,h_ddot_opt_interp]=interpolation(h_opt,h_dot_opt,h_ddot_opt,dt_opt,0.001,self.N,self.M)
        return [h_opt_interp,h_dot_opt_interp,h_ddot_opt_interp]

    def control_loop(self, cycle_times):
        """
        Execute the ACADOS MPC loop for a given number of cycles.
        Args:
            cycle_times: number of MPC iterations to run
        """
        # Create OCP and solver once
       

        for _ in range(cycle_times):
            # Update initial state for current iteration
            self.ocp_solver.set(0, "lbx", self.x0_val[0:4])
            self.ocp_solver.set(0, "ubx", self.x0_val[0:4])
            for i in range (N):
                self.ocp_solver.set(i, "p", i)
            # Solve the OCP
            status = self.ocp_solver.solve()
            #t_total = self.ocp_solver.get_stats('time_tot')
            #print(f"Összes megoldási idő: {t_total*1000:.3f} ms")
            if status != 0:
                raise Exception(f'ACADOS returned status {status}.')
            (self.ocp_solver.print_statistics())
            #print(self.ocp_solver.get_cost())
            # Extract state and control trajectories
            simX, simU = get_x_u_traj(self.ocp_solver, self.N)


            # Update initial state for next iteration (with beta adjustment)
            self.x0_val = np.array([
                simX[-1,0],
                simX[-1,1] * -beta,
                simX[-1,2],
                simX[-1,3],
                simX[-1,4]
            ])
        

            # Optional: visualize results
            visualize_results_acados(simX, simU, N+1, simX[0,-1]*N)





