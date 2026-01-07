from controller import Controller
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from utils.parameters import *
from utils.support import get_x_u_traj, visualize_results_acados,interpolation,get_hddot_opt_from_simU_and_simP
import numpy as np
#Multiphase ocp 
class Controller_Acados(Controller):
    def __init__(self, x0_val, N, params):

        super().__init__(x0_val, N, params)
        self.ocp=self.formulate_ocp()
        self.ocp_solver = AcadosOcpSolver(self.ocp, verbose=False)
        self.dt_old_param=1000
        self.u_old_param=np.zeros(N)
    def create_model(self):

        model = AcadosModel()
        model.name = "yoyo_model"

        # --- State variables ---
        theta     = ca.SX.sym("theta")
        theta_dot = ca.SX.sym("theta_dot")
        h         = ca.SX.sym("h")
        h_dot     = ca.SX.sym("h_dot")
        #--- Parameters
        node_index         = ca.SX.sym("node_index")
        u_old             =ca.SX.sym("u_old")
        dt_old             =ca.SX.sym("dt_old")
        # Accelerations (auxiliary symbolic variables)
        theta_ddot = ca.SX.sym("theta_ddot")
        h_ddot = ca.SX.sym("h_ddot")
    
        # Control and time step
        dt = ca.SX.sym("dt")
        dt_dot = ca.SX.sym("dt_dot")

       # Concat the parameters
        p=ca.vertcat(node_index,u_old,dt_old)

        # Combine states into a vector
        x = ca.vertcat(theta, theta_dot, h, h_dot, dt)
        x_dot = ca.vertcat(theta_dot, theta_ddot, h_dot, h_ddot, dt_dot)


        # --- Activation for the control input
        activation =  0.5*(1 + ca.tanh(((node_index+0.05) * dt_old - max_computing_time)/0.005))


        # --- Dynamics equation ---
        # f_disc (disc_dyn_expr)
        f_expl = (1-activation) * dt_old * ca.vertcat(
            theta_dot,
            -m * (r0 + alpha * theta) * (g + u_old) / (J + m * (r0 + alpha * theta)**2),
            h_dot,
            u_old,
            0           # dt derivative is zero (fixed within one cycle)
        )+ activation          * dt * ca.vertcat(
            theta_dot,
            -m * (r0 + alpha * theta) * (g + h_ddot) / (J + m * (r0 + alpha * theta)**2),
            h_dot,
            h_ddot,
            0    
        )       

        # Assign to ACADOS model
        model.x = x
        model.xdot = x_dot
        model.f_expl_expr = f_expl
        
        model.u = h_ddot
        model.p = p
        return model

    def formulate_ocp(self):
 
        ocp = AcadosOcp()
        ocp.dims.np = 3
        ocp.parameter_values = np.array([0,0,0])
        model = self.create_model()
        ocp.model = model
        
        nx = model.x.rows()
        nu = model.u.rows()

        # --- Horizon setup ---
        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = N

        # --- Cost function weights ---
        Q_mat =  100*np.diag([0, 10, 0, 100, 0])   # Terminal state weights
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


        # --- Terimante state constraints (only real states) ---
        ocp.constraints.idxbx_e = np.array([0,2])
        ocp.constraints.lbx_e = np.array([x_target[0],x_target[2]])
        ocp.constraints.ubx_e = np.array([x_target[0],x_target[2]])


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
            self.ocp_solver.set(i, "p", np.array([i,self.u_old_param[i],self.dt_old_param]))
        


        status = self.ocp_solver.solve()
        t_total = self.ocp_solver.get_stats('time_tot')
        print(f"Összes megoldási idő: {t_total*1000:.3f} ms")
        if status != 0:
           raise Exception(f'ACADOS returned status {status}.')

        simX, simU, simP= get_x_u_traj(self.ocp_solver, self.N)

        h_opt=simX[:,2]
        h_dot_opt=simX[:,3]
        simU=get_hddot_opt_from_simU_and_simP(simU,simP,N,max_computing_time,self.dt_old_param)
        dt_opt=simX[0,-1]
        self.dt_old_param=dt_opt
        self.u_old_param=np.squeeze(simU)
       
        h_ddot_opt=simU
        self.x0_val[-1]=dt_opt
        [h_opt_interp,h_dot_opt_interp,h_ddot_opt_interp]=interpolation(h_opt,h_dot_opt,h_ddot_opt,dt_opt,self.dt_old_param,self.N)
        
        
        
        return [h_opt_interp,h_dot_opt_interp,h_ddot_opt_interp]

    def control_loop(self, cycle_times):
        """
        Execute the ACADOS MPC loop for a given number of cycles.
        Args:
            cycle_times: number of MPC iterations to run
        """
        # Create OCP and solver once
        simX_all = []
        simU_all = []
        Tf   = 0
        dt_opt_all=[]

        for _ in range(cycle_times):
            # Update initial state for current iteration
            self.ocp_solver.set(0, "lbx", self.x0_val[0:4])
            self.ocp_solver.set(0, "ubx", self.x0_val[0:4])
           
            
            for i in range (N):
                self.ocp_solver.set(i, "p", np.array([i,self.u_old_param[i],self.dt_old_param]))
            # Solve the OCP
            status = self.ocp_solver.solve()
            #t_total = self.ocp_solver.get_stats('time_tot')
            #print(f"Összes megoldási idő: {t_total*1000:.3f} ms")
            if status != 0:
                raise Exception(f'ACADOS returned status {status}.')
            (self.ocp_solver.print_statistics())
            #print(self.ocp_solver.get_cost())
            # Extract state and control trajectories
            simX, simU,simP = get_x_u_traj(self.ocp_solver, self.N)
            simX_all.append(simX)
            simU_all.append(simU)
            Tf=Tf+simX[0,-1]*N
            # Update initial state for next iteration (with beta adjustment)
            self.x0_val = np.array([
                simX[-1,0],
                simX[-1,1] * -beta,
                simX[-1,2],
                simX[-1,3],
                simX[-1,4]
            ])
            simU=get_hddot_opt_from_simU_and_simP(simU,simP,N,max_computing_time,self.dt_old_param)
            dt_opt=simX[0,-1]
            self.dt_old_param=dt_opt
            self.u_old_param=np.squeeze(simU)
            # Optional: visualize results
            print(dt_opt)
            dt_opt_all.append(dt_opt)
            t_total = self.ocp_solver.get_stats('time_tot')
            print(f"Összes megoldási idő: {t_total*1000:.3f} ms")
        simX_cat = np.vstack(simX_all)
        simU_cat = np.vstack(simU_all)
        dt_opt_cat=np.vstack(dt_opt_all)


        visualize_results_acados(simX_cat, simU_cat, N*cycle_times,cycle_times, Tf,dt_opt_cat)



