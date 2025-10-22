import casadi as ca
from acados_template import AcadosModel,AcadosOcp,AcadosOcpSolver
from utils.parameters import *
from utils.support import get_x_u_traj,visualize_results_acados
import numpy as np



def create_model():
    model = AcadosModel()
    model.name = "yoyo_model"

    # Állapotok
    theta     = ca.SX.sym("theta")
    theta_dot = ca.SX.sym("theta_dot")
    h         = ca.SX.sym("h")
    h_dot     = ca.SX.sym("h_dot")

    theta_ddot = ca.SX.sym("theta_ddot")
    h_ddot = ca.SX.sym("h_ddot")
   
    u=ca.SX.sym("u")
    dt=ca.SX.sym("dt")
    dt_dot=ca.SX.sym("dt_dot")



    u = h_ddot
    x = ca.vertcat(theta,theta_dot,h,h_dot,dt)
    x_dot=ca.vertcat(theta_dot,theta_ddot, h_dot,u,dt_dot)
    # Dinamika
    theta_ddot = -m * (r0 + alpha * theta) * (g + u) / (J + m * (r0 + alpha * theta)**2)
    
    
    f_expl = dt*ca.vertcat(
        theta_dot,
        theta_ddot,
        h_dot,
        u,
        0
    )

   
    model.x = x
    model.xdot = x_dot
    model.f_expl_expr = f_expl
    model.u = ca.vertcat(u)
    return model

def formulate_ocp(x0_val):
    ocp = AcadosOcp()
    model = create_model()
    ocp.model = model
    nx = model.x.rows()
    nu = model.u.rows()
    # horizon
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = N

    Q_mat = 150*np.diag([10, 100, 1000, 100, 0])   # terminal
    R_mat = np.diag([1])                 # running (u^2)

    # --- PATH COST: LINEAR_LS formában: y = Vx * x + Vu * u ---
    ocp.cost.cost_type = 'LINEAR_LS'

    # ny = dim of (Vx*x + Vu*u) -> itt ny = nu = 1 (we only penalize u on path)
    # IDe kell a Vu ban st 0
    ocp.cost.Vx = np.zeros((nu, nx))   
    ocp.cost.Vu = np.eye(nu)          
    ocp.cost.W = R_mat                

    ocp.cost.yref = np.zeros(nu)

    # --- TERMINAL COST (LINEAR_LS on states) ---
    ocp.cost.cost_type_e = 'LINEAR_LS'
    ocp.cost.Vx_e = np.eye(nx)
    ocp.cost.W_e = Q_mat
    ocp.cost.yref_e = np.append(x_target,[0])

    # ----- CONSTRAINTS -----


    ocp.constraints.lbu = np.array([U_min])
    ocp.constraints.ubu = np.array([U_max])
    ocp.constraints.idxbu = np.array([0])

    ocp.constraints.idxbx_0 = np.array([0, 1, 2, 3])   # csak a valódi állapotokra
    ocp.constraints.lbx_0 = x0_val[:4]
    ocp.constraints.ubx_0 = x0_val[:4]



    ocp.constraints.Jbx = np.array([
        [1, 0, 0, 0,0],  
        [0, 0, 1, 0,0],
        [0, 0, 0, 0,1],
    ])
    ocp.constraints.lbx = np.array([0, h_min,dt_min])
    ocp.constraints.ubx = np.array([105, h_max,dt_max])


    # solver options
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
    ocp.solver_options.integrator_type = 'ERK'
    ocp.solver_options.nlp_solver_type = 'SQP'
    ocp.solver_options.globalization = 'MERIT_BACKTRACKING'
    ocp.solver_options.nlp_solver_max_iter = 5000
    ocp.solver_options.nlp_solver_tol_stat = 1e-6
    ocp.solver_options.sim_method_num_steps = 15
    ocp.solver_options.qp_solver_iter_max = 1000

    return ocp
def control_loop_acados(cycle_times,x0_val):
    x0 = x0_val

    # egyszer hozzuk létre az OCP-t és a solvert
    ocp = formulate_ocp(x0_val)
    ocp_solver = AcadosOcpSolver(ocp, verbose=False)
    x0=x0[:-1]
    for _ in range(cycle_times):
        # frissítsd az aktuális kezdőállapotot
        ocp_solver.set(0, "lbx",x0)
        ocp_solver.set(0, "ubx", x0)

 
        
        
        # futtasd a solvert
        status = ocp_solver.solve()
        if status != 0:
            raise Exception(f'acados returned status {status}.')

        simX, simU = get_x_u_traj(ocp_solver, N)
        print(simU[:,0])
        print(simX[:,-1])

        x0_val = np.array([simX[-1,0], simX[-1,1]*-beta, simX[-1,2], simX[-1,3]])
        x0=x0_val
        # vizualizáció
        visualize_results_acados(simX, simU, N+1, simX[0,-1]*N)





