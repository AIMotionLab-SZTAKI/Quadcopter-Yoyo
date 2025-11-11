#
# Copyright (c) The acados authors.
#
# This file is part of acados.
#
# The 2-Clause BSD License
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.;
#

import matplotlib.pyplot as plt

from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel, AcadosSimSolver, AcadosSim
import numpy as np
from casadi import SX, vertcat, diag
from typing import Tuple
import casadi as ca
from scipy import integrate as inte
beta = 0.001
k = 0.9
a_max = 10
dt_max = 2.0
dt_min = 1e-3
nu = 1
nx = 4
dead_time_param=0.05

N_horizon = 100



def f (t,x):
    p1=x[0]
    v1=x[1]
    p2=x[2]
    v2=x[3]
    return [v1, 0.3, v2, -beta*v2-k*(p2 - p1)]


def simualte_by_ode(x_first,time,dt_old):
    N=int(time/dt_old)
    solution=inte.RK45(f,0,x_first,time,dt_old)
    t_values = []
    y_values = []
    for _ in range(N):
        # get solution step state
        solution.step()
        t_values.append(solution.t)
        y_values.append(solution.y[:])
        # break loop after modeling is finished
        if solution.status == 'finished':
            break
    y_values=np.column_stack(y_values)
    return  [t_values,y_values]
def interpolate_from_intial_value(x0,t_values, y_values,time_end,dt):
    
    
    lut_matrix=[]
    for i in range(4):
        lut_matrix.append(ca.interpolant('LUT','bspline',[t_values],y_values[i,:]))
    return lut_matrix
def setup_solver_and_integrator(x0: np.ndarray, xf: np.ndarray, N: int, creation_mode: str) -> Tuple[AcadosOcpSolver, AcadosSimSolver]:

    
    # states
    p1 = SX.sym('p1')
    v1 = SX.sym('v1')
    p2 = SX.sym('p2')
    v2 = SX.sym('v2')
    dt = SX.sym('dt')



    
    x = ca.vertcat(p1, v1, p2, v2,dt)

    # controls
    a = SX.sym('a')
   

    dead_time      = SX.sym('dead_time') 
    dead_time_t = SX.sym('dead_time_t',10) 
    dead_time_y = SX.sym('dead_time_y',4*10) 
    p      = vertcat(dead_time, dead_time_t, dead_time_y)

    u = ca.vertcat(a)

    f_expl = dt*ca.vertcat(v1, a, v2, -beta*v2-k*(p2 - p1),0)

    model = AcadosModel()
    nx = 5
    nu = 1
    
    model.f_expl_expr = f_expl
    model.x = x
    model.u = u
    model.p=p
    model.name = 'crane_time_opt'



    [t_values,y_values]=simualte_by_ode(x0,dead_time_param,float(dead_time_param/10))
    y_values_flat = y_values.flatten()      
    lut_matrix=interpolate_from_intial_value(x0,t_values, y_values,dead_time_param,dt)
    print(lut_matrix[0](x[0]))
    p_value = np.concatenate([
    np.array([dead_time_param]),  
    np.array(t_values),           
    y_values_flat                 
    ])

    
    
    ocp = AcadosOcp()
    ocp.model = model
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = N
    
    ocp.parameter_values = p_value
   
    

    ocp.cost.cost_type = 'LINEAR_LS'
    ocp.cost.Vx = np.zeros((nu, nx))   # Map state to cost (none here)
    ocp.cost.Vu = np.eye(nu)           # Map input to cost (only control penalized)
    ocp.cost.W = np.eye(nu)
    ocp.cost.yref = np.zeros(nu)

    ocp.cost.cost_type_e = 'LINEAR_LS'
    ocp.cost.Vx_e = np.eye(nx)         # Penalize all states at terminal step
    ocp.cost.W_e = np.eye(nx)
    ocp.cost.yref_e = np.append(xf, [0])  # target states + dt
    




    ocp.constraints.idxbx_0 = np.array([0, 1, 2, 3])
    ocp.constraints.lbx_0 = x0
    ocp.constraints.ubx_0 = x0

    ocp.constraints.lbu = np.array([-a_max])
    ocp.constraints.ubu = np.array([a_max])
    ocp.constraints.idxbu = np.array([0])
    


    ocp.constraints.Jbx = np.array([
            [0, 0, 0, 0, 1],
        ])
    ocp.constraints.lbx = np.array([dt_min])
    ocp.constraints.ubx = np.array([dt_max])

    # set options
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
    ocp.solver_options.integrator_type = 'ERK'
    ocp.solver_options.nlp_solver_type = 'SQP'
 
   

   

    return AcadosOcpSolver(ocp, verbose=False)

def simulate_loop(x0,cycle_times):
    xf = np.ones((nx,))
   

 
    ocp_solver=setup_solver_and_integrator(x0, xf, N_horizon, True)
    
   
    #ocp_solver.set("p", p_value)
    for _ in range(cycle_times):


        ocp_solver.set(0, "lbx", x0[0:4])
        ocp_solver.set(0, "ubx", x0[0:4])
        ocp_solver.set(N_horizon,'y_ref', np.append(xf, [0]))
        
    

        status = ocp_solver.solve()

        if status != 0:
            ocp_solver.print_statistics()
            raise Exception(f'acados returned status {status}.')

        # get solution
        simX = np.zeros((N_horizon+1, nx+1))
        simU = np.zeros((N_horizon, nu))
        for i in range(N_horizon):
            simX[i,:] = ocp_solver.get(i, "x")
            simU[i] = ocp_solver.get(i, "u")
        simX[N_horizon,:] = ocp_solver.get(N_horizon, "x")


        print("acados solved OCP successfully, creating integrator to simulate the solution")

        plt.plot(simU)
        plt.grid()
        plt.show()
        plt.plot(simX)
        plt.grid()
        plt.show()
        x0=simX[-1,:]
        xf_value=np.random.rand(1)*3
        xf=xf_value*np.ones((1,4))




def main():
    x0 = np.array([2.0, 0.0, 2.0, 0.0])
    simulate_loop(x0,2)
if __name__ == "__main__":
    
    main()
