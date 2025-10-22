from utils.parameters import *
from utils.support import multiple_rk4_steps
from MPC_Acados.controller_Acados import Controller_Acados
from controller import Controller
from MPC_Casadi.controller_CasAdi import Controller_CasAdi

C_Cas=Controller_CasAdi(x0_val, x0_init, N, 
              M, params,multiple_rk4_steps)
C_Ac=Controller_Acados(x0_val, N, M, params)

C_Ac.control_loop(1)
print(C_Ac.x0_val[-1])
C_Cas.control_loop(1)
print(C_Cas.x0_val[-1])