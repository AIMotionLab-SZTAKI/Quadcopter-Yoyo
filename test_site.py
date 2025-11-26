from utils.parameters import *
from MPC_Acados.controller_Acados import Controller_Acados
from controller import Controller
from MPC_Casadi.controller_CasAdi import Controller_CasAdi

C_Cas=Controller_CasAdi(x0_val, x0_init, N, params)
C_Ac=Controller_Acados(x0_val, N, params)
#C_Ac.control_loop(5)
C_Cas.control_loop(5)
