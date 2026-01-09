from utils.parameters import *
from MPC_Acados.controller_Acados import Controller_Acados
from controller import Controller
from MPC_Casadi.controller_CasAdi import Controller_CasAdi

# ------------------------------------------------------------------
# Main entry point for running the MPC controller
# ------------------------------------------------------------------

# Instantiate the CasADi-based MPC controller
# (currently disabled, can be enabled for comparison)
# C_Cas = Controller_CasAdi(x0_val, x0_init, N, params)

# Instantiate the ACADOS-based MPC controller
C_Ac = Controller_Acados(x0_val, N, params)

# Run the MPC control loop for a given number of cycles
# Each cycle solves one optimal control problem and updates the system state
C_Ac.control_loop(10)

# Run the CasADi-based controller (optional, currently disabled)
# C_Cas.control_loop(10)
