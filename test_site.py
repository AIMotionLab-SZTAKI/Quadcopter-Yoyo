from utils.parameters import *
from trajectory_optimization.controller_Acados import Controller_Acados
from trajectory_optimization.controller_CasAdi import Controller_CasAdi
from identification.preprocess_data import load_csv_series,find_drop_region,get_final_index,compute_L,compute_h
from state_estimation.kalman_filter import EKF
from identification.model_fitting import fit_parameters,closed_loop_validation,open_loop_validation
from identification.collect_data import collect_data,save_betas
import matplotlib.pyplot as plt
from utils.parameters import dt_optitrack as dt

# ------------------------------------------------------------------
# Main entry point for running the MPC controller
# ------------------------------------------------------------------

# Instantiate the CasADi-based MPC controller
# (currently disabled, can be enabled for comparison)
#C_Cas = Controller_CasAdi(x0_val, x0_init, N, params)

# Instantiate the ACADOS-based MPC controller


# Run the MPC control loop for a given number of cycles
# Each cycle solves one optimal control problem and updates the system state
#C_Cas.control_loop(10)



# Run the CasADi-based controller (optional, currently disabled)

z=load_csv_series(measurments) 
Z_list=[z[0],z[1],z[2],z[3],z[4]]


alpha, m,J, r0, beta = fit_parameters(Z_list)
L = compute_L(z[5])
h = compute_h(z[5])
f=EKF(r0, alpha, m, J, L, h, dt, beta)
f.plot_ekf_results(z[5])
'''
C_Ac = Controller_Acados(x0_val, N, params)
stats, betas,types=get_betas("/home/tomi/AIMotionLab-Virtual/scripts/drone yoyo/mesurments/betas")
C_Ac.control_loop(20,x0_val[0:4],True,stats['beta_avg'],stats['beta_min'],stats['beta_max'])
'''
#C_Ac.trajectories(20,50,x0_val[0:4],stats['beta_avg'],stats['beta_min'],stats['beta_max'])
