from utils.parameters import *
from trajectory_optimization.controller_Acados import Controller_Acados
from trajectory_optimization.controller_CasAdi import Controller_CasAdi
from identification.preprocess_data import load_csv_series,compute_h,compute_L,plot_beta_histogram
from state_estimation.kalman_filter import EKF
from identification.model_fitting import fit_parameters,closed_loop_validation
from identification.collect_data import collect_data,save_betas
import matplotlib.pyplot as plt
# ------------------------------------------------------------------
# Main entry point for running the MPC controller
# ------------------------------------------------------------------

# Instantiate the CasADi-based MPC controller
# (currently disabled, can be enabled for comparison)
#C_Cas = Controller_CasAdi(x0_val, x0_init, N, params)

# Instantiate the ACADOS-based MPC controller


# Run the MPC control loop for a given number of cycles
# Each cycle solves one optimal control problem and updates the system state
#C_Cas.control_loop(5)



# Run the CasADi-based controller (optional, currently disabled)

#z=load_csv_series(measurments) 

#Z_list=[z[5],z[4]]
#alpha, m,J, r0, beta_m, beta_b = fit_parameters(Z_list)
#print(alpha,m,J,r0,beta_m,beta_b)
C_Ac = Controller_Acados(x0_val, N, params)

#C_Ac.control_loop(10,x0_val[0:4],False)
#plot_beta_histogram()
C_Ac.control_loop(10,x0_val[0:4],False)
C_Ac.control_loop(10,x0_val[0:4],True,stats['beta_avg'],stats['beta_min'],stats['beta_max'])
C_Ac.trajectories(10,10,x0_val[0:4],stats['beta_avg'],stats['beta_min'],stats['beta_max'])
# Jegyzet
# Egy trajektória alpha, J
# Leírva progress