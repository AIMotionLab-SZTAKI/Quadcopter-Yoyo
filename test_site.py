from utils.parameters import *
from trajectory_optimization.controller_Acados import Controller_Acados
from trajectory_optimization.controller_CasAdi import Controller_CasAdi
from identification.preprocess_data import load_csv_series,compute_h,compute_L
from state_estimation.kalman_filter import EKF
from identification.model_fitting import fit_parameters,closed_loop_validation,open_loop_validation
from identification.collect_data import collect_data

# ------------------------------------------------------------------
# Main entry point for running the MPC controller
# ------------------------------------------------------------------

# Instantiate the CasADi-based MPC controller
# (currently disabled, can be enabled for comparison)
C_Cas = Controller_CasAdi(x0_val, x0_init, N, params)

# Instantiate the ACADOS-based MPC controller
C_Ac = Controller_Acados(x0_val, N, params)

# Run the MPC control loop for a given number of cycles
# Each cycle solves one optimal control problem and updates the system state
#C_Cas.control_loop(5)


# Run the CasADi-based controller (optional, currently disabled)
#C_Ac.control_loop(10)




z=load_csv_series(measurments) 
   

Z_list=[z[0]]
alpha, m,J, r0, beta_m, beta_b = fit_parameters(Z_list)
print(alpha,J,beta_m,beta_b)
z=load_csv_series("mesurments/data/")
for i in range(len(z)):
    closed_loop_validation(z[i],alpha,m,J,r0,beta_m,beta_b)



#h=compute_h(z[5])
#L=compute_L(z [5])

#f=EKF(r0,alpha,m,J,L,h,dt_optitrack,beta_m,beta_b)
#f.plot_ekf_results(z[0])
#f.plot_ekf_results(z[4])
#collect_data()