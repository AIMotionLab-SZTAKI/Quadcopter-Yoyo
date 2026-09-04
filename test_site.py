# ================================================================
# 0) IMPORTS
# ================================================================
from utils.parameters import *
from trajectory_optimization.controller_Acados import Controller_Acados
from trajectory_optimization.controller_CasAdi import Controller_CasAdi
from identification.preprocess_data import load_csv_identification, load_csv_flight,find_drop_region, get_final_index, compute_L, compute_h,plot_measurement
from state_estimation.kalman_filter import EKF
from identification.model_fitting import fit_parameters, open_loop_validation
from identification.collect_data import measure_data
import matplotlib.pyplot as plt
from utils.parameters import dt_optitrack as dt
from identification.dynamics import compute_theta
# ================================================================
# 1) CONTROLLER INSTANTIATION BLOCKS
# ================================================================
# --- 1A: CasADi controller (optional) ---
#C_Cas = Controller_CasAdi(x0_val, x0_init, N, params)

# --- 1B: ACADOS controller (main) ---
C_Ac = Controller_Acados(x0_val, N, params)

# ================================================================
# 2) RUN CONTROL LOOPS (OPTIONAL)
# ================================================================

# --- 2A: Run CasADi control loop ---
#C_Cas.control_loop(10)

# --- 2B: Run ACADOS control loop ---
C_Ac.control_loop(10,x0_val)


# ================================================================
# 3) MEASUREMENTS
# ================================================================

#measure_data()


# ================================================================
# 4) LOAD MEASUREMENTS
# ================================================================

# --- 4A: Load measurement CSV series ---
#z = load_csv_identification(measurments_identification)
#plot_measurement(z[1])

#Z_list = [z[0]]

# ================================================================
# 5) IDENTIFICATION BLOCKS
# ================================================================

# --- 5A: Fit parameters from measurement data ---
#alpha, m, J, r0, beta = fit_parameters(Z_list)
#print(alpha,m,J,r0,beta)
#open_loop_validation(z[1], alpha, m, J, r0, beta)
# --- 4B: Compute L and h from measurement ---
#L = compute_L(z[1])
#h = compute_h(z[1])

# --- 5C: EKF estimation, only theta dynmaics---
#h_meas=np.ones(len(z[1]))*h
#h_ddot=np.zeros(len(z[1]))
#theta0 = compute_theta(z[1][0], L, h, r0, alpha)
#theta_dot0 =  0
#h0 = h_meas[0]
#h_dot0 = 0.0

#x = np.array([theta0, theta_dot0, h0, h_dot0])
#f = EKF(r0, alpha, m, J, L, dt, beta,x)

#f.plot_ekf_results_identification(z[1],h_meas,h_ddot)

# --- 5D: EKF estimation, only flight dynmaics---
#z_meas,h_meas,h_ddot =load_csv_flight(measurments_flight)

#f = EKF(r0, alpha, m, J, L, dt, beta,x0=np.array([100, 0 , h_meas[0], 0]))

#f.plot_ekf_results_flight(z_meas,h_meas,h_ddot)
# ================================================================
# 5) LOAD BETAS
# ================================================================

# --- 5A: Load beta statistics ---
stats, betas, types = get_betas("./measurements/identification/betas")


# ================================================================
# 6) SOLVE ONE MPC TRAJECTORY
# ================================================================

# --- 6A: Instantiate ACADOS controller ---
#C_Ac = Controller_Acados(x0_val, N, params)

# --- 6B: Solve one trajectory ---
C_Ac.control_loop(50,x0_val[0:4],True,0.81,0.75,0.9)