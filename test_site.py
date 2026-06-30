# ================================================================
# 0) IMPORTS
# ================================================================
from utils.parameters import *
from trajectory_optimization.controller_Acados import Controller_Acados
from trajectory_optimization.controller_CasAdi import Controller_CasAdi
from identification.preprocess_data import load_csv_series, find_drop_region, get_final_index, compute_L, compute_h
from state_estimation.kalman_filter import EKF
from identification.model_fitting import fit_parameters, closed_loop_validation, open_loop_validation
from identification.collect_data import collect_data, save_betas
import matplotlib.pyplot as plt
from utils.parameters import dt_optitrack as dt

# ================================================================
# 1) CONTROLLER INSTANTIATION BLOCKS
# ================================================================

# --- 1A: CasADi controller (optional) ---
#C_Cas = Controller_CasAdi(x0_val, x0_init, N, params)

# --- 1B: ACADOS controller (main) ---
#C_Ac = Controller_Acados(x0_val, N, params)


# ================================================================
# 2) RUN CONTROL LOOPS (OPTIONAL)
# ================================================================

# --- 2A: Run CasADi control loop ---
#C_Cas.control_loop(10)

# --- 2B: Run ACADOS control loop ---
#C_Ac.control_loop(10)


# ================================================================
# 3) LOAD MEASUREMENTS
# ================================================================

# --- 3A: Load measurement CSV series ---
#z = load_csv_series(measurments)
#Z_list = [z[0], z[1], z[2], z[3], z[4]]


# ================================================================
# 4) IDENTIFICATION BLOCKS
# ================================================================

# --- 4A: Fit parameters from measurement data ---
#alpha, m, J, r0, beta = fit_parameters(Z_list)

# --- 4B: Compute L and h from measurement ---
#L = compute_L(z[5])
#h = compute_h(z[5])

# --- 4C: EKF estimation ---
#f = EKF(r0, alpha, m, J, L, h, dt, beta)
#f.plot_ekf_results(z[5])


# ================================================================
# 5) LOAD BETAS
# ================================================================

# --- 5A: Load beta statistics ---
stats, betas, types = get_betas("/home/tomi/AIMotionLab-Virtual/scripts/drone yoyo/mesurments/betas")


# ================================================================
# 6) SOLVE ONE MPC TRAJECTORY
# ================================================================

# --- 6A: Instantiate ACADOS controller ---
C_Ac = Controller_Acados(x0_val, N, params)

# --- 6B: Solve one trajectory ---
C_Ac.control_loop(50,x0_val[0:4],True,stats['beta_avg'],stats['beta_min'],stats['beta_max'])



