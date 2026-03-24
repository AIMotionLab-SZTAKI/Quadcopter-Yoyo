
from identification.preprocess_data import load_csv_series
from identification.model_fitting import fit_parameters,check_data_fitting,f,create_F_function,create_H_function
from state_estimation.kalman_filter import EKF,plot_ekf_results
from identification.preprocess_data import compute_h,compute_L,plot_all_measurements,plot_measurement,get_concave_regions
from utils.measurments_parameters import *
from identification.dynamics import beta
def main():
    
    z=load_csv_series("mesurments/data/") 
    Z_list = [z[8]]
   
    # parameters
    alpha, m,J, r0, X,Theta_neg,Theta_pos = fit_parameters(Z_list)
    for i, z_i in enumerate(Z_list):
        check_data_fitting(z_i, X[i], r0, alpha)

    beta(Theta_neg,Theta_pos)
    measurment=z[2][:]
    L=compute_L(measurment)
    h=compute_h(measurment)
    
    f=EKF(r0, alpha, m, J, L, h, dt)
    plot_ekf_results(f,measurment)


  
    
    #plot_all_measurements("mesurments/data/",0)
    
    #print(alpha,J,m,r0)
if __name__ == "__main__":
    main()