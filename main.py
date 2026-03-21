
from identification.preprocess_data import plot_all_measurements,get_z,get_collision_indices
from identification.model_fitting import fit_parameters,check_data_fitting
def main():
    z=get_z("mesurments/data/") 
    Z_list = z[0:8]

    alpha, m,J, r0, X = fit_parameters(Z_list)

    for i, z_i in enumerate(Z_list):
        check_data_fitting(z_i, X[i], r0, alpha)
    #plot_all_measurements("mesurments/data/")
    
    print(alpha,J)
if __name__ == "__main__":
    main()