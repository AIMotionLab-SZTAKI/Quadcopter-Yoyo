import casadi as ca
import numpy as np
from identification.preprocess_data import get_concave_regions, get_L,get_h,get_collision_indices,find_drop_region,average_z_dots
from measurments_parameters import dt,r0, alpha, m, J, h
import matplotlib.pyplot as plt

def f(x, r0, alpha, m, J, g=9.81, u=0):
    th = x[0]
    th_dot = x[1]
    r = r0 + alpha * th
    I = J + m * r**2
    th_ddot = -m * r * (g + u) / I
    k1 = ca.vertcat(th_dot, th_ddot)
    k2 = ca.vertcat(*(th_dot + dt/2 * k1[0], th_ddot + dt/2 * k1[1]))
    k3 = ca.vertcat(*(th_dot + dt/2 * k2[0], th_ddot + dt/2 * k2[1]))
    k4 = ca.vertcat(*(th_dot + dt * k3[0], th_ddot + dt * k3[1]))
    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
def check_data_fitting(z,x,r0,alpha):

    plt.figure()
    collsion_indicies=get_collision_indices(z)
    L=get_L(z)
    h=get_h(z)
    
    z=z[collsion_indicies[0]:]
    
    x_all=[]
    for x in x:
        x_all.append(z_model(x, L, h, r0, alpha))  # first state corresponds to z

    # Concatenate all regions
    x_all = np.concatenate(x_all)

    plt.plot(z, label="Measured z")
    plt.plot(x_all, label="State x (predicted)")
    plt.legend()
    plt.title("Data Fit")
    plt.xlabel("Sample index")
    plt.ylabel("z / x")
    plt.show()



def simulate_concave_region(x0, r0, alpha, m, J, steps, L,h):
    x = np.array(x0)
    X = []
    Z = []
    for i in range(steps):
        X.append(np.array(x).flatten())  # Convert CasADi DM to numpy array
        z = z_model(x, L, h, r0, alpha)
        Z.append(float(z))
        x = f(x, r0, alpha, m, J)
    X = np.array(X)
    Z = np.array(Z)
    
    return X, Z

def z_model(x, L, h, r0, alpha):
    theta = x[0]
    return h - L + r0 * theta + 0.5 * alpha * theta**2

def theta_model(z, L, h, r0, alpha):
    return (-r0 + np.sqrt(r0**2 - 4*( (h - L - z) * alpha/2)))/ (alpha/2)
def r(theta,r0,alpha):
      return r0+alpha*theta
def fit_parameters(z_list):
  
   
    opti = ca.Opti()
    X = []
    X_all=[]
    # Optimization variables
    alpha_var = opti.variable()
    J_var = opti.variable()

    # Fixed parameters
    r0_var = r0
    m_var = m

    total_error = 0
    for z in z_list:
      
        L = get_L(z)
        h = get_h(z)
      
        X=[]
     
        
        concave_regions = get_concave_regions(z)
      

        
        for region in concave_regions:
                # State trajectory (2 states over K steps)
            x = opti.variable(2, len(region))
        
                # Initial condition
            z0 = region[0]
          
            theta=theta_model(z0, L, h, r0_var, alpha_var)

            opti.subject_to(
                x[0, 0] == theta
            )

           
            for k in range(len(region) - 1):
                    # Current state
                    x_k = x[:, k]
                    z_pred = z_model(x_k, L, h, r0_var, alpha_var)
                    total_error += (region[k] - z_pred) ** 2
                    # Model prediction
                    x_next = f(x_k, r0_var, alpha_var, m_var, J_var)

                    # Dynamics constraint
                    opti.subject_to(x[:, k + 1] == x_next)

            X.append(x)
        X_all.append(X)
            
        # Objective
        opti.minimize(total_error)

        # Initial guesses
        opti.set_initial(alpha_var, alpha)
        opti.set_initial(J_var, J)
        opti.set_initial(x[1,0], 0)
        #opti.set_initial(r0_var, r0)
        #opti.set_initial(m_var, m)

    # Constraints
    opti.subject_to(alpha_var > 1e-6)
    opti.subject_to(J_var > 0)
    #opti.subject_to(r0_var > 0)
    #opti.subject_to(m_var > 0)
    opti.subject_to(J_var < 0.005)
    
 
  

    # Solve
    opti.solver("ipopt", {}, {"print_level": 5})

    try:
        sol = opti.solve()
    except RuntimeError:
        print("Debug values:")
        print("alpha:", opti.debug.value(alpha_var))
        print("J:", opti.debug.value(J_var))
        print("x sample:", opti.debug.value(x[:, 0:3]))
        raise
    X_all = [
    [sol.value(xi) for xi in X_list]
    for X_list in X_all
]
    return  opti.value(alpha_var), m_var,opti.value(J_var), r0_var,X_all
