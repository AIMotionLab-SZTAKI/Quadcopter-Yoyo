import casadi as ca
from utils.support import visualize_results_casadi,disassemble,interpolation,rk4_step
from controller import Controller
import numpy as np
from utils.parameters import *
class Controller_CasAdi(Controller):
    def __init__(self, x0_val, x0_init, N, params):
        """
        Initialize the CasADi-based controller.
        """
        super().__init__(x0_val, N, params)
        self.x0_init = x0_init                      # Initial guess for the NLP solver
        self.multiple_rk4_steps = rk4_step  # Function that computes RK4 steps for system dynamics
        self.dt_old_param=1000
        self.u_old_param=np.zeros(N)
    def build_ocp(self):
        """
        Build the Nonlinear Programming (NLP) problem using CasADi.
        Returns:
            prob: NLP problem dictionary
            w: decision variables list
            lbw, ubw: lower and upper bounds on decision variables
            lbg, ubg: lower and upper bounds on constraints
        """
        w = []      # List of decision variables
        lbw = []    # Lower bounds on w
        ubw = []    # Upper bounds on w
        J = 0       # Objective function

        # Decision variable for discrete timestep
        dt = ca.MX.sym("dt")
        w += [dt]
        lbw += [self.dt_min]
        ubw += [self.dt_max]

        # State variables
        theta = ca.MX.sym("theta")
        theta_dot = ca.MX.sym("theta_dot")
        h = ca.MX.sym("h")
        h_dot = ca.MX.sym("h_dot")
        h_ddot = ca.MX.sym("h_ddot")  # Control input

        state = ca.vertcat(theta, theta_dot, h, h_dot)
        state_next, L_step = self.multiple_rk4_steps(state, h_ddot, dt)

        # Create CasADi function for system dynamics and cost increment
        F = ca.Function("F",
                        [state, h_ddot, dt],
                        [state_next, L_step],
                        ['state', 'h_ddot', 'dt'],
                        ['state_next', 'L_step'])

        g = []      # Constraint list
        lbg = []    # Lower bounds on constraints
        ubg = []    # Upper bounds on constraints

        # Initial state
        state_k = ca.MX.sym('X0', 4)
        w += [state_k]
        lbw += list(self.x0_val[0:-1])
        ubw += list(self.x0_val[0:-1])
        # Main optimization loop
        for k in range(self.N):
            # Decision variable for control input
            h_ddot_k = ca.MX.sym(f'h_ddot_{k}')
            w += [h_ddot_k]
            lbw += [self.U_min]
            ubw += [self.U_max]
            if (k+(0.005))*self.dt_old_param<max_computing_time:
                g += [h_ddot_k - self.u_old_param[k]]
                lbg += [0]
                ubg += [0]
                Fk = F(state_k, h_ddot_k, self.dt_old_param)
                state_k_end = Fk[0]

                # New state variable for the next step
                state_k = ca.MX.sym(f'state_{k+1}', 4)
                w += [state_k]
                lbw += [-ca.inf, -ca.inf, -ca.inf, -ca.inf]
                ubw += [ca.inf, ca.inf, ca.inf, ca.inf]

                # Dynamics equality constraint: next state must match RK4 prediction
                g += [state_k_end - state_k]
                lbg += [0, 0, 0, 0]
                ubg += [0, 0, 0, 0]

                

            else:
                # Evaluate dynamics and incremental cost

                Fk = F(state_k, h_ddot_k, dt)
                state_k_end = Fk[0]
                J += Fk[1]

                    # New state variable for the next step
                state_k = ca.MX.sym(f'state_{k+1}', 4)
                w += [state_k]
                lbw += [0, -ca.inf, self.h_min, -ca.inf]
                ubw += [105, ca.inf, self.h_max, ca.inf]

            

                # Dynamics equality constraint: next state must match RK4 prediction
                g += [state_k_end - state_k]
                lbg += [0, 0, 0, 0]
                ubg += [0, 0, 0, 0]
                
            

                    # Terminal cost on last step
                if k == self.N - 1:
                        
                        g += [state_k_end[0],state_k[2]-1]
                        lbg += [0,0]
                        ubg += [0,0]

                        
                        Q_terminal = 100*ca.diag(ca.DM([10, 100]))
                        err = (state_k_end - self.x_target)[[1, 3]]
                        J +=  ca.mtimes([err.T, Q_terminal, err])
                    

        # Build NLP problem dictionary
        prob = {'f': J, 'x': ca.vertcat(*w), 'g': ca.vertcat(*g)}
        return prob, w, lbw, ubw, lbg, ubg

    def solve(self):
        """
        Solve the NLP using CasADi's IPOPT solver.
        Returns:
            w_opt: optimal decision variables
        """
        # Build NLP problem
        prob, w, lbw, ubw, lbg, ubg = self.build_ocp()

        # Solver options
        opts = {
            'ipopt.max_iter': 5000,      # maximum number of iterations
            'ipopt.tol': 1e-6,           # convergence tolerance
            'ipopt.print_level': 0,      # verbosity
            # additional options:
            'ipopt.acceptable_tol': 1e-5,
            'ipopt.acceptable_obj_change_tol': 1e-4
        }

        # Create solver
        solver = ca.nlpsol('solver', 'ipopt', prob, opts)

        # Solve
        sol = solver(x0=self.x0_init, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
        w_opt = sol['x'].full().flatten()
        [_,_,h_opt,h_dot_opt,h_ddot_opt,dt_opt]=disassemble(w_opt)    
        self.x0_init=w_opt # Initialize the problem with the solution
        self.x0_val[-1]=dt_opt
        self.dt_old_param=dt_opt
        self.u_old_param=h_ddot_opt
        [h_opt_interp,h_dot_opt_interp,h_ddot_opt_interp]=interpolation(h_opt,h_dot_opt,h_ddot_opt,dt_opt,self.dt_old_param,self.N)
        return [h_opt_interp,h_dot_opt_interp,h_ddot_opt_interp]

    def control_loop(self, cyclenumber):
        """
        Execute the MPC control loop for a given number of cycles.
        Args:
            cyclenumber: number of iterations to run the MPC loop
        """
        w_all = []
        dt_opt_all = []  # dt_opt értékek gyűjtése
        u_all = []       # opcionális: h_ddot gyűjtése, ha vizualizálni akarjuk

        for _ in range(cyclenumber):
            # Solve the optimization problem
            prob, w, lbw, ubw, lbg, ubg = self.build_ocp()

            # Create IPOPT solver
            solver = ca.nlpsol('solver', 'ipopt', prob)

            # Solve NLP with initial guess and bounds
            sol = solver(x0=self.x0_init, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)

            w_opt = sol['x'].full().flatten()
            w_all.append(w_opt)

            # Update current state for the next iteration
            self.x0_val[0] = w_opt[-4]
            self.x0_val[1] = w_opt[-3] * -self.beta
            self.x0_val[2] = w_opt[-2]
            self.x0_val[3] = w_opt[-1]
            self.x0_val[4] = w_opt[0]  # dt_opt
            self.x0_init = w_opt       # Initialize the problem with the solution

            # Disassemble solution to get states, controls, dt_opt
            _, _, h_opt, h_dot_opt, h_ddot_opt, dt_opt = disassemble(w_opt)

            dt_opt_all.append(dt_opt.item())  # 1D float érték
            self.dt_old_param = dt_opt
            self.u_old_param = h_ddot_opt
            u_all.append(h_ddot_opt)
            print(x0_val)

        # Concatenate all cycles
        w_cat = np.concatenate(w_all)
        u_cat = np.concatenate(u_all)
        dt_opt_cat = np.array(dt_opt_all)  # 1D tömb

        # Total time: összeg az összes ciklus dt_opt-jéből
        Tf = sum([N * dt for dt in dt_opt_cat])

        # Visualize with CasADi version (mpc_times automatikusan kezeli dt_opt_cat-t)
        visualize_results_casadi(w_cat, N * cyclenumber, cyclenumber, Tf, dt_opt_cat, u_cat)

    

