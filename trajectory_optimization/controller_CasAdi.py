import casadi as ca
from utils.support import visualize_results_casadi, disassemble, interpolation, rk4_step
from trajectory_optimization.controller import Controller
import numpy as np
from utils.parameters import *


class Controller_CasAdi(Controller):
    def __init__(self, x0_val, x0_init, N, params):
        """
        Initialize the CasADi-based MPC controller.

        Args:
            x0_val: Initial state and parameter values
            x0_init: Initial guess for the NLP solver
            N: Prediction horizon length
            params: System and controller parameters
        """
        super().__init__(x0_val, N, params)
        self.x0_init = x0_init                  # Initial guess for the NLP solver
        self.multiple_rk4_steps = rk4_step      # RK4 integration function
        self.dt_old_param = 1000                # Previously optimized time step
        self.u_old_param = np.zeros(N)          # Previously optimized control inputs

    def build_ocp(self):
        """
        Build the optimal control problem (OCP) as a nonlinear program (NLP).

        Returns:
            prob: CasADi NLP problem dictionary
            w: Decision variables
            lbw, ubw: Lower and upper bounds for decision variables
            lbg, ubg: Lower and upper bounds for constraints
        """
        w = []       # Decision variables
        lbw = []     # Lower bounds on decision variables
        ubw = []     # Upper bounds on decision variables
        J = 0        # Objective function

        # Decision variable: discrete time step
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

        # One RK4 integration step
        state_next, L_step = self.multiple_rk4_steps(state, h_ddot, dt)

        # CasADi function for dynamics and stage cost
        F = ca.Function(
            "F",
            [state, h_ddot, dt],
            [state_next, L_step],
            ['state', 'h_ddot', 'dt'],
            ['state_next', 'L_step']
        )

        g = []       # Constraints
        lbg = []     # Lower bounds on constraints
        ubg = []     # Upper bounds on constraints

        # Initial state (fixed)
        state_k = ca.MX.sym('X0', 4)
        w += [state_k]
        lbw += list(self.x0_val[0:-1])
        ubw += list(self.x0_val[0:-1])

        # Main optimization loop over the prediction horizon
        for k in range(self.N):
            # Control input at step k
            h_ddot_k = ca.MX.sym(f'h_ddot_{k}')
            w += [h_ddot_k]
            lbw += [self.U_min]
            ubw += [self.U_max]

            # If the available computation time is limited,
            # enforce the previous control input and fixed dt
            if (k + 0.005) * self.dt_old_param < max_computing_time:
                g += [h_ddot_k - self.u_old_param[k]]
                lbg += [0]
                ubg += [0]

                Fk = F(state_k, h_ddot_k, self.dt_old_param)
                state_k_end = Fk[0]

                # New state variable
                state_k = ca.MX.sym(f'state_{k+1}', 4)
                w += [state_k]
                lbw += [-ca.inf, -ca.inf, -ca.inf, -ca.inf]
                ubw += [ca.inf, ca.inf, ca.inf, ca.inf]

                # Dynamics constraint
                g += [state_k_end - state_k]
                lbg += [0, 0, 0, 0]
                ubg += [0, 0, 0, 0]

            else:
                # Free optimization using variable dt
                Fk = F(state_k, h_ddot_k, dt)
                state_k_end = Fk[0]
                J += Fk[1] 


                state_k = ca.MX.sym(f'state_{k+1}', 4)
                w += [state_k]
                lbw += [0, -ca.inf, self.h_min, -ca.inf]
                ubw += [theta_max+0.01, ca.inf, self.h_max, ca.inf]

                # Dynamics constraint
                g += [state_k_end - state_k]
                lbg += [0, 0, 0, 0]
                ubg += [0, 0, 0, 0]

                # Terminal constraints and terminal cost
                if k == self.N - 1:
                    g += [state_k_end[0], state_k[2] - 1]
                    lbg += [0, -0.01]
                    ubg += [0, 0.01]
                    Q_terminal = 100 * ca.diag(ca.DM([10, 100]))
                    err = (state_k_end - self.x_target)[[1, 3]]
                    J += ca.mtimes([err.T, Q_terminal, err])
        # Assemble the NLP problem
        prob = {'f': J, 'x': ca.vertcat(*w), 'g': ca.vertcat(*g)}
        return prob, w, lbw, ubw, lbg, ubg

    def solve(self):
        """
        Solve the NLP using the IPOPT solver.

        Returns:
            Interpolated optimal height, velocity, and acceleration trajectories
        """
        prob, w, lbw, ubw, lbg, ubg = self.build_ocp()

        # IPOPT solver options
        opts = {
            'ipopt.max_iter': 5000,
            'ipopt.tol': 1e-6,
            'ipopt.print_level': 0,
            'ipopt.acceptable_tol': 1e-5,
            'ipopt.acceptable_obj_change_tol': 1e-4
        }

        solver = ca.nlpsol('solver', 'ipopt', prob, opts)

        sol = solver(x0=self.x0_init, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
        w_opt = sol['x'].full().flatten()

        # Extract solution components
        _, _, h_opt, h_dot_opt, h_ddot_opt, dt_opt = disassemble(w_opt)
        # Update warm start information
        self.x0_init = w_opt
        self.x0_val[-1] = dt_opt
        self.dt_old_param = dt_opt
        self.u_old_param = h_ddot_opt
        
        # Interpolate trajectories
        h_i, h_dot_i, h_ddot_i = interpolation(
            h_opt, h_dot_opt, h_ddot_opt,
            dt_opt, self.dt_old_param, self.N
        )

        return [h_i, h_dot_i, h_ddot_i]

    def control_loop(self, cyclenumber):
        """
        Execute the MPC control loop for a given number of cycles.

        Args:
            cyclenumber: Number of MPC iterations
        """
        w_all = []
        dt_opt_all = []
        u_all = []

        for _ in range(cyclenumber):
            prob, w, lbw, ubw, lbg, ubg = self.build_ocp()
            solver = ca.nlpsol('solver', 'ipopt', prob)

            sol = solver(x0=self.x0_init, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
            w_opt = sol['x'].full().flatten()
            w_all.append(w_opt)

            # Update current state for the next MPC iteration
            self.x0_val[0] = w_opt[-4]
            self.x0_val[1] = w_opt[-3] * -self.beta
            self.x0_val[2] = w_opt[-2]
            self.x0_val[3] = w_opt[-1]
            self.x0_val[4] = w_opt[0]   # Optimized dt
            
            self.x0_init = w_opt

            # Extract optimized values
            theta_opt, theta_dot_opt, h_opt, h_dot_opt, h_ddot_opt, dt_opt = disassemble(w_opt)
            dt_opt_all.append(dt_opt.item())
            self.dt_old_param = dt_opt
            self.u_old_param = h_ddot_opt
            u_all.append(h_ddot_opt)
                      
        # Concatenate results from all cycles
        w_cat = np.concatenate(w_all)
        u_cat = np.concatenate(u_all)
        dt_opt_cat = np.array(dt_opt_all)

        # Total simulated time
        Tf = sum([N * dt for dt in dt_opt_cat])

        # Visualization
        visualize_results_casadi(
            w_cat,
            N * cyclenumber,
            cyclenumber,
            Tf,
            dt_opt_cat,
            u_cat
        )
