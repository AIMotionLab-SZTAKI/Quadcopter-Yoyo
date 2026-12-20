import copy
import os

from acados_template import AcadosOcpSolver

from trajectory_optimization.controller_Acados import Controller_Acados
from utils.parameters import *
from utils.support import (
    get_x_u_traj,
    interpolation,
    ocp_node_dts,
    rk4_step_CasADi,
    yoyo_height,
)

import matplotlib.pyplot as plt
import numpy as np

DT_SAMPLE = 0.001      # Sampling time of the returned plans and of the simulated plant [s]
DT_OLD_NO_HOLD = 1000  # With this dt_old the activation in create_model is 1 at every node,
                       # so the OCP has no hold phase (same as the first cycle of Controller_Acados)


class Controller_Acados_ShrinkingHorizon(Controller_Acados):
    """
    Shrinking-horizon version of Controller_Acados.

    Impact: the OCP is solved with N nodes exactly as by Controller_Acados.
    In the first period there is no previous solution, so no computational
    delay. Later the inputs of the first max_computing_time are fixed to the
    solution of the previous impact (u_old_param, dt_old_param). The re-plans
    do not change these.

    Re-plan: the same OCP (same cost, constraints and free dt) from the
    current state, without computational delay, with a few SQP_RTI
    iterations. As many nodes are left out as the elapsed time of the
    running plan touches, so the node density stays nearly constant until
    the impact. The elapsed time is not a whole number of nodes in general,
    so the warm start is the running plan interpolated in time from the
    elapsed time on. The impact time is optimized again by every solve.
    """

    def __init__(self, x0_val, N, params, W_e=None, rti_iterations=2):
        """
        Args:
            x0_val: Initial state and parameter values
            N: Number of nodes at the impacts
            params: System parameters
            W_e: Terminal weight of all solvers (5x5), None keeps the one of
                Controller_Acados.formulate_ocp
            rti_iterations: SQP_RTI iterations (QP solves) per re-plan. With
                only one, a few percent of the simulations with model mismatch
                stopped: one QP does not always follow the change of dt
        """
        super().__init__(x0_val, N, params)
        self.rti_iterations = rti_iterations
        if W_e is not None:
            self.ocp_solver.cost_set(N, "W", W_e)
        # Number of nodes -> solver. All are created here, none during a flight
        self._solvers = self._build_replan_solvers(W_e)
        self.plan = None        # Latest solved plan
        self.n_hold = 0         # Nodes of the hold phase of the latest impact solve

    # ------------------------------------------------------------
    # Solvers
    # ------------------------------------------------------------
    def _build_replan_solvers(self, W_e):
        # Same OCP, its own name and code directory, so the solver of the
        # impacts is not overwritten. The code is generated and compiled once,
        # the shorter horizons use it with fewer nodes
        ocp = self.formulate_ocp()
        ocp.model.name = "yoyo_model_replan"
        # dt is bounded at the first node too (needed when only one node is left).
        # Do not mark the other four as equalities (idxbxe_0): with that HPIPM
        # fails on some feasible QPs (status 4)
        ocp.constraints.idxbx_0 = np.arange(5)
        ocp.constraints.lbx_0 = np.append(x0_val[:4], dt_min)
        ocp.constraints.ubx_0 = np.append(x0_val[:4], dt_max)
        if W_e is not None:
            ocp.cost.W_e = np.asarray(W_e, dtype=float)
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.code_gen_options.code_export_directory = os.path.abspath(
            os.path.join("c_generated_code", "replan"))
        json_file = os.path.abspath("yoyo_model_replan_ocp.json")

        AcadosOcpSolver(ocp, json_file=json_file, verbose=False)
        solvers = {}
        for n in range(1, self.N):
            solvers[n] = AcadosOcpSolver(copy.deepcopy(ocp), json_file=json_file,
                                         generate=False, build=False, verbose=False)
            solvers[n].set_new_time_steps(np.ones(n))   # the model is already scaled with dt
        return solvers

    def reset(self, x0):
        """
        Reset the controller state, including the solver iterates.
        """
        super().reset(x0)
        self.ocp_solver.reset()
        self.plan = None
        self.n_hold = 0

    # ------------------------------------------------------------
    # Solves
    # ------------------------------------------------------------
    def _make_plan(self, pos, vel, acc, simX, U, t_nodes, solve_time):
        # Yoyo as the controller predicts it, on the same grid as pos, vel, acc
        t_samples = np.arange(len(pos)) * DT_SAMPLE
        return {
            "pos": pos,
            "vel": vel,
            "acc": acc,
            "theta": np.interp(t_samples, t_nodes, simX[:, 0]),
            "theta_dot": np.interp(t_samples, t_nodes, simX[:, 1]),
            "T": t_nodes[-1],
            "t_nodes": t_nodes,
            "dt_opt": simX[0, -1],
            "solve_time": solve_time,
            "X": simX,
            "U": np.asarray(U, dtype=float).ravel(),
        }

    def _solve_impact(self, x0):
        # Controller_Acados.solve() unchanged: it uses and then updates
        # dt_old_param / u_old_param, the hold phase of the next impact
        dt_old = self.dt_old_param
        self.x0_val = np.asarray(x0, dtype=float)
        pos, vel, acc = Controller_Acados.solve(self)

        simX = self.x_init
        dts, hold = ocp_node_dts(self.N, dt_old, simX[0, -1])
        t_nodes = np.concatenate([[0.0], np.cumsum(dts)])
        plan = self._make_plan(pos, vel, acc, simX, self.u_old_param, t_nodes,
                               self.ocp_solver.get_stats("time_tot"))
        self.n_hold = int(np.sum(hold))
        return plan

    def _solve_replan(self, x0, t_offset):
        # Nodes of the running plan touched by the elapsed time t_offset,
        # also the one it is in. These are left out of the new horizon
        t_old = self.plan["t_nodes"]
        n_passed = max(1, int(np.searchsorted(t_old, t_offset - 1e-9)))
        n = len(self.plan["U"]) - n_passed
        if n < 1:
            raise ValueError("The horizon is empty.")
        solver = self._solvers[n]
        solver.set(0, "lbx", np.append(x0, dt_min))
        solver.set(0, "ubx", np.append(x0, dt_max))

        # Warm start: the rest of the running plan, resampled on the new grid
        dt_guess = np.clip((self.plan["T"] - t_offset) / n, dt_min, dt_max)
        t_new = t_offset + np.arange(n + 1) * dt_guess
        X = np.column_stack([np.interp(t_new, t_old, self.plan["X"][:, i]) for i in range(4)]
                            + [np.full(n + 1, dt_guess)])
        X[0, :4] = x0
        idx = np.searchsorted(t_old, t_new[:-1] + 1e-9, side="right") - 1
        U = self.plan["U"][np.clip(idx, 0, len(self.plan["U"]) - 1)]
        for i in range(n):
            solver.set(i, "x", X[i])
            solver.set(i, "u", np.array([U[i]]))
            solver.set(i, "p", np.array([i, 0.0, DT_OLD_NO_HOLD]))
        solver.set(n, "x", X[n])

        solve_time = 0.0
        for _ in range(self.rti_iterations):
            status = solver.solve()
            solve_time += solver.get_stats("time_tot")
            if status != 0:
                solver.reset()   # the iterate may contain NaNs
                raise Exception(f"ACADOS returned status {status}.")

        simX, simU, _ = get_x_u_traj(solver, n)
        u, dt = simU[:, 0], simX[0, -1]
        pos, vel, acc = interpolation(simX[:, 2], simX[:, 3], u, dt, DT_OLD_NO_HOLD, DT_SAMPLE)
        return self._make_plan(pos, vel, acc, simX, u, np.arange(n + 1) * dt, solve_time)

    def solve_from(self, x0, t_offset=None):
        """
        One OCP solve until the next impact.

        Args:
            x0: [theta, theta_dot, h, h_dot] (an extra dt entry is ignored)
            t_offset: None at an impact (Controller_Acados.solve() with its
                hold phase), at a re-plan the time elapsed in the latest plan
                when x0 was taken (the nodes it touches are left out, no
                hold phase)

        Returns:
            dict with pos, vel, acc (DT_SAMPLE apart, starting at x0), T,
            t_nodes, dt_opt, solve_time and the node trajectories X, U
        """
        x0 = np.asarray(x0, dtype=float)[:4]
        if t_offset is None:
            self.plan = self._solve_impact(x0)
        else:
            self.plan = self._solve_replan(x0, t_offset)
        return self.plan

    def control_loop(
        self,
        cycle_times,
        x0,
        robust: bool = False,
        beta_avg: float = None,
        beta_min: float = None,
        beta_max: float = None,
        plot: bool = True,
        replan_period: float = 0.1,
        min_remaining_time: float = 0.2,
        max_cycle_time: float = 3.0,
        filename: str = None
    ):
        """
        Closed-loop simulation with impacts detected on the simulated yoyo.

        The drone tracks the plan perfectly. The yoyo is integrated on a
        DT_SAMPLE grid and the impact happens when theta reaches 0 while
        unwinding, so it can differ from the end of the plan. The controller
        gets -beta_avg * theta_dot at an impact (as the EKF) and the simulated
        state at the re-plans.

        Args:
            cycle_times: Number of impacts to simulate
            robust: Whether to run with model mismatch
            beta_avg: Average beta (used for the OCP state update)
            beta_min, beta_max: Range for the real system beta (robust mode)
            replan_period: Time between the solves inside a period [s], on
                the DT_SAMPLE grid. The first re-plan is after the hold phase
                of the impact solve. None gives one solve per period
            min_remaining_time: No re-plan when the planned impact is closer [s]
            max_cycle_time: The simulation stops if no impact happens for this long [s]
            filename: Output of the plot

        Returns:
            log dict (see the end of the function)
        """
        self.reset(x0)
        self.B = []

        J_sim, alpha_sim, beta_used = J, alpha, beta
        if robust:
            J_sim = np.random.uniform(J_mean - J_e, J_mean + J_e)
            alpha_sim = np.random.uniform(alpha_mean - alpha_e, alpha_mean + alpha_e)
            beta_used = beta_avg
        max_steps = int(round(max_cycle_time / DT_SAMPLE))

        x = np.array(x0[:4], dtype=float)   # simulated state
        x_ctrl = x.copy()                   # state given to the OCP at an impact
        t = 0.0

        log = {
            "t": [], "x": [], "x_plan": [], "u": [],
            "t_impacts": [], "theta_dot_impacts": [], "h_impacts": [], "h_dot_impacts": [],
            "T_planned": [], "T_real": [], "n_nodes": [],
            "t_replans": [], "solve_times": [], "failed_replans": 0,
            "impact_failure": None,
            "replan_period": replan_period, "robust": robust,
        }

        for cycle in range(cycle_times):
            beta_real = np.random.uniform(beta_min, beta_max) if robust else beta
            self.B.append(beta_real)

            try:
                plan = self.solve_from(x_ctrl)
            except Exception as e:
                # In a flight this is an emergency landing
                log["impact_failure"] = (t, str(e), x_ctrl.copy())
                print(f"Impact solve failed at t={t:.3f}s, stopping the simulation: {e}")
                break
            log["solve_times"].append(plan["solve_time"])
            log["T_planned"].append(plan["T"])

            # Samples of the running plan at the next re-plan
            k_period = None if replan_period is None else max(1, int(round(replan_period / DT_SAMPLE)))
            if k_period is not None:
                k_next = max(k_period, int(np.ceil(plan["t_nodes"][self.n_hold] / DT_SAMPLE - 1e-9)))

            k_plan = 0      # samples elapsed in the running plan
            impact = False

            for k_cycle in range(max_steps):
                if (k_period is not None and k_plan == k_next
                        and plan["T"] - k_plan * DT_SAMPLE > min_remaining_time):
                    k_next += k_period
                    try:
                        plan = self.solve_from(x, k_plan * DT_SAMPLE)
                        k_plan, k_next = 0, k_period
                        log["t_replans"].append(t)
                        log["n_nodes"].append(len(plan["U"]))
                        log["solve_times"].append(plan["solve_time"])
                    except Exception as e:
                        log["failed_replans"] += 1
                        print(f"Re-plan failed at t={t:.3f}s, keeping the running plan: {e}")

                # After the end of the plan the drone keeps its velocity
                # and the controller has no prediction
                if k_plan < len(plan["acc"]):
                    u = plan["acc"][k_plan]
                    x_plan = [plan["theta"][k_plan], plan["theta_dot"][k_plan], plan["pos"][k_plan]]
                else:
                    u = 0.0
                    x_plan = [np.nan, np.nan, np.nan]

                log["t"].append(t)
                log["x"].append(x.copy())
                log["x_plan"].append(x_plan)
                log["u"].append(u)

                x_next, _ = rk4_step_CasADi(x, float(u), DT_SAMPLE, J_sim, alpha_sim)
                x = np.array(x_next).flatten()
                t += DT_SAMPLE
                k_plan += 1

                if x[0] <= 0 and x[1] < 0:
                    impact = True
                    break

            if not impact:
                print(f"No impact in cycle {cycle} for {max_cycle_time} s, stopping the simulation.")
                break

            log["t_impacts"].append(t)
            log["theta_dot_impacts"].append(x[1])
            log["h_impacts"].append(x[2])
            log["h_dot_impacts"].append(x[3])
            log["T_real"].append((k_cycle + 1) * DT_SAMPLE)

            x_ctrl = np.array([x[0], -beta_used * x[1], x[2], x[3]])
            x[1] = -beta_real * x[1]

        log = {key: np.array(v) if isinstance(v, list) else v for key, v in log.items()}
        if plot:
            plot_shrinking_horizon(log, filename)
        return log


def print_metrics(log, label=""):
    """
    Errors at the impacts with respect to the OCP terminal target. The first
    impact is left out of the errors: it comes from the release from rest.
    """
    theta_dot_err = log["theta_dot_impacts"][1:] - theta_dot_ref
    h_err = log["h_impacts"][1:] - h_ref
    n_impacts = len(log["t_impacts"])

    print(f"\n--- {label} ---")
    print(f"impacts:                 {n_impacts}")
    if log["impact_failure"] is not None:
        print(f"IMPACT SOLVE FAILED:     t={log['impact_failure'][0]:.3f}s ({log['impact_failure'][1]}), "
              f"simulation stopped")
    print(f"re-plans:                {len(log['t_replans'])} "
          f"({len(log['t_replans']) / max(n_impacts, 1):.1f} per period), "
          f"failed: {log['failed_replans']}")
    print(f"period (mean):           {np.mean(log['T_real']):.3f} s")
    print(f"theta_dot error at impact: mean {np.mean(theta_dot_err):+.2f}, "
          f"RMS {np.sqrt(np.mean(theta_dot_err**2)):.2f}, "
          f"max {np.max(np.abs(theta_dot_err)):.2f} rad/s")
    print(f"h error at impact:       RMS {np.sqrt(np.mean(h_err**2)) * 1000:.1f}, "
          f"max {np.max(np.abs(h_err)) * 1000:.1f} mm")
    print(f"h range:                 {np.min(log['x'][:, 2]):.3f} .. {np.max(log['x'][:, 2]):.3f} m "
          f"(limits {h_min} .. {h_max})")
    print(f"theta max:               {np.max(log['x'][:, 0]):.1f} rad (limit {theta_max:.1f})")
    print(f"solve time:              mean {np.mean(log['solve_times']) * 1000:.1f}, "
          f"max {np.max(log['solve_times']) * 1000:.1f} ms")
    if log["robust"]:
        x, x_plan = log["x"], log["x_plan"]
        theta_dot_dev = x[:, 1] - x_plan[:, 1]
        z_dev = yoyo_height(x[:, 0], x[:, 2]) - yoyo_height(x_plan[:, 0], x_plan[:, 2])
        print(f"simulated vs controller: theta_dot RMS {np.sqrt(np.nanmean(theta_dot_dev**2)):.2f} rad/s, "
              f"z RMS {np.sqrt(np.nanmean(z_dev**2)) * 1000:.1f} mm")


def plot_shrinking_horizon(log, filename=None, max_cycles=8):
    """
    Simulated trajectories of the first max_cycles periods, so the re-plans
    stay readable. Red dashed lines: impacts, grey dotted lines: re-plans.
    In robust runs the trajectory computed by the controller is drawn dashed:
    the running plan, which restarts from the state given to the OCP at every
    solve.
    """
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    })

    t_impacts = log["t_impacts"]
    t_end = t_impacts[min(max_cycles, len(t_impacts)) - 1] if len(t_impacts) else log["t"][-1]
    shown = log["t"] <= t_end
    t = log["t"][shown]
    x = log["x"][shown]
    u = log["u"][shown]

    robust = log["robust"]
    if robust:
        # One sample gap before every new plan, so its restart is not a line
        x_plan = log["x_plan"][shown].copy()
        restarts = np.searchsorted(t, np.concatenate([log["t_replans"], t_impacts]))
        x_plan[restarts[(restarts > 0) & (restarts < len(t))] - 1] = np.nan
        z_plan = yoyo_height(x_plan[:, 0], x_plan[:, 2])

    fig, axs = plt.subplots(4, 1, figsize=(12, 8), sharex=True, constrained_layout=True)

    axs[0].plot(t, x[:, 1], color="tab:orange", label="Simulated")
    if robust:
        axs[0].plot(t, x_plan[:, 1], '--', color="tab:orange", label="Controller")
        axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    axs[0].axhline(theta_dot_ref, color="black", linestyle=":", alpha=0.6)
    axs[0].set_ylabel(r'$\dot{\theta}\,[\mathrm{rad/s}]$')
    axs[0].set_title("Yoyo angular velocity (dotted: target at the impact)")

    axs[1].plot(t, x[:, 0], color="tab:blue", label="Simulated")
    if robust:
        axs[1].plot(t, x_plan[:, 0], '--', color="tab:blue", label="Controller")
        axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    axs[1].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
    axs[1].set_title("Yoyo angle")

    axs[2].plot(t, yoyo_height(x[:, 0], x[:, 2]), color="tab:blue", label="Yoyo height")
    if robust:
        axs[2].plot(t, z_plan, '--', color="tab:blue", label="Controller yoyo height")
    axs[2].plot(t, x[:, 2], color="tab:orange", label="Drone height")
    axs[2].set_ylabel(r'$z,\,h\,[\mathrm{m}]$')
    axs[2].set_title("Heights")
    axs[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    axs[3].step(t, u, where="post", color="tab:blue")
    axs[3].set_ylabel(r'$u\,[\mathrm{m/s^2}]$')
    axs[3].set_xlabel("Time [s]")
    axs[3].set_title("Control input")

    for ax in axs:
        for t_impact in t_impacts[t_impacts <= t_end]:
            ax.axvline(t_impact, color="red", linestyle="--", alpha=0.5)
        for t_replan in log["t_replans"][log["t_replans"] <= t_end]:
            ax.axvline(t_replan, color="grey", linestyle=":", alpha=0.6)
        ax.grid(True, alpha=0.6)

    if filename is not None:
        plt.savefig(filename, bbox_inches="tight")
    plt.show()


def plot_impact_comparison(logs, labels, filename=None):
    """
    Angular velocity and drone height at every impact, for runs compared on
    the same simulated plant.
    """
    colors = ["tab:blue", "tab:orange"]
    markers = ["o", "s"]

    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)

    for log, label, color, marker in zip(logs, labels, colors, markers):
        impacts = np.arange(1, len(log["t_impacts"]) + 1)
        axs[0].plot(impacts, log["theta_dot_impacts"], color=color, marker=marker,
                    markersize=5, linewidth=1.5, label=label)
        axs[1].plot(impacts, log["h_impacts"], color=color, marker=marker,
                    markersize=5, linewidth=1.5, label=label)

    axs[0].axhline(theta_dot_ref, color="black", linestyle=":", alpha=0.6)
    axs[0].set_ylabel(r'$\dot{\theta}\,[\mathrm{rad/s}]$')
    axs[0].set_title("Angular velocity before the impact (dotted: target)")
    axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    axs[1].axhline(h_ref, color="black", linestyle=":", alpha=0.6)
    axs[1].set_ylabel(r'$h\,[\mathrm{m}]$')
    axs[1].set_xlabel("Impact")
    axs[1].set_title("Drone height at the impact (dotted: target)")

    for ax in axs:
        ax.grid(True, alpha=0.6)

    if filename is not None:
        plt.savefig(filename, bbox_inches="tight")
    plt.show()
