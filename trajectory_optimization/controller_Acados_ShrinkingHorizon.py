import os

from acados_template import AcadosOcpSolver

from trajectory_optimization.controller_Acados import Controller_Acados
from utils.parameters import *
from utils.support import (
    get_x_u_traj,
    get_hddot_opt_from_simU_and_simP,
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

    At every impact the plan until the next impact is solved exactly as by
    Controller_Acados.solve(): same solver, same warm start, and the same
    computation delay model (the first max_computing_time of the plan flies
    the previous plan's control).

    Then every replan_period the OCP is solved again from the current state
    with a second, fast solver (SQP_RTI: one QP per iteration) and without
    hold phase. N stays fixed and dt stays free, so the horizon N*dt shrinks
    towards the impact and the impact time is optimized again by every solve.
    """

    def __init__(self, x0_val, N, params, scale_stage_cost=True,
                 replan_nlp_solver_type="SQP_RTI", rti_iterations=1):
        """
        Args:
            x0_val: Initial state and parameter values
            N: Prediction horizon length
            params: System parameters
            scale_stage_cost: Scale the stage cost with T_rem / T_cycle at the
                re-plans. The cost sum(u^2) is not weighted with dt, so without
                this the same N nodes on a shorter horizon weigh the control
                effort more against the terminal cost.
            replan_nlp_solver_type: NLP solver of the re-plans, "SQP_RTI"
                (fast) or "SQP" (converged, max. 100 iterations)
            rti_iterations: SQP_RTI iterations (QP solves) per re-plan
        """
        super().__init__(x0_val, N, params)
        self.scale_stage_cost = scale_stage_cost
        self.replan_nlp_solver_type = replan_nlp_solver_type
        self.rti_iterations = rti_iterations
        self.replan_solver = self._build_replan_solver()
        self.plan = None         # Latest solved plan
        self.cycle_plan = None   # Latest plan solved at an impact

    def _build_replan_solver(self):
        # Same OCP, its own name and code directory, so the solver of the
        # impacts is not overwritten
        suffix = "rti" if self.replan_nlp_solver_type == "SQP_RTI" else "replan"
        ocp = self.formulate_ocp()
        ocp.model.name = f"yoyo_model_{suffix}"
        ocp.solver_options.nlp_solver_type = self.replan_nlp_solver_type
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.code_gen_options.code_export_directory = os.path.join("c_generated_code", suffix)
        return AcadosOcpSolver(ocp, verbose=False)

    def reset(self, x0):
        """
        Reset the controller state, including the solver iterates.
        """
        super().reset(x0)
        self.ocp_solver.reset()
        self.replan_solver.reset()
        self.plan = None
        self.cycle_plan = None

    def _set_initial_guess(self, solver, X, U):
        for i in range(self.N):
            solver.set(i, "x", X[i])
            solver.set(i, "u", np.array([U[i]]))
        solver.set(self.N, "x", X[self.N])

    def _warm_start_replan(self, x0, t_offset):
        # Remaining part of the running plan, resampled on the new node grid
        plan = self.plan
        dt_new = np.clip((plan["T"] - t_offset) / self.N, dt_min, dt_max)
        t_old = plan["t_nodes"]
        t_new = t_offset + np.arange(self.N + 1) * dt_new

        X = np.column_stack([np.interp(t_new, t_old, plan["X"][:, i]) for i in range(4)]
                            + [np.full(self.N + 1, dt_new)])
        X[0, :4] = x0[:4]

        idx = np.clip(np.searchsorted(t_old, t_new[:-1], side="right") - 1, 0, self.N - 1)
        self._set_initial_guess(self.replan_solver, X, plan["U"][idx])

    def _set_stage_weight(self, solver, weight):
        W = self.ocp.cost.W * weight
        for node_idx in range(self.N):
            solver.cost_set(node_idx, "W", W)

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
        dts, _ = ocp_node_dts(self.N, dt_old, simX[0, -1])
        t_nodes = np.concatenate([[0.0], np.cumsum(dts)])
        return self._make_plan(pos, vel, acc, simX, self.u_old_param, t_nodes,
                               self.ocp_solver.get_stats("time_tot"))

    def _solve_replan(self, x0, t_offset):
        solver = self.replan_solver
        solver.set(0, "lbx", x0)
        solver.set(0, "ubx", x0)
        for node_idx in range(self.N):
            solver.set(node_idx, "p", np.array([node_idx, 0.0, DT_OLD_NO_HOLD]))

        self._warm_start_replan(x0, t_offset)

        weight = 1.0
        if self.scale_stage_cost:
            weight = (self.plan["T"] - t_offset) / self.cycle_plan["T"]
        self._set_stage_weight(solver, weight)

        n_iter = self.rti_iterations if self.replan_nlp_solver_type == "SQP_RTI" else 1
        solve_time = 0.0
        for _ in range(n_iter):
            status = solver.solve()
            solve_time += solver.get_stats("time_tot")
            if status != 0:
                # The iterate may contain NaNs after a failed solve
                solver.reset()
                raise Exception(f"ACADOS returned status {status}.")

        simX, simU, simP = get_x_u_traj(solver, self.N)
        dt_opt = simX[0, -1]
        simU_opt = get_hddot_opt_from_simU_and_simP(
            simU, simP, self.N, DT_OLD_NO_HOLD, dt_opt
        )
        pos, vel, acc = interpolation(
            simX[:, 2], simX[:, 3], simU_opt, dt_opt, DT_OLD_NO_HOLD, DT_SAMPLE
        )
        t_nodes = np.arange(self.N + 1) * dt_opt
        return self._make_plan(pos, vel, acc, simX, simU_opt, t_nodes, solve_time)

    def solve_from(self, x0, t_offset=None):
        """
        One OCP solve until the next impact.

        Args:
            x0: [theta, theta_dot, h, h_dot] (an extra dt entry is ignored)
            t_offset: None at an impact (Controller_Acados.solve() with its
                hold phase), at a re-plan the time elapsed in the latest plan
                when x0 was taken (fast solver, no hold phase)

        Returns:
            dict with pos, vel, acc (DT_SAMPLE apart, starting at x0), T,
            t_nodes, dt_opt, solve_time and the node trajectories X, U
        """
        x0 = np.asarray(x0, dtype=float)[:4]
        if t_offset is None:
            self.plan = self._solve_impact(x0)
            self.cycle_plan = self.plan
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
        min_remaining_time: float = 0.15,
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
            replan_period: Time between the solves inside a period [s], None
                gives one solve per period
            min_remaining_time: No re-plan when the running plan ends sooner
                than this [s]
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

        steps_per_replan = None
        if replan_period is not None:
            steps_per_replan = int(round(replan_period / DT_SAMPLE))
        max_steps = int(round(max_cycle_time / DT_SAMPLE))

        x = np.array(x0[:4], dtype=float)   # simulated state
        x_ctrl = x.copy()                   # state given to the OCP at an impact
        t = 0.0

        log = {
            "t": [], "x": [], "x_plan": [], "u": [],
            "t_impacts": [], "theta_dot_impacts": [], "h_impacts": [], "h_dot_impacts": [],
            "T_planned": [], "T_real": [],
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

            k_plan = 0      # steps elapsed in the running plan
            impact = False

            for k_cycle in range(max_steps):
                if (steps_per_replan is not None and k_cycle > 0
                        and k_cycle % steps_per_replan == 0
                        and plan["T"] - k_plan * DT_SAMPLE > min_remaining_time):
                    try:
                        plan = self.solve_from(x, k_plan * DT_SAMPLE)
                        k_plan = 0
                        log["t_replans"].append(t)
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

        for key in ("t", "x", "x_plan", "u", "t_impacts", "theta_dot_impacts", "h_impacts",
                    "h_dot_impacts", "T_planned", "T_real", "t_replans", "solve_times"):
            log[key] = np.array(log[key])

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
