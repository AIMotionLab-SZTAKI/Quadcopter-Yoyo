# ================================================================
# Test site of the shrinking-horizon controller
#   1) closed-loop simulation: original event-based MPC (one solve per
#      period) vs shrinking horizon (re-solves until the next impact),
#      nominal and with model mismatch
#   2) dry run of the real-flight OrchestratorShrinkingHorizon in real
#      time with a simulated drone + yoyo (no radio, no OptiTrack)
# Run from the project root: python test_site_shrinking_horizon.py
# ================================================================
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

from utils.parameters import *
from utils.support import rk4_step_CasADi
from trajectory_optimization.controller_Acados_ShrinkingHorizon import (
    Controller_Acados_ShrinkingHorizon,
    print_metrics,
    plot_shrinking_horizon_comparison,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# --- What to run ---
RUN_NOMINAL = True          # 1A: no model mismatch
RUN_ROBUST = True           # 1B: J, alpha, beta mismatch + estimation noise
RUN_ORCHESTRATOR_DRY_RUN = True   # 2: real-time state machine test

N_CYCLES = 6                # impacts per simulation
RESOLVE_PERIOD = 0.1        # [s] time between re-solves inside a period
MIN_REMAINING_TIME = 0.25   # [s] no re-solve this close to the impact


# ================================================================
# 1) CLOSED-LOOP SIMULATION
# ================================================================
def run_comparison(C, title, **sim_kwargs):
    print(f"\n==================== {title} ====================")
    event_based = C.simulate(N_CYCLES, x0_val, resolve_period=None, **sim_kwargs)
    shrinking = C.simulate(N_CYCLES, x0_val, resolve_period=RESOLVE_PERIOD,
                           min_remaining_time=MIN_REMAINING_TIME, **sim_kwargs)
    print_metrics(event_based)
    print_metrics(shrinking)
    plot_shrinking_horizon_comparison(
        [event_based, shrinking],
        filename=f"shrinking_horizon_{title.lower().replace(' ', '_')}.pdf",
    )
    return event_based, shrinking


# ================================================================
# 2) DRY RUN OF THE REAL-FLIGHT ORCHESTRATOR
# ================================================================
def dry_run_orchestrator(num_periods=10, J_sim=J, alpha_sim=alpha, beta_sim=beta,
                         streaming_dt=0.02, t_max=60.0):
    """
    Same loop as real_flights/test_site_stream_trajectory_shrinking_horizon.py,
    but the measurements come from a simulation:
        drone: tracks the streamed position setpoint perfectly
        yoyo:  wound up (theta_max) until the servo flag releases it, then
               integrated with the streamed acceleration, impact at theta = 0
    """
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "real_flights"))
    from trajectories_shrinking_horizon import OrchestratorShrinkingHorizon

    trajectory = OrchestratorShrinkingHorizon(
        takeoff_duration=2.0,
        hover_duration=1.0,
        landing_duration=3.0,
        hover_height=1,
        num_periods=num_periods,
        streaming_dt=streaming_dt,
        debug_flag=False,
        resolve_period=RESOLVE_PERIOD,
        min_remaining_time=MIN_REMAINING_TIME,
    )
    trajectory.start_flag = True

    h, h_dot = 0.0, 0.0
    theta, theta_dot = theta_max, 0.0
    released = False
    sim_impacts = []
    late_ticks = 0
    setpoint = [0.0, 0.0, 0.0, 1.0, 0.0]

    start_time = time.time()
    next_time = start_time
    while setpoint[3] != 0:
        t = time.time() - start_time
        if t > t_max:
            print("Dry run timeout")
            break
        z = h - L + r0 * theta + 0.5 * alpha_sim * theta**2
        setpoint = trajectory.evaluate(t, z, h)

        # --- plant over one streaming period (1 ms substeps) ---
        if setpoint[4] == 1:
            released = True
        u = float(setpoint[2])
        if released:
            n_sub = int(round(streaming_dt / 0.001))
            for _ in range(n_sub):
                x_next, _ = rk4_step_CasADi([theta, theta_dot, h, h_dot], u, 0.001,
                                            J_sim, alpha_sim)
                x_next = np.array(x_next).flatten()
                theta, theta_dot = float(x_next[0]), float(x_next[1])
                if theta <= 0.0 and theta_dot < 0.0:
                    if theta_dot < -5.0:      # not the resting yoyo after landing
                        sim_impacts.append((t, theta_dot))
                    theta_dot = -beta_sim * theta_dot
        h, h_dot = float(setpoint[0]), float(setpoint[1])

        next_time += streaming_dt
        sleep_time = next_time - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            late_ticks += 1
            next_time += streaming_dt

    trajectory.ocp_yoyo.close()

    log = trajectory.ocp_yoyo.solve_log
    ok = [s for s in log if s[3]]
    print("\n==================== ORCHESTRATOR DRY RUN ====================")
    print(f"final status:       {trajectory.status}")
    print(f"simulated impacts:  {len(sim_impacts)}, "
          f"theta_dot before impact: {[round(v, 1) for _, v in sim_impacts]}")
    print(f"EKF impacts:        {len(trajectory.collisions)}")
    print(f"solves:             {len(log)} ({sum(1 for s in log if s[1])} period starts, "
          f"{len(trajectory.resolve_times)} re-solves, {len(log) - len(ok)} failed)")
    if ok:
        print(f"max solve time:     {max(s[2] for s in ok) * 1000:.1f} ms")
    print(f"late ticks:         {late_ticks}")

    trajectory.plot_shrinking_horizon()
    trajectory.plot_filter_outputs()
    return trajectory, sim_impacts


if __name__ == "__main__":
    if RUN_NOMINAL or RUN_ROBUST:
        C_SH = Controller_Acados_ShrinkingHorizon(x0_val, N, params)

    # --- 1A: nominal, the two modes should give (almost) the same result ---
    if RUN_NOMINAL:
        run_comparison(C_SH, "Nominal")

    # --- 1B: model mismatch (as in Controller_Acados.control_loop robust mode) ---
    if RUN_ROBUST:
        rng = np.random.default_rng(2)
        run_comparison(
            C_SH, "Robust",
            J_sim=rng.uniform(J_mean - J_e, J_mean + J_e),
            alpha_sim=rng.uniform(alpha_mean - alpha_e, alpha_mean + alpha_e),
            beta_min_sim=0.65, beta_max_sim=0.85,
            theta_dot_noise_std=3.0,   # [rad/s] EKF error
            theta_noise_std=0.2,       # [rad]
            seed=2,
        )

    # --- 2: real-time orchestrator with a simulated plant ---
    if RUN_ORCHESTRATOR_DRY_RUN:
        dry_run_orchestrator(num_periods=4)
