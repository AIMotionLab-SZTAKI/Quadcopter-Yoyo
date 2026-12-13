# ================================================================
# 0) IMPORTS
# ================================================================
import os
import sys
import time

import numpy as np

from utils.parameters import *
from utils.support import rk4_step_CasADi, yoyo_height
from trajectory_optimization.controller_Acados_ShrinkingHorizon import (
    Controller_Acados_ShrinkingHorizon,
    print_metrics,
    plot_impact_comparison,
)

# ================================================================
# 1) SETTINGS
# ================================================================
RUN_NOMINAL = True      # no model mismatch
RUN_ROBUST = True       # J, alpha and beta mismatch
RUN_DRY_RUN = True      # real-flight orchestrator with a simulated drone and yoyo

CYCLES = 100             # impacts per simulation
REPLAN_PERIOD = 0.1     # [s] time between the solves inside a period
MIN_REMAINING_TIME = 0.2  # [s] no re-plan when the running plan ends sooner
SEED = 0


# ================================================================
# 2) SIMULATIONS: EVENT-BASED VS SHRINKING HORIZON
# ================================================================
def compare(C, name, *loop_args):
    """
    Same simulated plant and same random draws for one solve per period
    (replan_period=None) and for the shrinking horizon. In robust runs the
    simulated trajectories are plotted against the ones of the controller.
    """
    robust = loop_args[0]
    np.random.seed(SEED)
    event_based = C.control_loop(CYCLES, x0_val[0:4], *loop_args, plot=robust,
                                 replan_period=None,
                                 filename=f"figures/one_solve_per_period_{name}.pdf")
    np.random.seed(SEED)
    shrinking = C.control_loop(CYCLES, x0_val[0:4], *loop_args, plot=True,
                               replan_period=REPLAN_PERIOD,
                               min_remaining_time=MIN_REMAINING_TIME,
                               filename=f"figures/shrinking_horizon_{name}.pdf")

    print_metrics(event_based, f"{name}: one solve per period")
    print_metrics(shrinking, f"{name}: shrinking horizon")
    plot_impact_comparison([event_based, shrinking],
                           ["One solve per period", "Shrinking horizon"],
                           f"figures/shrinking_horizon_{name}_impacts.pdf")
    return event_based, shrinking


# ================================================================
# 3) DRY RUN OF THE REAL-FLIGHT ORCHESTRATOR
# ================================================================
def dry_run(num_periods=50, streaming_dt=0.02, t_max=60.0, J_sim=J, alpha_sim=alpha, beta_sim=beta):
    """
    Same loop as real_flights/test_site_stream_trajectory_shrinking_horizon.py
    in real time, the measurements come from a simulation:
        drone: tracks the streamed position setpoint perfectly
        yoyo:  wound up until the servo flag releases it, then integrated
               with the streamed acceleration, impact at theta = 0
    The EKF sees an impact from the string being longer than L, so at the
    tick of an impact z is reported with the stretched string.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_flights"))
    from trajectories import OrchestratorShrinkingHorizon

    trajectory = OrchestratorShrinkingHorizon(
        takeoff_duration=2.0,
        hover_duration=1.0,
        landing_duration=3.0,
        hover_height=1,
        num_periods=num_periods,
        streaming_dt=streaming_dt,
        debug_flag=False,
        replan_period=REPLAN_PERIOD,
        min_remaining_time=MIN_REMAINING_TIME,
    )
    trajectory.start_flag = True

    x = np.array([theta_max, 0.0, 0.0, 0.0])
    released = False
    stretched = False
    sim_impacts = []
    evaluate_times = []
    late_ticks = 0
    setpoint = [0.0, 0.0, 0.0, 1.0, 0.0]

    start_time = time.time()
    next_time = start_time
    while setpoint[3] != 0:
        t = time.time() - start_time
        if t > t_max:
            print("Dry run timeout")
            break

        h = x[2]
        z = h - L - 0.01 if stretched else yoyo_height(x[0], h)
        stretched = False

        t_eval = time.perf_counter()
        setpoint = trajectory.evaluate(t, z, h)
        evaluate_times.append(time.perf_counter() - t_eval)

        # --- plant over one streaming period ---
        if setpoint[4] == 1:
            released = True
        if released:
            for _ in range(int(round(streaming_dt / 0.001))):
                x_next, _ = rk4_step_CasADi(x, float(setpoint[2]), 0.001, J_sim, alpha_sim)
                x = np.array(x_next).flatten()
                if x[0] <= 0 and x[1] < 0:
                    if x[1] < -5.0:        # not the resting yoyo after the landing
                        sim_impacts.append(x[1])
                        stretched = True
                    x[1] = -beta_sim * x[1]
        x[2], x[3] = setpoint[0], setpoint[1]

        next_time += streaming_dt
        sleep_time = next_time - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            late_ticks += 1
            next_time += streaming_dt

    trajectory.ocp_yoyo.close()

    switches = np.array(trajectory.ocp_yoyo.switch_log)
    replans = switches[switches[:, 1] == 1]
    print("\n--- Orchestrator dry run ---")
    print(f"final status:        {trajectory.status}")
    print(f"simulated impacts:   {len(sim_impacts)}, EKF impacts: {len(trajectory.collisions)}")
    print(f"theta_dot at impact: {np.round(sim_impacts, 1)}")
    print(f"re-plans:            {len(replans)}, failed: {trajectory.ocp_yoyo.failed_replans}")
    print(f"solve delay (plan switch): mean {switches[:, 2].mean() * 1000:.0f}, "
          f"max {switches[:, 2].max() * 1000:.0f} ms")
    if len(replans):
        print(f"setpoint jump at re-plans: h max {np.abs(replans[:, 3]).max() * 1000:.1f} mm, "
              f"h_dot max {np.abs(replans[:, 4]).max():.3f} m/s")
    print(f"evaluate time:       max {max(evaluate_times) * 1000:.1f} ms, late ticks: {late_ticks}")

    trajectory.plot_shrinking_horizon()
    trajectory.plot_filter_outputs()
    return trajectory


if __name__ == "__main__":
    if RUN_NOMINAL or RUN_ROBUST:
        C_SH = Controller_Acados_ShrinkingHorizon(x0_val, N, params)

    # --- 2A: Without model mismatch ---
    if RUN_NOMINAL:
        compare(C_SH, "nominal", False)

    # --- 2B: With model mismatch ---
    if RUN_ROBUST:
        compare(C_SH, "robust", True, beta, 0.60, 0.85)

    # --- 3: Real-time orchestrator with a simulated plant ---
    if RUN_DRY_RUN:
        dry_run()
