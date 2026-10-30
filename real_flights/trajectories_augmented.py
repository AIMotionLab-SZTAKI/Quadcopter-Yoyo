"""
Opt-in extension of trajectories.py with the augmented controller
(trajectory_optimization/controller_Acados_Augmented.py) and the augmented
EKF (state_estimation/kalman_filter_augmented.py).

trajectories.py is not changed: the classes here subclass Orchestrator and
OCPYoyoTrajectory and only replace
  - the OCP solved in the worker process (drone response + bias d),
  - the EKF (estimates the bias d as well),
  - the streamed reference: the OCP plans the reference (h_ref, h_dot_ref, u),
    streamed tracking_lag ahead to compensate the drone's dead time.

Used by test_site_stream_trajectory.py only when it is started with
--augmented, otherwise the original Orchestrator runs.
"""
import os
import time
import json
from contextlib import contextmanager

import numpy as np

import trajectories as base
from trajectories import Orchestrator, OCPYoyoTrajectory
from utils.parameters import N, params, dt_min
from utils.support import ts
from state_estimation.kalman_filter_augmented import EKF_Augmented

# Same identified drone response as the augmented controller / EKF
DRONE = {"K": 0.85, "tau": 0.04, "Kp": 10.5, "Kd": 2.8, "d": -0.65}
# Dead time of the drone (identified 60-80 ms), the reference is streamed
# this much ahead, the OCP and EKF models do not contain it
TRACKING_LAG = 0.08


@contextmanager
def _replaced(name, value):
    """Temporarily replace a global of trajectories.py (used in super() calls)."""
    old = getattr(base, name)
    setattr(base, name, value)
    try:
        yield
    finally:
        setattr(base, name, old)


def solver_worker_loop_augmented(request_q, output_q):
    # Same protocol as trajectories.solver_worker_loop, but the request
    # carries the augmented initial state and the bias d
    from trajectory_optimization.controller_Acados_Augmented import Controller_Acados_Augmented

    try:
        controller = Controller_Acados_Augmented(None, N, params, DRONE)
    except Exception as e:
        output_q.put({"ready": False, "error": str(e)})
        return
    output_q.put({"ready": True})

    while True:
        request = request_q.get()
        if request is None:
            break
        request_id, (x0, d) = request
        controller.x0_val = x0
        controller.d = d

        try:
            pos, vel, acc = controller.solve()      # streamed reference h_ref, h_dot_ref, u
            print(f"[{ts()}] Done EVENT-BASED WORKER (augmented)")
            output_q.put({
                "id": request_id,
                "pos": pos,
                "vel": vel,
                "acc": acc,
                "u_hold": np.array(controller.u_old_param, dtype=float),
                "dt_hold": float(controller.dt_old_param),
                "emergency": False,
                "timestamp": time.time()
            })
        except Exception as e:
            print(f"[{ts()}] WORKER SOLVE FAILED – EMERGENCY MODE: {e}")
            output_q.put({"id": request_id, "emergency": True, "error": str(e)})


class OCPYoyoTrajectoryAugmented(OCPYoyoTrajectory):
    """
    OCPYoyoTrajectory with the augmented worker. The splines and the hold
    phase describe the streamed reference (h_ref, h_dot_ref, u), not the
    drone height itself.
    """

    def __init__(self, num_periods):
        with _replaced("solver_worker_loop", solver_worker_loop_augmented):
            super().__init__(num_periods)
        self.tracking_lag = TRACKING_LAG
        self.planned = None            # reference at the actual time [h_ref, h_dot_ref, u]
        self.drone_state = None        # (h_ref, h_dot_ref, u_f, d), set by the orchestrator

    def start_segment_solve(self, x0):
        # x0 = [theta, theta_dot, h, h_dot, dt] from the EKF, extended with the
        # drone response states the orchestrator stored before this call
        h_ref, h_dot_ref, u_f, d = self.drone_state
        x0 = np.asarray(x0, dtype=float)
        x0_aug = np.array([x0[0], x0[1], x0[2], x0[3], h_ref, h_dot_ref, u_f, dt_min])
        self.x0 = x0_aug

        # The hold phase is the reference, so it starts at (h_ref, h_dot_ref)
        x0_ref = np.array([x0[0], x0[1], h_ref, h_dot_ref])
        if self.u_hold is None:
            self._set_constant_hold(x0_ref)
        else:
            self._set_previous_control_hold(x0_ref)

        print(f"[{ts()}] STARTING EVENT-BASED WORKER (augmented x0={x0_aug}, d={d:+.3f})")
        self.request_id += 1
        self.request_q.put((self.request_id, (x0_aug, float(d))))
        self.pending = True
        self.actual_periods += 1

    def evaluate(self, t):
        # Same as OCPYoyoTrajectory.evaluate, but streamed tracking_lag ahead
        self._poll_worker_result(t)

        t_plan = min(t, self.T)
        t_ref = min(t + self.tracking_lag, self.T)
        self.planned = [float(self.pos_ref(t_plan)),
                        float(self.vel_ref(t_plan)),
                        float(self.acc_ref(t_plan))]

        pos = float(self.pos_ref(t_ref))
        vel = float(self.vel_ref(t_ref))
        acc = float(self.acc_ref(t_ref))

        status = 1.0 if t < self.T else 0.8
        return [pos, vel, acc, status, 0]


class OrchestratorAugmented(Orchestrator):
    """Orchestrator using OCPYoyoTrajectoryAugmented and EKF_Augmented."""

    def __init__(self, *args, **kwargs):
        with _replaced("OCPYoyoTrajectory", OCPYoyoTrajectoryAugmented):
            super().__init__(*args, **kwargs)
        self.d_hover = DRONE["d"]
        self.ocp_d_points = []

    def _reference_now(self):
        # Reference the drone is executing now: the OCP plan at the actual time
        # in ocp_yoyo (the setpoint is streamed ahead), otherwise the setpoint
        if self.status == "ocp_yoyo" and self.ocp_yoyo.planned is not None:
            return self.ocp_yoyo.planned
        return list(self.sp[0:3])

    def _update_orchestrator_state_machine(self, t, z_meas, h_meas):
        h_ref, h_dot_ref, u_ref = self._reference_now()
        if self.filter is not None:
            u_f, d = self.filter.u_f, float(self.filter.x[4])
        else:
            # Hover: the drone is at rest, so the bias balances the position
            # error of the onboard controller: d + Kp * (h_ref - h) = 0
            u_f = u_ref
            d = -DRONE["Kp"] * (h_ref - h_meas)
            self.d_hover = d
        self.ocp_yoyo.drone_state = (h_ref, h_dot_ref, u_f, d)

        with _replaced("EKF", self._make_filter):
            super()._update_orchestrator_state_machine(t, z_meas, h_meas)

        # same ticks as the ocp_* logs of Orchestrator
        if self.status in ("ocp_yoyo", "debug") and self.filter is not None:
            self.ocp_d_points.append(float(self.filter.x[4]))

    def _make_filter(self, r0, alpha, m, J, L, dt, beta, x0):
        x0 = np.append(np.asarray(x0, dtype=float)[:4], self.d_hover)
        return EKF_Augmented(r0, alpha, m, J, L, dt, beta, x0, drone=DRONE)

    def _update_state_by_EKF(self, t, z_meas, h_meas):
        h_ref, h_dot_ref, u_ref = self._reference_now()
        x_est = self.filter.step(z_meas, h_meas, u_ref, h_ref, h_dot_ref)
        self.filter_outputs.append(x_est[:4])
        self.filter_timestamps.append(t)
        self.x = np.concatenate([x_est[:4].copy().flatten(), [dt_min]])

    def save_for_real_flight_ocp(self):
        super().save_for_real_flight_ocp()
        save_dir = "measurements/real_flights/ocp/"
        np.savetxt(os.path.join(save_dir, "d.csv"), np.array(self.ocp_d_points), delimiter=",")
        with open(os.path.join(save_dir, "augmented.json"), "w") as f:
            json.dump({"drone": DRONE, "tracking_lag": TRACKING_LAG}, f, indent=2)
