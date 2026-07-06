import atexit
import array
from datetime import datetime
import math
import time
import queue
import multiprocessing as mp
from crazyradio import Crazyradio
import sys
import os
from scipy.interpolate import CubicSpline
from multiprocessing import Process, Queue
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from trajectory_optimization.controller_Acados import Controller_Acados
from utils.parameters import *



def ts():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def solver_worker(x0, output_q ,controller):
    """
    Egy solve → egy process → event-based MPC.
    A controller-t a workerben kell létrehozni!
    """
    print(f"[{ts()}] STARTING EVENT-BASED WORKER (x0={x0})")
    controller.x0_val = x0

    pos, vel, acc = controller.solve()
    print(f"[{ts()}] Done EVENT-BASED WORKER")
    output_q.put({
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "done": True,
        "timestamp": time.time()
    })




class OCPYoyoTrajectory:
    """
    Event‑based MPC trajectory manager for the yoyo system.
    Handles synchronous solve for the first segment and asynchronous
    background solving for subsequent segments.
    """

    def __init__(self, num_periods):
        self.num_periods      = num_periods
        self.actual_periods   = 0
        self.x0               = None

        # Main ACADOS controller (used only for the first synchronous solve)
        self.controller = Controller_Acados(self.x0, N, params)

        # Current active spline references
        self.pos_ref = None
        self.vel_ref = None
        self.acc_ref = None

        # Flag indicating whether a new solution has arrived
        self.done = False

        # Duration of the current spline segment
        self.T = 0

        # Minimum time before switching to the new spline
        self.max_computing_time = 0.5

        # Asynchronous worker process + queue
        self.output_q = Queue()
        self.worker   = None


    # ------------------------------------------------------------------
    def start_segment_solve(self, x0):
        """
        Start solving the next trajectory segment.
        First segment is solved synchronously.
        Subsequent segments are solved asynchronously in a worker process.
        """
        self.x0 = x0
        self.controller.x0_val = x0

        # First segment → synchronous solve
        if self.actual_periods == 0:
            print(f"[{ts()}] FIRST SOLVE START")
            pos, vel, acc = self.controller.solve()
            print(f"[{ts()}] FIRST SOLVE DONE – SPLINE INITIALIZED")
            self._update_splines(pos, vel, acc)
            return

        # Later segments → asynchronous worker solve
        print(f"[{ts()}] STARTING EVENT-BASED WORKER (x0={x0})")

        # Fresh queue for each solve
        self.output_q = Queue()

        # Worker receives x0 and the main controller
        self.worker = Process(
            target=solver_worker,
            args=(x0, self.output_q, self.controller),
            daemon=True
        )
        self.worker.start()


    # ------------------------------------------------------------------
    def _poll_worker_result(self):
        """
        Check whether the worker has produced a new solution.
        If yes, update the spline references and mark the segment as done.
        """
        if self.worker is None:
            return

        if not self.output_q.empty():
            msg = self.output_q.get()
            self.done = msg["done"]

            self._update_splines(msg["pos"], msg["vel"], msg["acc"])

            # Worker finished → join and clear
            self.worker.join()
            self.worker = None


    # ------------------------------------------------------------------
    def _update_splines(self, pos, vel, acc):
        """
        Build cubic spline references from the solved trajectory.
        """
        dt = 0.001
        self.T = len(pos) * dt
        t_nodes = np.arange(0, self.T, dt)

        self.pos_ref = CubicSpline(t_nodes, pos)
        self.vel_ref = CubicSpline(t_nodes, vel)
        self.acc_ref = CubicSpline(t_nodes, acc)

        print(f"[{ts()}] NEW SPLINE READY (T={self.T:.3f}s)")


    # ------------------------------------------------------------------
    def evaluate(self, t):
        """
        Evaluate the current reference at time t.
        If a new solution is available and enough time has passed,
        switch to the updated spline.
        """
        # Try to update from worker once switching is allowed
        if t >= self.max_computing_time:
            self._poll_worker_result()

        pos = self.pos_ref(t)
        vel = self.vel_ref(t)
        acc = self.acc_ref(t)
        status = 1.0 if t < self.T else 0.0
        return [pos, vel, acc, status]


    # ------------------------------------------------------------------
    def run_segment(self, x0, dt=0.01):
        """
        Run one full trajectory segment:
        - start solving the segment
        - evaluate the reference over time
        - plot the results
        """
        self.x0 = x0
        print(f"[{ts()}] EVAL SEGMENT START")
        self.start_segment_solve(x0)

        times   = np.arange(0.0, self.T, dt)
        results = []

        for t in times:
            time.sleep(0.001)  # simulate real-time evaluation
            print(f"[{ts()}] t={t:.3f}s")
            results.append(self.evaluate(t))

        results = np.array(results)
        self.actual_periods += 1

        # Plotting
        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]

        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle(f"Sinusoidal Trajectory N={self.num_periods}")
        plt.tight_layout()
        plt.show()
        
        if self.actual_periods >= self.num_periods:
            self.close()


    # ------------------------------------------------------------------
    def close(self):
        """
        Clean up worker process if still running.
        """
        if self.worker is not None:
            self.worker.join()

class TakeoffTrajectory:
    """
    Simple vertical takeoff trajectory:
    - Starts at ground level (0 m)
    - Follows a smooth 5th‑order minimum‑jerk curve up to hover_height
    - Then holds altitude for the remainder of the duration
    """

    def __init__(self, takeoff_duration, hover_height):
        # Total trajectory duration [s]

        # Time spent performing the minimum‑jerk climb [s]
        self.takeoff_duration = takeoff_duration

        # Target hover altitude [m]
        self.hover_height = hover_height

    # ------------------------------------------------------------------
    @staticmethod
    def _min_jerk(t, T, h0, h1):
        """
        Compute a 5th‑order minimum‑jerk trajectory segment.

        Args:
            t:  Current time within the segment [s]
            T:  Total segment duration [s]
            h0: Initial height [m]
            h1: Final height [m]

        Returns:
            pos, vel, acc: Position, velocity, acceleration at time t
        """
        tau = t / T
        tau2 = tau * tau
        tau3 = tau2 * tau
        tau4 = tau3 * tau
        tau5 = tau4 * tau

        dh = h1 - h0

        pos = h0 + dh * (10*tau3 - 15*tau4 + 6*tau5)
        vel = (dh / T) * (30*tau2 - 60*tau3 + 30*tau4)
        acc = (dh / T**2) * (60*tau - 180*tau2 + 120*tau3)

        return pos, vel, acc

    # ------------------------------------------------------------------
    def evaluate(self, t):
        """
        Evaluate the trajectory at time t.

        Returns:
            [pos_ref, vel_ref, acc_ref, status]
            status = 1.0 while active, 0.0 after completion
        """
        # Clamp time to valid range
        t = max(0.0, min(t, self.takeoff_duration))

        # Takeoff phase → minimum‑jerk climb
        if t <= self.takeoff_duration:
            pos, vel, acc = self._min_jerk(
                t, self.takeoff_duration, 0.0, self.hover_height
            )
        # Hover phase → constant altitude
        else:
            pos, vel, acc = self.hover_height, 0.0, 0.0

        status = 1.0 if t < self.takeoff_duration else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def run_segment(self, dt=0.01):
        """
        Plot position, velocity, and acceleration over time.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self.takeoff_duration + dt, dt)
        results = np.array([self.evaluate(t) for t in times])

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]

        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle("Takeoff Trajectory")
        plt.tight_layout()
        plt.show()


class LandingTrajectory:
    """
    Smooth vertical landing trajectory:
    - Starts at hover_height
    - Follows a 5th‑order minimum‑jerk descent to ground level
    - Then stays at 0 m for the remainder of the duration
    """

    def __init__(self, landing_duration, hover_height):
        # Total trajectory duration [s]

        # Time spent descending using minimum‑jerk [s]
        self.landing_duration = landing_duration

        # Initial hover altitude [m]
        self.hover_height = hover_height

    # ------------------------------------------------------------------
    @staticmethod
    def _min_jerk(t, T, h0, h1):
        """
        Compute a 5th‑order minimum‑jerk trajectory segment.
        Identical to TakeoffTrajectory._min_jerk.
        """
        tau = t / T
        tau2 = tau * tau
        tau3 = tau2 * tau
        tau4 = tau3 * tau
        tau5 = tau4 * tau

        dh = h1 - h0

        pos = h0 + dh * (10*tau3 - 15*tau4 + 6*tau5)
        vel = (dh / T) * (30*tau2 - 60*tau3 + 30*tau4)
        acc = (dh / T**2) * (60*tau - 180*tau2 + 120*tau3)

        return pos, vel, acc

    # ------------------------------------------------------------------
    def evaluate(self, t):
        """
        Evaluate the landing trajectory at time t.

        Returns:
            [pos_ref, vel_ref, acc_ref, status]
        """
        t = max(0.0, min(t, self.landing_duration))

        # Landing phase → minimum‑jerk descent
        if t <= self.landing_duration:
            pos, vel, acc = self._min_jerk(
                t, self.landing_duration, self.hover_height, 0.0
            )
        # Ground phase → stay at 0 m
        else:
            pos, vel, acc = 0.0, 0.0, 0.0

        status = 1.0 if t < self.landing_duration else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def run_segment(self, dt=0.01):
        """
        Plot position, velocity, and acceleration over time.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self.landing_duration + dt, dt)
        results = np.array([self.evaluate(t) for t in times])

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]

        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle("Landing Trajectory")
        plt.tight_layout()
        plt.show()


class HoverTrajectory:
    """
    Constant-altitude hover trajectory.
    Useful as a simple reference segment between takeoff and landing.

    Args:
        duration:      Total hover duration [s]
        hover_height:  Fixed altitude [m]
    """

    def __init__(self, duration, hover_height):
        self.duration = duration
        self.hover_height = hover_height

    # ------------------------------------------------------------------
    def evaluate(self, t):
        """
        Evaluate the hover trajectory at time t.

        Returns:
            [pos_ref, vel_ref, acc_ref, status]
        """
        t = max(0.0, min(t, self.duration))

        pos = self.hover_height
        vel = 0.0
        acc = 0.0

        status = 1.0 if t < self.duration else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def run_segment(self, dt=0.01):
        """
        Plot position, velocity, and acceleration over time.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self.duration + dt, dt)
        results = np.array([self.evaluate(t) for t in times])

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]

        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle("Hover Trajectory")
        plt.tight_layout()
        plt.show()
class Orchestrator:
    """
    Manages the sequence of trajectory segments: takeoff, hover, playing and landing.
    """

    def __init__(self, takeoff_duration, hover_duration, landing_duration, hover_height ,num_periods):
        self.takeoff = TakeoffTrajectory(takeoff_duration, hover_height)
        self.hover = HoverTrajectory(hover_duration, hover_height)
        self.landing = LandingTrajectory(landing_duration, hover_height)
        self.ocp_yoyo = OCPYoyoTrajectory(num_periods=num_periods)
        self.status = "takeoff"
        self.x0 = x0_val # Initial state for the OCP segment

    def run(self):
        if self.status == "takeoff":
        
            print("Starting Takeoff Segment")
            self.takeoff.run_segment()
            self.status = "hover"
        elif self.status == "hover":
            print("Starting Hover Segment")
            self.hover.run_segment()
            self.status = "ocp_yoyo"
        elif self.status == "ocp_yoyo":
            print("Starting OCP Yoyo Segment")
            self.ocp_yoyo.run_segment(self.x0)
            self.status = "landing"
        elif self.status == "landing":
            print("Starting Landing Segment")
            self.landing.run_segment()
            self.status = "done"
        else:

            self.hover.run_segment()
            self.status = "done"
            print("All segments completed.")

       