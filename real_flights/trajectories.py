import atexit
import array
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
from identification.dynamics import g
from utils.parameters import N ,params,x0_val
from state_estimation.kalman_filter import EKF
from utils.support import ts
import numpy as np



def solver_worker(x0, output_q, controller):
    print(f"[{ts()}] STARTING EVENT-BASED WORKER (x0={x0})")
    controller.x0_val = x0

    try:
        pos, vel, acc = controller.solve()
        print(f"[{ts()}] Done EVENT-BASED WORKER")
        output_q.put({
            "pos": pos,
            "vel": vel,
            "acc": acc,
            "emergency": False,
            "timestamp": time.time()
        })
    except Exception as e:
        print(f"[{ts()}] WORKER SOLVE FAILED – EMERGENCY MODE: {e}")

    
        output_q.put({
            "pos": pos,
            "vel": vel,
            "acc": acc,
            "emergency": True,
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
        self.acados_error_flag = False
        # Main ACADOS controller (used only for the first synchronous solve)
        self.controller = Controller_Acados(self.x0, N, params)

        # Current active spline references
        self.pos_ref = None
        self.vel_ref = None
        self.acc_ref = None

        # Flag indicating whether a new solution has arrived
        self.worker_done = False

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
            try:
                pos, vel, acc = self.controller.solve()
                print(f"[{ts()}] FIRST SOLVE DONE – SPLINE INITIALIZED")
                self._update_splines(pos, vel, acc)
            except Exception as e:
                print(f"[{ts()}] FIRST SOLVE FAILED – EMERGENCY MODE: {e}")
                self.acados_error_flag = True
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
            self.acados_error_flag=msg["emergency"]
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
        self.actual_periods += 1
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

        pos = float(self.pos_ref(t))
        vel = float(self.vel_ref(t))
        acc = float(self.acc_ref(t))
        status = 1.0 if t < self.T else 0.0
        return [pos, vel, acc, status]


    # ------------------------------------------------------------------
    def plot_segment(self, x0, dt=0.01):
        """
        Run one full trajectory segment:
        - start solving the segment
        - evaluate the reference over time
        - plot the results
        """
        self.x0 = x0
        print(f"[{ts()}] EVAL SEGMENT START")
        self.start_segment_solve(x0)
        if self.acados_error_flag==False:
            times   = np.arange(0.0, self.T, dt)
            results = []

            for t in times:
                time.sleep(0.02)  # simulate real-time evaluation
                print(f"[{ts()}] t={t:.3f}s")
                results.append(self.evaluate(t))

            results = np.array(results)
            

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
        self.T = takeoff_duration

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
        t = max(0.0, min(t, self.T))

        # Takeoff phase → minimum‑jerk climb
        if t <= self.T:
            pos, vel, acc = self._min_jerk(
                t, self.T, 0.0, self.hover_height
            )
        # Hover phase → constant altitude
        else:
            pos, vel, acc = self.hover_height, 0.0, 0.0

        status = 1.0 if t < self.T else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def plot_segment(self, dt=0.01):
        """
        Plot position, velocity, and acceleration over time.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self.T + dt, dt)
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
        self.T = landing_duration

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
        t = max(0.0, min(t, self.T))

        # Landing phase → minimum‑jerk descent
        if t <= self.T:
            pos, vel, acc = self._min_jerk(
                t, self.T, self.hover_height, 0.0
            )
        # Ground phase → stay at 0 m
        else:
            pos, vel, acc = 0.0, 0.0, 0.0

        status = 1.0 if t < self.T else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def plot_segment(self, dt=0.01):
        """
        Plot position, velocity, and acceleration over time.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self.T + dt, dt)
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
        self.T = duration
        self.hover_height = hover_height

    # ------------------------------------------------------------------
    def evaluate(self, t):
        """
        Evaluate the hover trajectory at time t.

        Returns:
            [pos_ref, vel_ref, acc_ref, status]
        """
        t = max(0.0, min(t, self.T))

        pos = self.hover_height
        vel = 0.0
        acc = 0.0

        status = 1.0 if t < self.T else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def plot_segment(self, dt=0.01):
        """
        Plot position, velocity, and acceleration over time.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self.T + dt, dt)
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
        self.ocp_yoyo = OCPYoyoTrajectory(num_periods)
        self.status = "takeoff"
        self.x = x0_val # Initial state for the OCP segment
        self.actual_periods = self.ocp_yoyo.actual_periods
        self.num_periods = num_periods
        self.active_paradigm=self.takeoff
        self.local_time_begin=0
        self.T=takeoff_duration
        self.filter=EKF(params["r0"],params["alpha"],params["m"],params["J"],params["L"],0.001,params["beta"],self.x)
        self.setpoints = []      
        self.timestamps = [] 
        self.start_flag=False
    def check_emergency(self):
        return self.x[2]>2 or g(self.x,params["L"],params["r0"],params["alpha"])[0]<0.1

    def plot_segments(self):
        """
        Plot the currently active trajectory segment.
        If the OCP solver has ever failed (acados_error_flag == True),
        the system switches into EMERGENCY mode and plots a safe hover spline.
        """

        # Update the number of completed OCP periods
        self.actual_periods = self.ocp_yoyo.actual_periods

        # ---------------------------------------------------------
        # EMERGENCY MODE CHECK
        # ---------------------------------------------------------
        if self.check_emergency():
            print("[EMERGENCY] Dangerous state → switching to emergency mode")
            self.status = "emergency"

            # Emergency hover: hold current height for a long duration
            h0 = self.x[2]
            self.hover.hover_height = h0
            self.hover.T = 1000

            # Plot the emergency spline
            self.hover.plot_segment()
            return

        if self.ocp_yoyo.acados_error_flag:
            print("[EMERGENCY] ACADOS failure detected → switching to emergency mode")
            self.status = "emergency"

            # Emergency hover: hold current height for a long duration
            h0 = self.x[2]
            self.hover.hover_height = h0
            self.hover.T = 1000

            # Plot the emergency spline
            self.hover.plot_segment()
            return

        # ---------------------------------------------------------
        # NORMAL OPERATION
        # ---------------------------------------------------------
        if self.status == "takeoff":
            print("Starting Takeoff Segment")
            self.takeoff.plot_segment()
            self.status = "hover"

        elif self.status == "hover":
            print("Starting Hover Segment")
            self.hover.plot_segment()
            self.status = "ocp_yoyo"

        elif self.status == "ocp_yoyo":
            print("Starting OCP Yoyo Segment")
            self.ocp_yoyo.plot_segment(self.x)

            # Decide whether to continue OCP or switch to landing
            if self.ocp_yoyo.actual_periods < self.num_periods:
                self.status = "ocp_yoyo"
            else:
                self.status = "landing"

        elif self.status == "landing":
            print("Starting Landing Segment")
            self.landing.plot_segment()
            self.status = "done"

        elif self.status == "done":
            print("All segments completed.")
            self.hover.plot_segment()
            self.status = "done"

        elif self.status == "emergency":
            print("[EMERGENCY] Plotting emergency hover segment")
            h0 = self.x[2]
            self.hover.hover_height = h0
            self.hover.T = 1000
            self.hover.plot_segment()

    def evaluate(self, t, measured_z=0, measured_h=0):
        """
        Evaluate the active trajectory paradigm at time t.
        Handles state transitions between takeoff → hover → OCP yoyo → landing → done.
        If the OCP solver has ever failed (acados_error_flag == True),
        the system switches immediately into EMERGENCY mode and returns a safe setpoint.
        """
        
        # ---------------------------------------------------------
        # EMERGENCY MODE CHECK
        # ---------------------------------------------------------
        # If ACADOS failed at any point, the OCP yoyo controller sets acados_error_flag = True.
        # In this case, the orchestrator must immediately switch to a safe emergency output.


        if self.ocp_yoyo.acados_error_flag or self.check_emergency():
            # Emergency: hold current height, zero velocity/acceleration, status=1 (active)
            self.status="emergency"
            

        # ---------------------------------------------------------
        # NORMAL OPERATION: evaluate the active trajectory
        # ---------------------------------------------------------
        if self.status != "emergency":
            sp = self.active_paradigm.evaluate(t - self.local_time_begin)

        # ---------------------------------------------------------
        # STATE MACHINE: TAKEOFF → HOVER
        # ---------------------------------------------------------
        if self.status == "takeoff":
            # sp[3] == 0 means the current segment has finished
            if sp[3] == 0:
                self.local_time_begin = t
                self.status = "hover"
                self.active_paradigm = self.hover

        # ---------------------------------------------------------
        # STATE MACHINE: HOVER → OCP YOYO
        # ---------------------------------------------------------
        elif self.status == "hover":
            if sp[3] == 0 and self.start_flag:
                self.local_time_begin = t
                self.status = "ocp_yoyo"
                self.active_paradigm = self.ocp_yoyo

                # Start solving the first OCP segment
                self.ocp_yoyo.start_segment_solve(self.x)
                self.actual_periods = self.ocp_yoyo.actual_periods

        # ---------------------------------------------------------
        # STATE MACHINE: OCP YOYO → next OCP YOYO or LANDING
        # ---------------------------------------------------------
        elif self.status == "ocp_yoyo":
            self.actual_periods = self.ocp_yoyo.actual_periods

            # Continue solving next OCP segment
            if sp[3] == 0 and self.actual_periods < self.num_periods:
                self.local_time_begin = t
                self.status = "ocp_yoyo"
                self.ocp_yoyo.start_segment_solve(self.x)

            # All OCP periods completed → switch to landing
            if sp[3] == 0 and self.actual_periods == self.num_periods:
                self.local_time_begin = t
                self.status = "landing"
                self.active_paradigm = self.landing

        # ---------------------------------------------------------
        # STATE MACHINE: LANDING → DONE
        # ---------------------------------------------------------
        elif self.status == "landing":
            if sp[3] == 0:
                self.status = "done"
                self.active_paradigm = self.landing

                # Force landing to zero height and long duration
                self.active_paradigm.hover_height = 0
                self.active_paradigm.T = 600

        # ---------------------------------------------------------
        # FINAL STATE: DONE
        # ---------------------------------------------------------
        elif self.status == "done":
            # Output a stable idle setpoint
            sp = [0, 0, 0, 1]


        # ---------------------------------------------------------
        # Emergeny STATE: Acados error and usntable states
        # ---------------------------------------------------------
        elif self.status == "emergency":
            # Output a stable idle setpoint
            sp = [1, 0, 0, 1]
        self.setpoints.append(sp)
        self.timestamps.append(t)
        return sp
    def plot_setpints(self):


        setpoints = np.array(self.setpoints)  # ha még nem volt átalakítva

        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.timestamps, setpoints[:,0], label="h", color="tab:blue")
        axs[0].set_ylabel("h [m]")
        axs[0].grid(True)

        axs[1].plot(self.timestamps, setpoints[:,1], label="h_dot", color="tab:orange")
        axs[1].set_ylabel("h_dot [m/s]")
        axs[1].grid(True)

        axs[2].plot(self.timestamps, setpoints[:,2], label="h_ddot", color="tab:green")
        axs[2].set_ylabel("h_ddot [m/s²]")
        axs[2].set_xlabel("time [s]")
        axs[2].grid(True)

        plt.suptitle("Trajectory streamed setpoints (h, h_dot, h_ddot)")
        plt.show()