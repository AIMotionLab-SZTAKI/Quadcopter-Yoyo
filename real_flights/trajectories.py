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
from identification.dynamics import g,compute_theta
from utils.parameters import N ,params,dt_min,x0_val
from state_estimation.kalman_filter import EKF
from utils.support import ts
import numpy as np


def solver_worker(x0, output_q, controller):
    # Background process that solves one OCP segment.
    # Runs ACADOS with initial state x0 and returns pos/vel/acc splines.

    controller.x0_val = x0

    try:
        # Run ACADOS solver
        pos, vel, acc = controller.solve()
        print(f"[{ts()}] Done EVENT-BASED WORKER")

        # Send successful result back to main process
        output_q.put({
            "pos": pos,
            "vel": vel,
            "acc": acc,
            "emergency": False,
            "timestamp": time.time()
        })

    except Exception as e:
        # ACADOS failed → emergency fallback
        print(f"[{ts()}] WORKER SOLVE FAILED – EMERGENCY MODE: {e}")
      
        output_q.put({
            "emergency": True,
            "error": str(e),
        })

class OCPYoyoTrajectory:
    """
    Manages event-based MPC trajectory segments.
    First segment is solved synchronously.
    Later segments are solved asynchronously in a worker process.
    """

    def __init__(self, num_periods):
        self.num_periods = num_periods          # total OCP segments
        self.actual_periods = 0                 # segments solved so far
        self.x0 = None                          # initial state for each segment
        self.acados_error_flag = False          # emergency flag

        # Main ACADOS controller instance
        self.controller = Controller_Acados(self.x0, N, params)

        # Cubic spline references for pos/vel/acc
        self.pos_ref = None
        self.vel_ref = None
        self.acc_ref = None

        self.worker_done = False                # async worker finished?
        self.T = 0                              # duration of current spline
        self.max_computing_time = 0.5           # minimum time before switching

        # Async worker communication
        self.output_q = Queue()
        self.worker = None


    def start_segment_solve(self, x0):
        """
        Start solving the next OCP segment.
        First segment → synchronous solve.
        Later segments → asynchronous worker process.
        """
        self.x0 = x0
        self.controller.x0_val = x0

        if self.actual_periods == 0:
            # First segment solved in blocking mode
            print(f"[{ts()}] FIRST SOLVE START")
            try:
                pos, vel, acc = self.controller.solve()
                print(f"[{ts()}] FIRST SOLVE DONE – SPLINE INITIALIZED")
                self._update_splines(pos, vel, acc)
            except Exception as e:
                print(f"[{ts()}] FIRST SOLVE FAILED – EMERGENCY MODE: {e}")
                self.acados_error_flag=True
            return

        # Later segments solved asynchronously
        print(f"[{ts()}] STARTING EVENT-BASED WORKER (x0={x0})")
        self.output_q = Queue()

        self.worker = Process(
            target=solver_worker,
            args=(x0, self.output_q, self.controller),
            daemon=True
        )
        self.worker.start()



    def _poll_worker_result(self):
        """
        Check if the async worker has produced a new solution.
        If yes, update splines and clean up the worker.
        """
        if self.worker is None:
            return

        if not self.output_q.empty():
            msg = self.output_q.get()
            self.acados_error_flag = msg["emergency"]
            if self.acados_error_flag==True:
                self.worker.join()
                self.worker = None
                return    
            # Update spline references
            self._update_splines(msg["pos"], msg["vel"], msg["acc"])

            # Worker finished → join and clear
            self.worker.join()
            self.worker = None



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



    def evaluate(self, t):
        """
        Evaluate the current spline at time t.
        If enough time passed, check for new worker results.
        """
        if t >= self.max_computing_time:
            self._poll_worker_result()

        pos = float(self.pos_ref(t))
        vel = float(self.vel_ref(t))
        acc = float(self.acc_ref(t))

        status = 1.0 if t < self.T else 0.8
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
class SinusoidalTrajectory:
    """
    Vertical trajectory: takeoff → sinusoidal hover → land.

    Takeoff and landing use 5th-order minimum-jerk polynomials (zero position,
    velocity, and acceleration at ground contact). The sinusoidal phase tracks

        z(t) = hover_height + amplitude * sin(2π * frequency * t)

    which starts and ends at hover_height so position is continuous at phase
    boundaries. Velocity is NOT zero at those boundaries; the downstream
    controller is expected to handle the step in velocity reference.

    Args:
        takeoff_duration:  Time to climb from 0 to hover_height [s].
        landing_duration:  Time to descend from hover_height to 0 [s].
        hover_height:      Centre altitude of the sinusoid [m].
        amplitude:         Half-amplitude of the sinusoid [m].
        frequency:         Oscillation frequency [Hz].
        num_periods:       Number of complete oscillations.
    """

    def __init__(self, takeoff_duration, landing_duration,
                 hover_height, amplitude, frequency, num_periods):
        if amplitude >= hover_height:
            raise ValueError("amplitude must be less than hover_height to avoid going below ground")

        self.takeoff_duration = takeoff_duration
        self.landing_duration = landing_duration
        self.hover_height     = hover_height
        self.amplitude        = amplitude
        self.frequency        = frequency
        self.num_periods      = num_periods

        self._sine_duration = num_periods / frequency
        self._t1 = takeoff_duration
        self._t2 = takeoff_duration + self._sine_duration
        self._t3 = takeoff_duration + self._sine_duration + landing_duration
        self.duration = self._t3

    # ------------------------------------------------------------------
    @staticmethod
    def _min_jerk(t, T, h0, h1):
        """5th-order minimum-jerk segment from h0 to h1 over duration T."""
        tau  = t / T
        tau2 = tau * tau
        tau3 = tau2 * tau
        tau4 = tau3 * tau
        tau5 = tau4 * tau
        dh  = h1 - h0
        pos = h0 + dh * (10*tau3 - 15*tau4 + 6*tau5)
        vel = (dh / T)    * (30*tau2 - 60*tau3 + 30*tau4)
        acc = (dh / T**2) * (60*tau  - 180*tau2 + 120*tau3)
        return pos, vel, acc

    # ------------------------------------------------------------------
    def evaluate(self, t):
        """Return [pos_ref, vel_ref, acc_ref, status] at trajectory time t [s]."""
        t = max(0.0, min(t, self._t3))

        if t <= self._t1:
            pos, vel, acc = self._min_jerk(t, self.takeoff_duration, 0.0, self.hover_height)
        elif t <= self._t2:
            ts   = t - self._t1
            w    = 2.0 * math.pi * self.frequency
            pos  = self.hover_height + self.amplitude * math.sin(w * ts)
            vel  = self.amplitude * w * math.cos(w * ts)
            acc  = -self.amplitude * w * w * math.sin(w * ts)
        else:
            pos, vel, acc = self._min_jerk(t - self._t2, self.landing_duration,
                                           self.hover_height, 0.0)

        status = 1.0 if t < self._t3 else 0.8
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def plot(self, dt=0.01):
        """Plot position, velocity, and acceleration vs time."""
        import numpy as np
        import matplotlib.pyplot as plt

        times   = np.arange(0.0, self._t3 + dt, dt)
        results = np.array([self.evaluate(t) for t in times])

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]
        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle(f"Sinusoidal Trajectory  "
                     f"(A={self.amplitude} m, f={self.frequency} Hz, "
                     f"N={self.num_periods})")
        plt.tight_layout()
        plt.show()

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

        status = 1.0 if t < self.T else 0.8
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
        print(t)
        # Landing phase → minimum‑jerk descent
        if t <= self.T:
            pos, vel, acc = self._min_jerk(
                t, self.T, self.hover_height, 0.0
            )
        # Ground phase → stay at 0 m
        else:
            pos, vel, acc = 0.0, 0.0, 0.0

        status = 1.0 if t < self.T else 0.8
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

        status = 1.0 if t < self.T else 0.8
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
    High‑level trajectory state machine controlling the full vertical motion:
    TAKEOFF → HOVER → OCP YOYO → LANDING → DONE.
    Handles:
        - selecting the active trajectory generator,
        - EKF state estimation,
        - emergency detection,
        - transitions between phases,
        - safe fallback behaviour.
    """

    def __init__(self, takeoff_duration, hover_duration, landing_duration,
                 hover_height, num_periods, ekf_debug_flag=True):
        # Predefined trajectory primitives
        self.takeoff   = TakeoffTrajectory(takeoff_duration, hover_height)
        self.hover     = HoverTrajectory(hover_duration, hover_height)
        self.landing   = LandingTrajectory(landing_duration, hover_height)
        self.ocp_yoyo  = OCPYoyoTrajectory(num_periods)

        # Optional sinusoidal debug trajectory (bypasses OCP)
        self.sinusoidal = SinusoidalTrajectory(
            takeoff_duration=3.0,
            landing_duration=3.0,
            hover_height=0.7,
            amplitude=0.3,
            frequency=0.5,
            num_periods=4
        )

        # Initial orchestrator state
        self.status = "init"              # state machine entry point
        self.x = [100,0,0.1,0]            # initial EKF state estimate, will be overwrite in the first
                                          # period of the yoyo ocp
        self.actual_periods = self.ocp_yoyo.actual_periods
        self.num_periods = num_periods

        # Active trajectory generator (updated by state machine)
        self.active_paradigm = self.takeoff
        self.local_time_begin = 0         # timestamp of current segment start

        # EKF instance for state estimation
        self.filter = EKF(
            params["r0"], params["alpha"], params["m"], params["J"],
            params["L"], 0.001, params["beta"], self.x
        )

        # Logging buffers
        self.setpoints = []
        self.timestamps = []
        self.filter_outputs = []

        # Flags
        self.start_flag = False           # external trigger to start OCP
        self.emergency_flag = False       # exeternal trigger to emergency landing
        self.debug_flag = ekf_debug_flag  # use sinusoid instead of OCP
        self.sp = None                    # last setpoint

        # Measurement logs
        self.z_meas_points = []
        self.h_meas_points = []

        self.ocp_z_meas_points=[]
        self.ocp_h_meas_points=[]
        self.ocp_h_ddot_points=[]
        self.ocp_filter_outputs=[]
        self.ocp_timestamps=[]
        self.z_prev=None
        self.h_prev=None
    def check_emergency(self):
        """
        Detect unsafe physical conditions:
            - h > 2 m (too high)
            - z < 0.1 m (string slack / invalid geometry)
            - commanded height sp[0] > 2 m
        If no setpoint exists yet (sp=None), only state-based checks are used.
        """
        if self.sp is None:
            return (
                self.x[2] > 2 or
                g(self.x, params["L"], params["r0"], params["alpha"])[0] < 0.1
            )
        else:
            return (
                self.x[2] > 2 or
                g(self.x, params["L"], params["r0"], params["alpha"])[0] < 0.1 or
                self.sp[0] > 2
            )

    def init_orchestrator(self):
        """
        Initialize the first active trajectory:
            - Debug mode → sinusoidal trajectory
            - Normal mode → minimum‑jerk takeoff, and OCP
        """
        if self.debug_flag:
            self.active_paradigm = self.sinusoidal
            self.T = self.sinusoidal.duration
            self.status = "debug"
            self.filter.x = self.x[0:4]   
        else:
            self.active_paradigm = self.takeoff
            self.T = self.takeoff.T
            self.status = "takeoff"

    def evaluate(self, t, z_meas_param, h_meas_param):
        """
        Main orchestrator loop executed every control cycle.
        Steps:
            1. Log measurements
            2. Initialize if needed
            3. Check emergency conditions
            4. Evaluate active trajectory 
            5. Run state transitions
            6. Run EKF update
            7. Return current setpoint
        """

        z_meas = self.z_prev
        h_meas = self.h_prev

        # update if new measurement arrived
        if z_meas_param is not None:
            z_meas = z_meas_param
            self.z_prev = z_meas_param

        if h_meas_param is not None:
            h_meas = h_meas_param
            self.h_prev = h_meas_param
        # Log measurements
        if z_meas is None or h_meas is None:
            # This happens only int the very first iteration
            print("Previous measurements and current measurements are both None.")
            return [0, 0, 0, 1]
        self.z_meas_points.append(z_meas)
        self.h_meas_points.append(h_meas)
        # Initialization based on the debuging mode
        if self.status == "init":
            self.init_orchestrator()
       
        
        
        # Emergency check (ACADOS failure or physical instability)
        # The first part is needed because we would set always the landing parameters
        if self.status!="emergency"  and (self.status !="debug" and (self.ocp_yoyo.acados_error_flag or self.check_emergency()) or self.emergency_flag):
            self.status = "emergency"
            self.local_time_begin = t
            self.active_paradigm = self.landing
            self.active_paradigm.T=6
            self.active_paradigm.hover_height=self.x[2]
            

        

        # TAKEOFF → HOVER
        if self.status == "takeoff":
            self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
            if self.sp[3]<1 and self.sp[3] > 0:  # segment finished
                self.local_time_begin = t
                self.status = "hover"
                self.active_paradigm = self.hover

        # HOVER → OCP YOYO
        # Start first OCP solve
        elif self.status == "hover":
            self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
            if (self.sp[3]<1 and self.sp[3] > 0) and self.start_flag:
                self.local_time_begin = t
                self.status = "ocp_yoyo"
                self.active_paradigm = self.ocp_yoyo
                
                # TODO
                self.x=np.array([compute_theta(z_meas,params["L"],h_meas,params["r0"],params["alpha"]),0,h_meas,0,dt_min])
                #THIS IS FOR ONLY THE OFFLINE DEUBG
                self.x=x0_val
                print(x0_val)
                
                self.ocp_yoyo.start_segment_solve(self.x)
                self.actual_periods = self.ocp_yoyo.actual_periods

        # OCP YOYO → next OCP or LANDING
        elif self.status == "ocp_yoyo":
            self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
            self.actual_periods = self.ocp_yoyo.actual_periods

            # Continue solving next OCP segment 
            # TODO: This is not a good conditon in real flight.
            # The output of EKF filter will decide when the
            # nect cycle begins not the sp, it is need to be REVISITED
            # (self.filter.toggle is False) is the indicator when the collision is happening
            if (self.sp[3]<1 and self.sp[3] > 0) and self.actual_periods < self.num_periods:
                self.local_time_begin = t
                #EKF is used to feedback the controller
                self.ocp_yoyo.start_segment_solve(self.x)
            
            # All OCP segments completed → landing
            # TODO
            # The problem is the same as in the previous if condition
             # (self.filter.toggle is False) is the indicator when the collision is happening
            if (self.sp[3]<1 and self.sp[3] > 0) and self.actual_periods == self.num_periods:
                self.local_time_begin = t
                self.status = "landing"
                self.active_paradigm = self.landing
                self.active_paradigm.hover_height=self.x[2]

        # LANDING → DONE
        elif self.status == "landing":
            self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
            if (self.sp[3]<1 and self.sp[3] > 0):
                self.status = "done"
               

        # We are doing an emergency landing if
        # the SPACE is pressed or the emergency conditions are met
        elif self.status =="emergency":
            self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
            if(self.sp[3] < 1 and self.sp[3] > 0):
                self.status = "done"
              
                
        # DONE → idle setpoint
        elif self.status == "done":
            self.sp = [0, 0, 0, 1]

        # DEBUG → sinusoid
        elif self.status == "debug":
            self.active_paradigm = self.sinusoidal
            self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
            if (self.sp[3]<1 and self.sp[3] > 0):
                self.status = "done"



        # Log setpoint and EKF output
        self.setpoints.append(self.sp)
        if self.status=="ocp_yoyo":
            self.ocp_h_meas_points.append(h_meas)
            self.ocp_z_meas_points.append(z_meas)
            self.ocp_h_ddot_points.append(self.sp[2])
            self.ocp_filter_outputs.append(self.x[0:4])
            self.ocp_timestamps.append(t)

       
        # TODO
        # Ofc the real feedback  is the output of the EKF
        self.filter_outputs.append(self.x[0:4])
        self.timestamps.append(t)
        print(f"Time:{t:.4f}, Status:{self.status}, sp:{self.sp}")
        self.x = np.concatenate([np.array(self.filter.step(z_meas, h_meas, self.sp[2])).flatten(),         
                                                    [dt_min]])
         
        self.x=x0_val
        
        
        return self.sp

    def plot_setpints(self):
        # Plot streamed setpoints (h, h_dot, h_ddot)
        setpoints = np.array(self.setpoints)
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.timestamps, setpoints[:,0], color="tab:blue")
        axs[0].set_ylabel("h [m]")
        axs[0].grid(True)

        axs[1].plot(self.timestamps, setpoints[:,1], color="tab:orange")
        axs[1].set_ylabel("h_dot [m/s]")
        axs[1].grid(True)

        axs[2].plot(self.timestamps, setpoints[:,2], color="tab:green")
        axs[2].set_ylabel("h_ddot [m/s²]")
        axs[2].set_xlabel("time [s]")
        axs[2].grid(True)

        plt.suptitle("Trajectory streamed setpoints")
        plt.show()

    def plot_filter_outputs(self):
        # Plot EKF outputs (theta, theta_dot, h, h_dot), aka the state of the yoyo during the flight
        filter_outputs = np.array(self.filter_outputs)
        fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.timestamps, filter_outputs[:,0], color="tab:blue")
        axs[0].set_ylabel("theta [rad]")
        axs[0].grid(True)

        axs[1].plot(self.timestamps, filter_outputs[:,1], color="tab:orange")
        axs[1].set_ylabel("theta_dot [rad/s]")
        axs[1].grid(True)

        axs[2].plot(self.timestamps, filter_outputs[:,2], color="tab:green")
        axs[2].set_ylabel("h [m]")
        axs[2].grid(True)

        axs[3].plot(self.timestamps, filter_outputs[:,3], color="tab:green")
        axs[3].set_ylabel("h_dot [m/s]")
        axs[3].set_xlabel("time [s]")
        axs[3].grid(True)

        plt.suptitle("Filter outputs")
        plt.show()

    def plot_filter_error(self):
        # Plot EKF estimation errors for h and z
        z_meas_points = np.array(self.z_meas_points)
        h_meas_points = np.array(self.h_meas_points)
        filter_outputs = np.array(self.filter_outputs)

        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.timestamps,
                    h_meas_points - filter_outputs[:,2],
                    color="tab:blue")
        axs[0].set_ylabel("h error [m]")
        axs[0].grid(True)

        axs[1].plot(self.timestamps,
                    z_meas_points - g(filter_outputs,
                                      params["L"], params["r0"], params["alpha"])[0],
                    color="tab:orange")
        axs[1].set_ylabel("z error [m]")
        axs[1].set_xlabel("time [s]")
        axs[1].grid(True)

        plt.suptitle("EKF estimation errors")
        plt.show()
    def plot_h_meas_vs_setpoint_vs_h_filter(self):
        # Convert logs to arrays
        h_meas_points = np.array(self.h_meas_points)
        setpoints = np.array(self.setpoints)          # convert list → array
        filter_outputs = np.array(self.filter_outputs)

        # Extract h_setpoint and h_EKF
        h_setpoints = setpoints[:, 0]                 # h reference
        h_EKF = filter_outputs[:, 2]                  # EKF estimated h

        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Plot measured h minus setpoint h
        axs[0].plot(self.timestamps,
                    h_meas_points - h_setpoints,
                    color="tab:blue")
        axs[0].set_ylabel("h_meas - h_setpoint [m]")
        axs[0].set_xlabel("time [s]")
        axs[0].grid(True)

        # Plot measured h minus EKF h
        axs[1].plot(self.timestamps,
                    h_meas_points - h_EKF,
                    color="tab:orange")
        axs[1].set_ylabel("h_meas - h_EKF [m]")
        axs[1].set_xlabel("time [s]")
        axs[1].grid(True)

        plt.suptitle("Difference between measured h, EKF h, and setpoint h")
        plt.show()
    def plot_for_filter_calibration(self):
        h_meas_points = np.array(self.h_meas_points)
        z_meas_points= np.array(self.z_meas_points)
        setpoints = np.array(self.setpoints)
        h_ddot = np.array(setpoints[:,2])
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        # Plot measured h minus setpoint h
        axs[0].plot(self.timestamps,
                    h_meas_points,
                    color="tab:blue")
        axs[0].set_ylabel("h_meas[m]")
        axs[0].set_xlabel("time [s]")
        axs[0].grid(True)

        # Plot measured h minus EKF h
        axs[1].plot(self.timestamps,
                    z_meas_points,
                    color="tab:orange")
        axs[1].set_ylabel("z_meas[m]")
        axs[1].set_xlabel("time [s]")
        axs[1].grid(True)


         # Plot measured h minus EKF h
        axs[2].plot(self.timestamps,
                    h_ddot,
                    color="tab:orange")
        axs[2].set_ylabel("h_ddot[m/s^2]")
        axs[2].set_xlabel("time [s]")
        axs[2].grid(True)

        plt.suptitle("The measured h and measured z points with the acceleration")
        plt.show()
    def save_for_filter_calibration(self):
        # Create folder if it doesn't exist
        save_dir = "measurements/real_flights"
        os.makedirs(save_dir, exist_ok=True)

        h_meas_points = np.array(self.h_meas_points)
        z_meas_points = np.array(self.z_meas_points)
        setpoints = np.array(self.setpoints)
        h_ddot = np.array(setpoints[:,2])
        np.savetxt(os.path.join(save_dir, "z_meas.csv"), z_meas_points, delimiter=",")
        np.savetxt(os.path.join(save_dir, "h_meas.csv"), h_meas_points, delimiter=",")
        np.savetxt(os.path.join(save_dir, "times.csv"), self.timestamps, delimiter=",")
        np.savetxt(os.path.join(save_dir, "h_ddot.csv"), h_ddot, delimiter=",")
    def save_for_real_flight_ocp(self):
         # Create folder if it doesn't exist
        save_dir = "measurements/real_flights/ocp/"
        os.makedirs(save_dir, exist_ok=True)

        h_meas_points = np.array(self.ocp_h_meas_points)
        z_meas_points = np.array(self.ocp_z_meas_points)
        states = np.array(self.ocp_filter_outputs)
        h_ddot = np.array(self.ocp_h_ddot_points)
        np.savetxt(os.path.join(save_dir, "z_meas.csv"), z_meas_points, delimiter=",")
        np.savetxt(os.path.join(save_dir, "h_meas.csv"), h_meas_points, delimiter=",")
        np.savetxt(os.path.join(save_dir, "times.csv"), self.timestamps, delimiter=",")
        np.savetxt(os.path.join(save_dir, "h_ddot.csv"), h_ddot, delimiter=",")
        np.savetxt(os.path.join(save_dir, "states.csv"), states, delimiter=",")

    def plot_ocp_data(self):
        """Plot OCP measurements, control input and EKF states."""

        h_meas_points = np.array(self.ocp_h_meas_points)
        z_meas_points = np.array(self.ocp_z_meas_points)
        h_ddot = np.array(self.ocp_h_ddot_points)
        filter_outputs = np.array(self.ocp_filter_outputs)

        # -----------------------------
        # Figure 1: Measurements
        # -----------------------------
        fig1, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.ocp_timestamps, h_meas_points, color="tab:blue")
        axs[0].set_ylabel("h_meas [m]")
        axs[0].grid(True)

        axs[1].plot(self.ocp_timestamps, z_meas_points, color="tab:orange")
        axs[1].set_ylabel("z_meas [m]")
        axs[1].grid(True)

        axs[2].plot(self.ocp_timestamps, h_ddot, color="tab:green")
        axs[2].set_ylabel("h_ddot [m/s²]")
        axs[2].set_xlabel("time [s]")
        axs[2].grid(True)

        fig1.suptitle("OCP measurements")
        fig1.tight_layout()

        # -----------------------------
        # Figure 2: EKF states
        # -----------------------------
        fig2, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

        axs[0].plot(self.ocp_timestamps, filter_outputs[:, 0], color="tab:red")
        axs[0].set_ylabel("theta [rad]")
        axs[0].grid(True)

        axs[1].plot(self.ocp_timestamps, filter_outputs[:, 1], color="tab:purple")
        axs[1].set_ylabel("theta_dot [rad/s]")
        axs[1].grid(True)

        axs[2].plot(self.ocp_timestamps, filter_outputs[:, 2], color="tab:brown")
        axs[2].set_ylabel("h [m]")
        axs[2].grid(True)

        axs[3].plot(self.ocp_timestamps, filter_outputs[:, 3], color="tab:pink")
        axs[3].set_ylabel("h_dot [m/s]")
        axs[3].set_xlabel("time [s]")
        axs[3].grid(True)

        fig2.suptitle("OCP filter outputs")
        fig2.tight_layout()

        plt.show()



