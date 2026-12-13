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
from trajectory_optimization.controller_Acados_ShrinkingHorizon import Controller_Acados_ShrinkingHorizon
from identification.dynamics import g,compute_theta
from utils.parameters import N ,params,dt_min,h_max,h_min,grav
from state_estimation.kalman_filter import EKF
from utils.support import ts
import numpy as np



def rk4_step_theta_np(x, u, dt):
    # NumPy version of dynamics.rk4_step_theta (no CasADi overhead in the real-time loop)
    def f(x):
        r = params["r0"] + params["alpha"] * x[0]
        I = params["J"] + params["m"] * r**2
        return np.array([x[1], -params["m"] * r * (grav + u + params["alpha"] * x[1]**2) / I])
    k1 = f(x)
    k2 = f(x + dt/2 * k1)
    k3 = f(x + dt/2 * k2)
    k4 = f(x + dt * k3)
    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)


def solver_worker_loop(request_q, output_q):
    # Persistent background process that solves the OCP segments.
    # It is started once, before the flight, so no fork/join happens
    # inside the real-time loop. The controller (and its warm-start
    # parameters dt_old_param / u_old_param) lives only in this process.

    try:
        controller = Controller_Acados(None, N, params)
    except Exception as e:
        output_q.put({"ready": False, "error": str(e)})
        return
    output_q.put({"ready": True})

    while True:
        request = request_q.get()
        if request is None:             # shutdown request
            break
        request_id, x0 = request
        controller.x0_val = x0

        try:
            # Run ACADOS solver
            pos, vel, acc = controller.solve()
            print(f"[{ts()}] Done EVENT-BASED WORKER")
            # Send successful result back to main process
            # u_old_param / dt_old_param are what the NEXT solve assumes the
            # drone flies until that solve is ready, so send them along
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
            # ACADOS failed → emergency fallback
            print(f"[{ts()}] WORKER SOLVE FAILED – EMERGENCY MODE: {e}")

            output_q.put({
                "id": request_id,
                "emergency": True,
                "error": str(e),
            })

class OCPYoyoTrajectory:
    """
    Manages event-based MPC trajectory segments.
    Segments are solved asynchronously in one persistent worker process,
    which is started in the constructor (before the flight).

    While a new segment is being solved, the drone flies exactly what the
    OCP assumes for that time: the previous control u_old_param[i] on a
    dt_old_param grid, integrated from the new initial state x0.
    """

    def __init__(self, num_periods):
        self.num_periods = num_periods          # total OCP segments
        self.actual_periods = 0                 # segments solved so far
        self.x0 = None                          # initial state for each segment
        self.acados_error_flag = False          # emergency flag

        # Cubic spline references for pos/vel/acc
        self.pos_ref = None
        self.vel_ref = None
        self.acc_ref = None

        self.max_computing_time = params["max_computing_time"]    # minimum time before switching
        self.T = self.max_computing_time

        # Async worker communication
        self.request_q = Queue()
        self.output_q = Queue()
        self.request_id = 0                     # id of the latest solve request
        self.pending = False                    # waiting for a worker result?

        # Control the next OCP assumes before its solution is ready
        # (copy of the worker's u_old_param / dt_old_param)
        self.u_hold = None
        self.dt_hold = None
        self.T_hold_ocp = 0.0                   # length of the OCP's old phase

        self.worker = Process(
            target=solver_worker_loop,
            args=(self.request_q, self.output_q),
            daemon=True
        )
        self.worker.start()

        # Block until the worker has built the ACADOS solver
        msg = self.output_q.get()
        if not msg["ready"]:
            raise RuntimeError(f"ACADOS worker could not start: {msg['error']}")


    def start_segment_solve(self, x0):
        """
        Send a new OCP segment to the persistent worker (non-blocking)
        and switch to the hold reference until its solution arrives.
        """
        self.x0 = x0

        if self.u_hold is None:
            # First segment: the OCP has no old phase (dt_old_param = 1000),
            # so just hold x0 until its solution arrives
            self._set_constant_hold(x0)
        else:
            self._set_previous_control_hold(x0)

        print(f"[{ts()}] STARTING EVENT-BASED WORKER (x0={x0})")
        self.request_id += 1
        self.request_q.put((self.request_id, x0))
        self.pending = True
        self.actual_periods += 1


    def _set_constant_hold(self, x0):
        h0 = float(x0[2])
        self.pos_ref = lambda t: h0
        self.vel_ref = lambda t: 0.0
        self.acc_ref = lambda t: 0.0
        self.T = self.max_computing_time
        self.T_hold_ocp = 0.0


    def _set_previous_control_hold(self, x0):
        # Same as the switching dynamics in Controller_Acados.create_model:
        # node i lasts dt_hold and uses u_hold[i], starting from x0
        u = self.u_hold
        dt = self.dt_hold
        n = len(u)

        h = np.empty(n + 1)
        v = np.empty(n + 1)
        h[0], v[0] = float(x0[2]), float(x0[3])
        for i in range(n):
            h[i+1] = h[i] + v[i] * dt + 0.5 * u[i] * dt**2
            v[i+1] = v[i] + u[i] * dt

        def node(t):
            i = min(max(int(t // dt), 0), n - 1)
            return i, min(t - i * dt, dt)

        def pos(t):
            i, tau = node(t)
            return h[i] + v[i] * tau + 0.5 * u[i] * tau**2

        def vel(t):
            i, tau = node(t)
            return v[i] + u[i] * tau

        def acc(t):
            return u[node(t)[0]]

        self.pos_ref, self.vel_ref, self.acc_ref = pos, vel, acc
        self.T = n * dt

        n_old = sum(1 for i in range(n)
                    if (i + 0.05) * dt < self.max_computing_time)
        self.T_hold_ocp = n_old * dt


    def _poll_worker_result(self, t):

        if not self.pending:
            return

        try:
            msg = self.output_q.get_nowait()
        except queue.Empty:
            return

        # Result of an older request that was superseded → ignore it
        if msg["id"] != self.request_id:
            return

        self.pending = False
        self.acados_error_flag = msg["emergency"]
        if self.acados_error_flag:
            print(f"[{ts()}] ACADOS ERROR: {msg['error']}")
            return

        if t > self.T_hold_ocp > 0:
            print(f"[{ts()}] WARNING: solution arrived at t={t:.3f}s, "
                  f"after the OCP's old phase ({self.T_hold_ocp:.3f}s)")

        # Hold profile for the next segment
        self.u_hold = msg["u_hold"]
        self.dt_hold = msg["dt_hold"]

        spline_result = self._update_splines(
            msg["pos"],
            msg["vel"],
            msg["acc"]
        )
        if spline_result is False:
            self.acados_error_flag = True


    def _update_splines(self, pos, vel, acc):

        dt = 0.001
        n = len(pos)
        self.T = (n - 1) * dt

        t_nodes = np.linspace(0, self.T, n)

        try:
            pos_ref = CubicSpline(t_nodes, pos)
            vel_ref = CubicSpline(t_nodes, vel)
            acc_ref = CubicSpline(t_nodes, acc)

        except Exception as e:
            print(f"[{ts()}] SPLINE CREATION FAILED: {e}")
            return False

        # Csak akkor írjuk felül a jelenlegi spline-okat,
        # ha mindhárom sikeresen létrejött
        self.pos_ref = pos_ref
        self.vel_ref = vel_ref
        self.acc_ref = acc_ref

        print(f"[{ts()}] NEW SPLINE READY (T={self.T:.3f}s)")
        return True


    def evaluate(self, t):
        """
        Evaluate the current reference at segment time t.
        The new spline also starts at x0 and its first part is the same
        hold phase, so it can be switched in as soon as it arrives.
        """

        self._poll_worker_result(t)

        # Hold the end of the spline instead of extrapolating the cubic
        t_ref = min(t, self.T)

        pos = float(self.pos_ref(t_ref))
        vel = float(self.vel_ref(t_ref))
        acc = float(self.acc_ref(t_ref))

        status = 1.0 if t < self.T else 0.8
        return [pos, vel, acc, status ,0]

    # ------------------------------------------------------------------
    def close(self):
        """
        Stop the worker process. Call only after the flight, never inside
        the real-time loop.
        """
        if self.worker is not None and self.worker.is_alive():
            self.request_q.put(None)
            self.worker.join(timeout=2.0)
            if self.worker.is_alive():
                self.worker.terminate()
        self.worker = None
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
        self.servo_flag=0
        self.toggle=True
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
            if self.toggle:
                self.servo_flag=1
                self.toggle=False
            else:
                self.servo_flag=0            
            ts   = t - self._t1
            w    = 2.0 * math.pi * self.frequency
            pos  = self.hover_height + self.amplitude * math.sin(w * ts)
            vel  = self.amplitude * w * math.cos(w * ts)
            acc  = -self.amplitude * w * w * math.sin(w * ts)
        else:
            pos, vel, acc = self._min_jerk(t - self._t2, self.landing_duration,
                                           self.hover_height, 0.0)

        status = 1.0 if t < self._t3 else 0.8
        return [pos, vel, acc, status,self.servo_flag]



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
        return [pos, vel, acc, status,0]

    # ------------------------------------------------------------------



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

        status = 1.0 if t < self.T else 0.8
        return [pos, vel, acc, status,0]

   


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
    def evaluate(self, t,release_flag=0):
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
        return [pos, vel, acc, status,release_flag]

   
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
        hover_height, num_periods, streaming_dt=0.02, debug_flag=True):
        # Predefined trajectory primitives
        self.takeoff   = TakeoffTrajectory(takeoff_duration, hover_height)
        self.hover     = HoverTrajectory(hover_duration, hover_height)
        self.landing   = LandingTrajectory(landing_duration, hover_height)
        self.ocp_yoyo  = OCPYoyoTrajectory(num_periods)
        self.release_error_flag=False
        self.release_timer=0
        # Optional sinusoidal debug trajectory (bypasses OCP)
        self.sinusoidal = SinusoidalTrajectory(
            takeoff_duration=0.0,
            landing_duration=0.0,
            hover_height=hover_height,
            amplitude=0.3,
            frequency=0.3,
            num_periods=num_periods
        )

        # Initial orchestrator state
        self.status = "init"              # state machine entry point
        self.x = None                     # initial EKF state estimate, will be overwrite in the first
                                          # period of the yoyo ocp
        self.actual_periods = self.ocp_yoyo.actual_periods
        self.num_periods = num_periods
        self.dt = streaming_dt
        # Active trajectory generator (updated by state machine)
        self.active_paradigm = self.takeoff
        self.local_time_begin = 0         # timestamp of current segment start
        # EKF instance for state estimation
        

        # Logging buffers
        self.setpoints = []
        self.timestamps = []
        self.filter_outputs = []
        self.filter_timestamps= []
        self.collisions = []
        # Flags
        self.start_flag = False           # external trigger to start OCP
        self.emergency_flag = False       # exeternal trigger to emergency landing
        self.debug_flag = debug_flag  # use sinusoid instead of OCP
        self.sp = None                    # last setpoint

        # Measurement logs
        self.z_meas_points = []
        self.h_meas_points = []

        self.ocp_z_meas_points=[]
        self.ocp_h_meas_points=[]
        self.ocp_h_ddot_points=[]
        self.ocp_setpoints=[]
        self.ocp_filter_outputs=[]
        self.ocp_ctrl_states=[]
        self.ocp_timestamps=[]
        # Controller's own state estimate (open-loop prediction from x0)
        self.x_ctrl=None
        self.ctrl_request_id=None
        self.t_ctrl_prev=None
        self.h_ddot_ctrl_prev=0.0
        self.z_prev=None
        self.h_prev=None
        self.filter=None
        # Release detection (hover_release): EKF starts when the string is
        # release_dz longer than at rest, the first OCP after
        # release_settle_ticks EKF steps
        self.release_dz = 0.01
        self.release_settle_ticks = 3
        self.release_rest_offset = None
        self.release_detected = False
        self.release_ekf_steps = 0
    def _check_emergency_by_state(self,h_meas,z_meas):


        if self.sp is None:
            if self.x[2] > h_max:
                print("The drone height is exceed the h_max by the measuremnt")
            if  g(self.x, params["L"], params["r0"], params["alpha"])[0] < 0.17:
                print("The yoyo height below is then the platform")          
            return (
                self.x[2] > h_max or
                g(self.x, params["L"], params["r0"], params["alpha"])[0] < 0.17
            )
        else:
            if self.x[2] > h_max or h_meas>h_max:
                print("The drone height is exceed the h_max by the measuremnt")
            if  g(self.x, params["L"], params["r0"], params["alpha"])[0] < 0.17 or z_meas < 0.17:
                print("The yoyo height below is then the platform")
            if self.sp[0] > h_max:
                print("The drone height is exceed the h_max by the control")
            return (
                self.x[2] > h_max or
                g(self.x, params["L"], params["r0"], params["alpha"])[0] < 0.17 or
                self.sp[0] > h_max or h_meas>h_max or z_meas < 0.17
            )

    def _init_orchestrator(self,t):

        self._set_state(t,"takeoff",self.takeoff)
        
    def _log_measurements(self,z_meas_param, h_meas_param,t):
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

        
        if z_meas is not None and h_meas is not None:
            self.z_meas_points.append(z_meas)
            self.h_meas_points.append(h_meas)
            self.timestamps.append(t)
        return z_meas,h_meas
    def _check_emergency(self,t,h_meas,z_meas):
        if  self.status =="hover" and self.release_error_flag:
            self._set_state(t,"emergency",self.landing)
            self.active_paradigm.T = 10
            # FEED_BACK
            self.active_paradigm.hover_height = h_meas
        if (self.status == "ocp_yoyo" or self.status == "debug") and  (
            self.ocp_yoyo.acados_error_flag or self._check_emergency_by_state(h_meas,z_meas) or self.emergency_flag or self.release_error_flag):
            self._set_state(t,"emergency",self.landing)
            self.active_paradigm.T = 10
            # FEED_BACK
            self.active_paradigm.hover_height = h_meas
    def _update_orchestrator_state_machine(self, t, z_meas, h_meas):
        # Log collisions (separate from the transition chain, so it does not
        # block the ocp_yoyo / emergency transitions below)
        if self.filter is not None and (self.status == "debug" or self.status== "ocp_yoyo" or self.status == "emergency" or self.status == "hover_release"):
            if self.filter.collision_event:

                self.collisions.append(t)

        # TAKEOFF → HOVER
        if self.status == "takeoff":

            if self.sp[3] < 1 and self.sp[3] > 0:  # segment finished
                self._set_state(t,"hover",self.hover)


        # HOVER → OCP YOYO
        # Start first OCP solve
        elif self.status == "hover":
            if h_meas-z_meas> 0.25:
                print("Release error, the yoyo relleased to soon.")
                self.release_error_flag=True

            if (self.sp[3] < 1 and self.sp[3] > 0) and self.start_flag:
                self.x = np.array([compute_theta(z_meas,params["L"],h_meas,params["r0"],params["alpha"]),0,h_meas,0,dt_min])
                self.filter = EKF(
                    params["r0"], params["alpha"], params["m"], params["J"],
                    params["L"], self.dt, params["beta"], self.x[0:4]
                )
                self._set_state(t,"hover_release",self.hover)
              
                self.x = np.array([compute_theta(z_meas,params["L"],h_meas,params["r0"],params["alpha"]),0,h_meas,0,dt_min])
                
                self.hover.T = 0.51
                self.sp[-1] = 1
                # The yoyo hangs at rest now; the EKF starts stepping only when
                # the release is seen in the measurements (servo delay), the
                # first OCP is solved from the EKF state after that
                self.release_rest_offset = h_meas - z_meas
                self.release_detected = False
                self.release_ekf_steps = 0

        elif self.status == "hover_release":
            self.sp[-1] = 0

            # Release detection: the string is longer than at rest
            dz = (h_meas - z_meas) - self.release_rest_offset
            if not self.release_detected and dz > self.release_dz:
                self.release_detected = True
                # Free fall from rest over dz: z_ddot = -g*m*r^2/(J+m*r^2)
                theta = compute_theta(z_meas,params["L"],h_meas,params["r0"],params["alpha"])
                r = params["r0"] + params["alpha"] * theta
                a = grav * params["m"] * r**2 / (params["J"] + params["m"] * r**2)
                theta_dot = -np.sqrt(2 * a * dz) / r
                self.filter.x = np.array([theta, theta_dot, h_meas, 0.0])
                self.x = np.array([theta, theta_dot, h_meas, 0.0, dt_min])
                print(f"Release detected (dz={dz*1000:.1f} mm), EKF started with theta_dot={theta_dot:.1f}")

            ekf_settled = self.release_detected and self.release_ekf_steps >= self.release_settle_ticks
            timeout = self.sp[3] < 1 and self.sp[3] > 0
            if ekf_settled or timeout:
                if not self.release_detected:
                    # Fallback (no release seen): start as before, from the
                    # measurement; a stuck yoyo is caught by release_timer
                    print("Release not detected before the timeout, starting from the measurement")
                    self.x = np.array([compute_theta(z_meas,params["L"],h_meas,params["r0"],params["alpha"]),0,h_meas,0,dt_min])
                    self.filter.x = self.x[0:4].copy()
                    self.release_detected = True

                if not self.debug_flag:
                    self._set_state(t,"ocp_yoyo",self.ocp_yoyo)
                    # First segment starts from the EKF state, t = 0 of its
                    # plan is now, as for every later segment
                    self.ocp_yoyo.start_segment_solve(self.x)
                    self.actual_periods = self.ocp_yoyo.actual_periods

                else:
                    self._set_state(t,"debug",self.hover)
             
                   
                    self.active_paradigm.T = 10

                    
        
        # OCP YOYO → next OCP or LANDING
        elif self.status == "ocp_yoyo":
            self.actual_periods = self.ocp_yoyo.actual_periods
            
            # Continue solving next OCP segment 
            if self.filter.collision_event is True and self.actual_periods < self.num_periods:
                self.local_time_begin = t
                #EKF is used to feedback the controller
                self.ocp_yoyo.start_segment_solve(self.x)
            
            # All OCP segments completed → landing
          
            if self.filter.collision_event is True  and self.actual_periods == self.num_periods:
                self._set_state(t,"landing",self.landing)
                self.active_paradigm.hover_height=self.x[2]


        elif self.status =="debug":
            if self.sp[3]<1 and self.sp[3] > 0:
                self._set_state(t,"landing",self.landing)
                self.active_paradigm.hover_height=self.x[2]
        # LANDING → DONE
        elif self.status == "landing":
            if self.sp[3]<1 and self.sp[3] > 0:
                self.status = "done"
                print(f"status : {self.status}")

        # We are doing an emergency landing if
        # the SPACE is pressed or the emergency conditions are met
        elif self.status =="emergency":
            
            if self.sp[3] < 1 and self.sp[3] > 0:
                self.status = "done"
                print(f"status : {self.status}")

        # DONE → idle setpoint
        elif self.status == "done":
            self.sp = [0, 0, 0, 0, 0]


        # Yoyo, detach system checks

        if self.status == "ocp_yoyo" or self.status =="debug":
            if h_meas-z_meas>params["L"]+0.1:
                print("The yoyo detach from the drone")
                self.emergency_flag=True
            if h_meas-z_meas< 0.2:
                self.release_timer+=1
            elif h_meas-z_meas> 0.2:
                self.release_timer=0
            if self.release_timer>15:
                print("Release error, the yoyo did not released.")
                self.release_error_flag=True
            self.ocp_h_meas_points.append(h_meas)
            self.ocp_z_meas_points.append(z_meas)
            self.ocp_h_ddot_points.append(self.sp[2])
            self.ocp_setpoints.append(list(self.sp))
            self.ocp_filter_outputs.append(self.x[0:4])
            self.ocp_ctrl_states.append(self._update_controller_state(t))
            self.ocp_timestamps.append(t)
    def _update_controller_state(self,t):
        """
        State the controller plans with: [theta, theta_dot] starts from the
        x0 of the current OCP segment and is propagated open loop with the
        commanded h_ddot, [h, h_dot] are the setpoints.
        """
        if self.x_ctrl is None or self.ocp_yoyo.request_id != self.ctrl_request_id:
            # New segment: reset to the x0 sent to the OCP (EKF state in debug mode)
            x0 = self.ocp_yoyo.x0 if self.ocp_yoyo.x0 is not None else self.x
            self.x_ctrl = np.array(x0[0:2], dtype=float)
            self.ctrl_request_id = self.ocp_yoyo.request_id
        else:
            self.x_ctrl = rk4_step_theta_np(self.x_ctrl, self.h_ddot_ctrl_prev, t - self.t_ctrl_prev)
        self.t_ctrl_prev = t
        self.h_ddot_ctrl_prev = self.sp[2]
        return [self.x_ctrl[0], self.x_ctrl[1], self.sp[0], self.sp[1]]

    def _set_state(self,t,status,paradigm):
        self.local_time_begin = t
        self.status = status
        self.active_paradigm = paradigm
        print(f"Status changed: {self.status}")

    def _update_state_by_EKF(self,t, z_meas, h_meas):
        x_est = self.filter.step(z_meas,h_meas,self.sp[2])
        self.filter_outputs.append(x_est)
        self.filter_timestamps.append(t)
        self.x = np.concatenate([x_est.copy().flatten(),[dt_min]])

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
    

        [z_meas,h_meas]=self._log_measurements(z_meas_param,h_meas_param,t)
        if z_meas is None or h_meas is None:
            return [0, 0, 0, 1, 0]
        if self.status == "init":
            self._init_orchestrator(t)
        self._check_emergency(t,h_meas,z_meas)
       
        self.sp = self.active_paradigm.evaluate(t - self.local_time_begin)
        # Log setpoint and EKF output
        self.setpoints.append(self.sp)
       
        self._update_orchestrator_state_machine(t, z_meas, h_meas)
        if self.status =="debug" or self.status =="ocp_yoyo":
            self._update_state_by_EKF(t,z_meas, h_meas)
        elif self.status == "hover_release" and self.release_detected:
            self._update_state_by_EKF(t,z_meas, h_meas)
            self.release_ekf_steps += 1
        
        return self.sp

    def plot_setpoints(self):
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

        axs[0].plot(self.filter_timestamps, filter_outputs[:,0], color="tab:blue")
        axs[0].set_ylabel("theta [rad]")
        axs[0].grid(True)

        axs[1].plot(self.filter_timestamps, filter_outputs[:,1], color="tab:orange")
        axs[1].set_ylabel("theta_dot [rad/s]")
        axs[1].grid(True)

        axs[2].plot(self.filter_timestamps, filter_outputs[:,2], color="tab:green")
        axs[2].set_ylabel("h [m]")
        axs[2].grid(True)

        axs[3].plot(self.filter_timestamps, filter_outputs[:,3], color="tab:green")
        axs[3].set_ylabel("h_dot [m/s]")
        axs[3].set_xlabel("time [s]")
        axs[3].grid(True)
        for collision_time in self.collisions:
            for ax in axs:
                ax.axvline(
                    collision_time,
                    color="red",
                    alpha=0.5,
                    linestyle="--"
                )
        plt.suptitle("Filter outputs")
        plt.show()

    def plot_z_meas_vs_z_pred(self):
        filter_outputs = np.asarray(self.ocp_filter_outputs)

        # filter_outputs shape expected: (N, 4)
        # x = [theta, theta_dot, h, h_dot]
        theta = filter_outputs[:, 0]
        h = filter_outputs[:, 2]

        # Predicted yoyo height from observation equation
        z_pred = (
            h
            - params["L"]
            + params["r0"] * theta
            + 0.5 * params["alpha"] * theta**2
        )

        # Real measured yoyo height
        z_meas = np.asarray(self.ocp_z_meas_points)

        # Timestamps
        t = np.asarray(self.ocp_timestamps)

        # Make sure lengths match
        n = min(len(t), len(z_meas), len(z_pred))

        t = t[:n]
        z_meas = z_meas[:n]
        z_pred = z_pred[:n]

        fig, axs = plt.subplots(
            2,
            1,
            figsize=(10, 8),
            sharex=True
        )

        # 1. Measured vs predicted yoyo height
        axs[0].plot(
            t,
            z_meas,
            label="Measured z",
            color="tab:blue"
        )

        axs[0].plot(
            t,
            z_pred,
            label="Predicted z",
            color="tab:orange",
            linestyle="--"
        )

        axs[0].set_ylabel("Yoyo height z [m]")
        axs[0].set_title("Measured vs predicted yoyo height")
        axs[0].legend()
        axs[0].grid(True)

        # 2. Prediction error
        z_error = z_meas - z_pred

        axs[1].plot(
            t,
            z_error,
            color="tab:red",
            label="z_meas - z_pred"
        )

        axs[1].axhline(
            0,
            color="black",
            linestyle="--",
            alpha=0.5
        )

        axs[1].set_ylabel("Error [m]")
        axs[1].set_xlabel("Time [s]")
        axs[1].set_title("Prediction error")
        axs[1].legend()
        axs[1].grid(True)

        # Plot collisions
        
        for collision_time in self.collisions:
            for ax in axs:
                ax.axvline(
                    collision_time,
                    color="red",
                    alpha=0.2,
                    linestyle="--"
                )

        plt.tight_layout()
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

        ocp_h_meas_points = np.array(self.ocp_h_meas_points)
        ocp_z_meas_points = np.array(self.ocp_z_meas_points)
        ocp_states = np.array(self.ocp_filter_outputs)
        ocp_ctrl_states = np.array(self.ocp_ctrl_states)
        ocp_h_ddot = np.array(self.ocp_h_ddot_points)
        np.savetxt(os.path.join(save_dir, "z_meas.csv"), ocp_z_meas_points, delimiter=",")
        np.savetxt(os.path.join(save_dir, "h_meas.csv"), ocp_h_meas_points, delimiter=",")
        np.savetxt(os.path.join(save_dir, "times.csv"), self.ocp_timestamps, delimiter=",")
        np.savetxt(os.path.join(save_dir, "h_ddot.csv"), ocp_h_ddot, delimiter=",")
        np.savetxt(os.path.join(save_dir, "states.csv"), ocp_states, delimiter=",")
        np.savetxt(os.path.join(save_dir, "ctrl_states.csv"), ocp_ctrl_states, delimiter=",")
    def save_setpoints(self):
        save_dir = "measurements/real_flights/ocp/"
        os.makedirs(save_dir, exist_ok=True)
        # Logged together with the other OCP data, so the rows match times.csv
        ocp_setpoints = np.array(self.ocp_setpoints)
        np.savetxt(os.path.join(save_dir, "setpoints.csv"), ocp_setpoints, delimiter=",")


    def plot_ocp_data(self):
        """Plot OCP measurements, control input and EKF states."""

        h_meas_points = np.array(self.ocp_h_meas_points)
        z_meas_points = np.array(self.ocp_z_meas_points)
        h_ddot = np.array(self.ocp_h_ddot_points)

        # -----------------------------
        # Figure 1: Measurements
        # -----------------------------
        fig1, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.ocp_timestamps, h_meas_points)
        axs[0].set_ylabel("h_meas [m]")
        axs[0].grid(True)

        axs[1].plot(self.ocp_timestamps, z_meas_points)
        axs[1].set_ylabel("z_meas [m]")
        axs[1].grid(True)

        axs[2].plot(self.ocp_timestamps, h_ddot)
        axs[2].set_ylabel("h_ddot [m/s²]")
        axs[2].set_xlabel("time [s]")
        axs[2].grid(True)


        

        # -----------------------------
        # Collision times
        # -----------------------------
        for collision_time in self.collisions:
            for ax in axs:
                ax.axvline(
                    collision_time,
                    color="red",
                    alpha=0.5,
                    linestyle="--"
                )

        fig1.suptitle("OCP measurements")
        fig1.tight_layout()

        self.plot_filter_outputs()


def solver_worker_loop_shrinking_horizon(request_q, output_q):
    # Persistent background process of the shrinking-horizon controller, same
    # role as solver_worker_loop. t_offset of a request is None at an impact,
    # at a re-plan it is the time elapsed in the running plan.

    try:
        controller = Controller_Acados_ShrinkingHorizon(None, N, params)
    except Exception as e:
        output_q.put({"ready": False, "error": str(e)})
        return
    output_q.put({"ready": True})

    while True:
        request = request_q.get()
        if request is None:             # shutdown request
            break
        request_id, x0, t_offset = request

        try:
            plan = controller.solve_from(x0, t_offset)
            output_q.put({
                "id": request_id,
                "pos": plan["pos"],
                "vel": plan["vel"],
                "acc": plan["acc"],
                "solve_time": plan["solve_time"],
                # What the next impact solve assumes the drone flies until it
                # is ready (only the impact solves change it)
                "u_hold": np.array(controller.u_old_param, dtype=float),
                "dt_hold": float(controller.dt_old_param),
                "emergency": False,
            })

        except Exception as e:
            print(f"[{ts()}] SHRINKING HORIZON WORKER SOLVE FAILED: {e}")
            output_q.put({
                "id": request_id,
                "emergency": True,
                "error": str(e),
            })


class OCPYoyoTrajectoryShrinkingHorizon(OCPYoyoTrajectory):
    """
    Shrinking-horizon trajectory segments.

    At an impact the plan until the next impact is solved as by
    OCPYoyoTrajectory: while it is being solved the drone flies the previous
    control (u_hold on a dt_hold grid), which the OCP models as its hold phase.

    Then every replan_period the OCP is solved again from the current state
    with the fast solver and without hold phase: the drone keeps flying the
    running plan until the solution arrives, and the new plan is entered at
    the elapsed time (its part that belongs to the solve time is skipped).
    """

    def __init__(self, num_periods, replan_period=0.1, min_remaining_time=0.2):
        # OCPYoyoTrajectory.__init__ is not called: it would start the
        # event-based worker
        self.num_periods = num_periods
        self.actual_periods = 0
        self.x0 = None
        self.acados_error_flag = False

        self.pos_ref = None
        self.vel_ref = None
        self.acc_ref = None
        self.T = 0.0

        self.replan_period = replan_period
        self.min_remaining_time = min_remaining_time
        self.plan_t0 = 0.0                  # segment time where the running plan starts
        self.request_t0 = 0.0               # segment time of the latest request
        self.request_is_replan = False
        self.has_plan = False               # False until the plan of the impact arrives
        self.next_replan = replan_period    # next re-plan time on the segment clock

        # Control the next impact solve assumes before its solution is ready
        self.max_computing_time = params["max_computing_time"]
        self.u_hold = None
        self.dt_hold = None
        self.T_hold_ocp = 0.0

        # Logs. time_offset is the segment start, set by the orchestrator
        self.time_offset = 0.0
        self.switch_log = []                # [t, is_replan, delay, jump_h, jump_h_dot, T]
        self.failed_replans = 0

        self.request_q = Queue()
        self.output_q = Queue()
        self.request_id = 0
        self.pending = False

        self.worker = Process(
            target=solver_worker_loop_shrinking_horizon,
            args=(self.request_q, self.output_q),
            daemon=True
        )
        self.worker.start()

        msg = self.output_q.get()
        if not msg["ready"]:
            raise RuntimeError(f"ACADOS worker could not start: {msg['error']}")


    def _send_request(self, x0, t, t_offset):
        self.x0 = x0
        self.request_t0 = t
        self.request_is_replan = t_offset is not None
        self.request_id += 1
        self.request_q.put((self.request_id, x0, t_offset))
        self.pending = True


    def start_segment_solve(self, x0):
        """
        Solve the plan of a new segment (non-blocking). Until it arrives the
        drone flies the hold phase of the OCP (the first segment has none, the
        drone keeps its velocity).
        """
        if self.u_hold is None:
            self._set_coast_hold(x0)
            self.T_hold_ocp = 0.0
        else:
            self._set_previous_control_hold(x0)
        self.plan_t0 = 0.0
        self.has_plan = False
        self.next_replan = self.replan_period

        print(f"[{ts()}] STARTING SHRINKING HORIZON SEGMENT (x0={x0})")
        self._send_request(x0, 0.0, None)
        self.actual_periods += 1


    def _set_coast_hold(self, x0):
        h0, v0 = float(x0[2]), float(x0[3])
        self.pos_ref = lambda t: h0 + v0 * t
        self.vel_ref = lambda t: v0
        self.acc_ref = lambda t: 0.0
        self.T = 1.0


    def request_replan(self, t, x0):
        """
        Solve again from x0 at segment time t, if it is time for it.
        Returns True when a request was sent.
        """
        if self.pending or not self.has_plan or t < self.next_replan:
            return False

        while self.next_replan <= t:
            self.next_replan += self.replan_period

        t_offset = t - self.plan_t0
        if self.T - t_offset <= self.min_remaining_time:
            return False

        self._send_request(x0, t, t_offset)
        return True


    def _poll_worker_result(self, t):

        if not self.pending:
            return

        try:
            msg = self.output_q.get_nowait()
        except queue.Empty:
            return

        # Any ACADOS error is an emergency: impact solve or re-plan (RTI), and
        # also when it belongs to an older request that was superseded
        if msg["emergency"]:
            if msg["id"] == self.request_id:
                self.pending = False
                if self.request_is_replan:
                    self.failed_replans += 1
            self.acados_error_flag = True
            print(f"[{ts()}] ACADOS ERROR → EMERGENCY: {msg['error']}")
            return

        # Result of an older request that was superseded → ignore it
        if msg["id"] != self.request_id:
            return

        self.pending = False
        is_replan = self.request_is_replan

        if not is_replan:
            if t > self.T_hold_ocp > 0:
                print(f"[{ts()}] WARNING: solution arrived at t={t:.3f}s, "
                      f"after the OCP's hold phase ({self.T_hold_ocp:.3f}s)")
            self.u_hold = msg["u_hold"]
            self.dt_hold = msg["dt_hold"]

        t_old = min(t - self.plan_t0, self.T)
        pos_old = float(self.pos_ref(t_old))
        vel_old = float(self.vel_ref(t_old))
        T_old = self.T

        if self._update_splines(msg["pos"], msg["vel"], msg["acc"]) is False:
            self.T = T_old
            self.acados_error_flag = True
            return

        self.plan_t0 = self.request_t0
        self.has_plan = True

        t_new = min(t - self.plan_t0, self.T)
        self.switch_log.append([
            self.time_offset + t,
            float(is_replan),
            t - self.request_t0,
            float(self.pos_ref(t_new)) - pos_old,
            float(self.vel_ref(t_new)) - vel_old,
            self.T,
        ])


    def evaluate(self, t):
        """
        Evaluate the running plan at segment time t.
        """

        self._poll_worker_result(t)

        t_plan = t - self.plan_t0
        t_ref = min(t_plan, self.T)

        pos = float(self.pos_ref(t_ref))
        vel = float(self.vel_ref(t_ref))
        acc = float(self.acc_ref(t_ref))

        status = 1.0 if t_plan < self.T else 0.8
        return [pos, vel, acc, status, 0]


class OrchestratorShrinkingHorizon(Orchestrator):
    """
    Same state machine as Orchestrator, with the shrinking-horizon trajectory
    in the OCP YOYO phase: the impacts start a new segment as before, and
    every replan_period the running plan is solved again.
    """

    def __init__(self, takeoff_duration, hover_duration, landing_duration,
        hover_height, num_periods, streaming_dt=0.02, debug_flag=True,
        replan_period=0.1, min_remaining_time=0.2):
        super().__init__(takeoff_duration, hover_duration, landing_duration,
            hover_height, num_periods, streaming_dt, debug_flag)

        # Orchestrator always starts the event-based worker, replace it
        self.ocp_yoyo.close()
        self.ocp_yoyo = OCPYoyoTrajectoryShrinkingHorizon(
            num_periods, replan_period, min_remaining_time
        )
        self.replan_times = []

    def evaluate(self, t, z_meas_param, h_meas_param):
        self.ocp_yoyo.time_offset = self.local_time_begin
        sp = super().evaluate(t, z_meas_param, h_meas_param)

        # After an impact the next tick starts a new segment instead
        if self.status == "ocp_yoyo" and not self.filter.collision_event:
            # Full fresh EKF state: the plan restarts from the real drone
            # height too, so the tracking error appears as a setpoint step
            # at the plan switch (logged in switch_log)
            if self.ocp_yoyo.request_replan(t - self.local_time_begin, self.x.copy()):
                self.replan_times.append(t)

        return sp

    def _update_controller_state(self, t):
        """
        State the controller plans with: all four states start from the x0 of
        the latest solve request and are propagated open loop with the
        commanded h_ddot, so h, h_dot are compared with the EKF the same way
        as theta, theta_dot (Orchestrator logs the setpoints for them).
        """
        if self.x_ctrl is None or self.ocp_yoyo.request_id != self.ctrl_request_id:
            x0 = self.ocp_yoyo.x0 if self.ocp_yoyo.x0 is not None else self.x
            self.x_ctrl = np.array(x0[0:4], dtype=float)
            self.ctrl_request_id = self.ocp_yoyo.request_id
        else:
            dt = t - self.t_ctrl_prev
            u = self.h_ddot_ctrl_prev
            theta, theta_dot = rk4_step_theta_np(self.x_ctrl[0:2], u, dt)
            h, h_dot = self.x_ctrl[2:4]
            self.x_ctrl = np.array([theta, theta_dot,
                                    h + h_dot * dt + 0.5 * u * dt**2, h_dot + u * dt])
        self.t_ctrl_prev = t
        self.h_ddot_ctrl_prev = self.sp[2]
        return list(self.x_ctrl)

    def plot_shrinking_horizon(self):
        # Streamed OCP setpoints, red dashed: impacts, grey dotted: re-plans
        setpoints = np.array(self.ocp_setpoints)
        fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axs[0].plot(self.ocp_timestamps, setpoints[:,0], color="tab:blue")
        axs[0].set_ylabel("h [m]")

        axs[1].plot(self.ocp_timestamps, setpoints[:,1], color="tab:orange")
        axs[1].set_ylabel("h_dot [m/s]")

        axs[2].plot(self.ocp_timestamps, setpoints[:,2], color="tab:green")
        axs[2].set_ylabel("h_ddot [m/s²]")
        axs[2].set_xlabel("time [s]")

        for ax in axs:
            for collision_time in self.collisions:
                ax.axvline(collision_time, color="red", alpha=0.5, linestyle="--")
            for replan_time in self.replan_times:
                ax.axvline(replan_time, color="grey", alpha=0.6, linestyle=":")
            ax.grid(True)

        plt.suptitle("Shrinking horizon setpoints")
        plt.show()

    def save_shrinking_horizon(self):
        save_dir = "measurements/real_flights/ocp/"
        os.makedirs(save_dir, exist_ok=True)
        # Columns: t, is_replan, delay, jump_h, jump_h_dot, T
        np.savetxt(os.path.join(save_dir, "replans.csv"),
                   np.array(self.ocp_yoyo.switch_log), delimiter=",")
