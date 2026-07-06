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

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from trajectory_optimization.controller_Acados import Controller_Acados
from utils.parameters import *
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

        status = 1.0 if t < self._t3 else 0.0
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
from multiprocessing import Process, Queue
from datetime import datetime
import numpy as np
from scipy.interpolate import CubicSpline


def ts():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def solver_worker(input_q, output_q, N, params):
    controller = Controller_Acados(None, N, params)
    print(f"[{ts()}] WORKER STARTED")

    while True:
        try:
            # non-blocking get
            x0 = input_q.get_nowait()
        except:
            # nincs új adat → worker idle
            continue

        if x0 is None:
            print(f"[{ts()}] WORKER STOP")
            break

        controller.x0_val = x0
        print(f"[{ts()}] WORKER SOLVE START (x0={x0})")

        pos, vel, acc = controller.solve()

        print(f"[{ts()}] WORKER SOLVE DONE – sending result")
        output_q.put({
            "done": True,
            "pos": pos,
            "vel": vel,
            "acc": acc
        })



class OCPYoyoTrajectory:
    def __init__(self, num_periods):
        self.num_periods      = num_periods
        self.actual_peroids   = 0
        self.x0               = None

        self.controller = Controller_Acados(self.x0, N, params)

        # régi spline-ok
        self.old_pos_ref = None
        self.old_vel_ref = None
        self.old_acc_ref = None

        # új spline-ok
        self.new_pos_ref = None
        self.new_vel_ref = None
        self.new_acc_ref = None
        self.done=False


        self.T = 0
        self.max_computing_time = 0.5   # <<< EZ A LÉNYEG: 0.5 s után új spline

        # worker process
        self.input_q  = Queue()
        self.output_q = Queue()
        self.worker   = Process(
            target=solver_worker,
            args=(self.input_q, self.output_q, N, params)
        )
        self.worker.start()

    # ------------------------------------------------------------------
    def solve_one_segment(self, x0):
        self.controller.x0_val = x0

        # FIRST ITERATION: synchronous → régi spline
        if self.actual_peroids == 0:
            print(f"[{ts()}] FIRST SOLVE START")
            pos, vel, acc = self.controller.solve()
            print(f"[{ts()}] FIRST SOLVE DONE – OLD spline set")
            self._update_old_splines(pos, vel, acc)
            return

        # későbbi iterációk → workernek küldjük
        print(f"[{ts()}] SENDING x0 TO WORKER (x0={x0})")
        self.input_q.put(x0)

    # ------------------------------------------------------------------
    def _try_update_from_queue(self):
        if not self.output_q.empty():
            msg = self.output_q.get()

            # msg egy dict → így kell kivenni
            self.done = msg["done"]
            pos = msg["pos"]
            vel = msg["vel"]
            acc = msg["acc"]

            print(f"[{ts()}] NEW RESULT RECEIVED → NEW spline update")
            self._update_new_splines(pos, vel, acc)
 


    # ------------------------------------------------------------------
    def _update_old_splines(self, pos, vel, acc):
        dt = 0.001
        T = len(pos) * dt
        t_nodes = np.arange(0, T, dt)

        self.old_pos_ref = CubicSpline(t_nodes, pos)
        self.old_vel_ref = CubicSpline(t_nodes, vel)
        self.old_acc_ref = CubicSpline(t_nodes, acc)

        self.T = T
        print(f"[{ts()}] OLD SPLINE SET (T={T:.3f}s)")

    def _update_new_splines(self, pos, vel, acc):
        dt = 0.001
        T = len(pos) * dt
        t_nodes = np.arange(0, T, dt)

        self.new_pos_ref = CubicSpline(t_nodes, pos)
        self.new_vel_ref = CubicSpline(t_nodes, vel)
        self.new_acc_ref = CubicSpline(t_nodes, acc)

        print(f"[{ts()}] NEW SPLINE READY (T={T:.3f}s)")

    # ------------------------------------------------------------------
    def evaluate(self, t):
        # menet közben is megnézzük, jött‑e új megoldás
        self._try_update_from_queue()
        print(t,self.done)
        # <<< EZ A LÉNYEG: IDŐALAPÚ VÁLTÁS >>>
        if self.done and t >= self.max_computing_time:

            pos = self.new_pos_ref(t)
            vel = self.new_vel_ref(t)
            acc = self.new_acc_ref(t)
        else:
            pos = self.old_pos_ref(t)
            vel = self.old_vel_ref(t)
            acc = self.old_acc_ref(t)

        return [pos, vel, acc, 0]

    # ------------------------------------------------------------------
    def eval_one_segment(self, x0, dt=0.01):
        self.x0 = x0
        print(f"[{ts()}] EVAL SEGMENT START")
        self.solve_one_segment(x0)

        import matplotlib.pyplot as plt

        times   = np.arange(0.0, self.T, dt)
        results = []

        for t in times:
            results.append(self.evaluate(t))

        results = np.array(results)

        self.actual_peroids += 1
       
           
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
    def close(self):
        self.input_q.put(None)
        self.worker.join()

class HoverTrajectory:
    """
    Smooth vertical trajectory: takeoff → hover → land.

    Takeoff and landing phases use a 5th-order minimum-jerk polynomial so that
    position, velocity, and acceleration are all zero at ground contact and
    continuous across phase boundaries.

    Args:
        duration:         Total trajectory duration [s]. hover_duration is
                          inferred as duration - takeoff_duration - landing_duration.
        takeoff_duration: Time spent climbing from 0 to hover_height [s].
        landing_duration: Time spent descending from hover_height to 0 [s].
        hover_height:     Target hover altitude [m].
        hover_duration:   Override hover time [s]. If provided, duration is ignored.
    """

    def __init__(self, duration, takeoff_duration, landing_duration, hover_height,
                 hover_duration=None):
        if hover_duration is None:
            hover_duration = duration - takeoff_duration - landing_duration
        if hover_duration < 0:
            raise ValueError("hover_duration is negative — check that takeoff + landing <= duration")

        self.duration = duration
        self.takeoff_duration = takeoff_duration
        self.hover_duration = hover_duration
        self.landing_duration = landing_duration
        self.hover_height = hover_height

        self._t1 = takeoff_duration
        self._t2 = takeoff_duration + hover_duration
        self._t3 = takeoff_duration + hover_duration + landing_duration


    # ------------------------------------------------------------------
    @staticmethod
    def _min_jerk(t, T, h0, h1):
        """5th-order minimum-jerk segment from h0 to h1 over duration T."""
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
        """Return [pos_ref, vel_ref, acc_ref, status] at trajectory time t [s]."""
        t = max(0.0, min(t, self._t3))

        if t <= self._t1:
            pos, vel, acc = self._min_jerk(t, self.takeoff_duration, 0.0, self.hover_height)
        elif t <= self._t2:
            pos, vel, acc = self.hover_height, 0.0, 0.0
        else:
            pos, vel, acc = self._min_jerk(t - self._t2, self.landing_duration,
                                           self.hover_height, 0.0)

        status = 1.0 if t < self._t3 else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def plot(self, dt=0.01):
        """Plot position, velocity, and acceleration vs time."""
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self._t3 + dt, dt)
        results = np.array([self.evaluate(t) for t in times])

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]
        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle("Vertical Trajectory")
        plt.tight_layout()
        plt.show()


class RadioStreamer:
    """
    This class implements streaming control inputs via Crazyradio.
    """

    def __init__(self, devid, channel, data_rate, mode=Crazyradio.MODE_PTX):
        self.radio = Crazyradio(devid=devid)
        self.radio.set_channel(channel)
        self.radio.set_data_rate(data_rate)
        self.radio.set_mode(mode)
        self.radio.set_power(Crazyradio.P_0DBM)
        self.radio.set_arc(0)   # no retries — pure streaming
        self.radio.set_ard_bytes(0)
        atexit.register(self.close)
        self.start_time = time.time()

    def send(self, data):
        self.radio.send_packet(array.array("f", data), wait_for_ack=False)

    def close(self):
        self.radio.close()


def _optitrack_worker(q, stop_event, ready_event, rigid_body_name, hostname, system_type):
    """Worker function that runs in a separate process (no GIL contention)."""
    import motioncapture
    mc = motioncapture.connect(system_type, {"hostname": hostname})
    ready_event.set()   # unblock start() in the main process
    while not stop_event.is_set():
        mc.waitForNextFrame()
        body = mc.rigidBodies.get(rigid_body_name)
        if body is not None:
            p = body.position   # numpy array [x, y, z]
            q.put((time.time(), float(p[0]), float(p[1]), float(p[2])))


class OptiTrackReceiver:
    """
    Listens to OptiTrack rigid body data in a separate process and logs
    position over time so tracking error can be plotted after the flight.

    Uses a subprocess rather than a thread because the motioncapture C++
    extension holds the GIL during waitForNextFrame(), which would otherwise
    starve the main control loop.

    Uses the Bitcraze `motioncapture` package (pip install motioncapture).

    Args:
        rigid_body_name:  Name of the rigid body as configured in Motive.
        hostname:         IP address of the OptiTrack host PC.
        system_type:      Motion capture system type (default: "optitrack").
    """

    def __init__(self, rigid_body_name, hostname, system_type="optitrack"):
        self.rigid_body_name = rigid_body_name
        self._log = []          # populated by stop(); list of (wall_time, x, y, z)
        self._queue = mp.Queue()
        self._stop_event = mp.Event()
        self._ready_event = mp.Event()
        self._process = mp.Process(
            target=_optitrack_worker,
            args=(self._queue, self._stop_event, self._ready_event, rigid_body_name, hostname, system_type),
            daemon=True,
        )

    # ------------------------------------------------------------------
    def start(self, connect_timeout=10.0):
        """Start the receiver and block until the NatNet connection is established."""
        self._process.start()
        connected = self._ready_event.wait(timeout=connect_timeout)
        if not connected:
            raise RuntimeError(f"OptiTrack: failed to connect within {connect_timeout}s")

    def stop(self, timeout=5.0):
        self._stop_event.set()
        deadline = time.time() + timeout
        while self._process.is_alive() and time.time() < deadline:
            try:
                self._log.append(self._queue.get(timeout=0.05))
            except queue.Empty:
                pass
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        # final drain for anything still in the pipe after the process exited
        while True:
            try:
                self._log.append(self._queue.get_nowait())
            except queue.Empty:
                break

    # ------------------------------------------------------------------
    def plot_tracking_error(self, trajectory, t_start):
        """
        Plot measured z vs reference z, and their error, over trajectory time.

        Args:
            trajectory:  A trajectory object with an `evaluate(t)` method
                         whose first element is the position reference [m].
            t_start:     wall-clock time (time.time()) at trajectory t=0.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        if not self._log:
            print("OptiTrackReceiver: no data logged, skipping plot.")
            return

        data = np.array(self._log)          # (N, 4): wall_time, x, y, z
        t_traj = data[:, 0] - t_start       # trajectory-relative time

        # keep only samples within the trajectory window
        mask = (t_traj >= 0) & (t_traj <= trajectory.duration)
        t_traj = t_traj[mask]
        z_meas = data[mask, 3]

        z_ref = np.array([trajectory.evaluate(t)[0] for t in t_traj])
        error = z_meas - z_ref

        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

        axes[0].plot(t_traj, z_ref,  label="reference", linewidth=1.5)
        axes[0].plot(t_traj, z_meas, label="measured",  linewidth=1.5, linestyle="--")
        axes[0].set_ylabel("z [m]")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(t_traj, error, color="C2", linewidth=1.5)
        axes[1].axhline(0, color="k", linewidth=0.8, linestyle="--")
        axes[1].set_ylabel("error [m]")
        axes[1].set_xlabel("trajectory time [s]")
        axes[1].grid(True)

        rmse = float(np.sqrt(np.mean(error**2)))
        fig.suptitle(
            f"Tracking error — {self.rigid_body_name}   "
            f"RMSE = {rmse*100:.1f} cm"
        )
        plt.tight_layout()
        plt.show()