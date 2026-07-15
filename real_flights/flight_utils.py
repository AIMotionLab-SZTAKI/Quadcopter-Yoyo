import atexit
import array
import math
import time
import queue
import multiprocessing as mp
from crazyradio import Crazyradio
from identification.collect_data import measure_z
import sys
sys.path.insert(0, "/home/tomi/optitrack/libmotioncapture")
import motioncapture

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
    # Import libmoitoncapture from my 
    
    mc = motioncapture.connect(system_type, {"hostname": hostname})
    ready_event.set()   # unblock start() in the main process
    while not stop_event.is_set():
        mc.waitForNextFrame()

        body = mc.rigidBodies.get(rigid_body_name)

        z = None
        h = None

        if body is not None:
            bb2 = mc.rigidBodies.get("bb2")

            if bb2 is not None:
                h = bb2.position
                z = measure_z(
                    mc.pointCloud,
                    [h[0], h[1]],
                    0,
                    h[2] - 0.1,
                    R=0.1
                )

        if body is not None and z is not None:
            p = body.position
            q.put((
                time.time(),
                float(p[0]),
                float(p[1]),
                float(p[2]),
                float(z)
            ))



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

    def stop(self, timeout=1.0):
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
                self._log.append(self._queue.get())
            except queue.Empty:
                break
    def _poll_worker_result(self):

        latest = None

        try:
            while True:
                _, _, _, body_z, measured_z = self._queue.get_nowait()
                latest = [measured_z, body_z]

        except queue.Empty:
            pass

        return latest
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