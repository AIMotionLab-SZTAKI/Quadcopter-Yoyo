import atexit
import array
import math
import time
import queue
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory,Lock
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




def _optitrack_worker(mc, shm_name, lock, stop_event, ready_event, rigid_body_name="bb2"):
    """
    Background process that continuously receives OptiTrack data and
    publishes the latest measurement through shared memory.

    Shared memory layout:
        data[0] = timestamp
        data[1] = measured z distance
        data[2] = drone height (h)
    """

    # Attach to the existing shared-memory block created by the parent process.
    shm = shared_memory.SharedMemory(name=shm_name)

    try:
        # Create a NumPy view of the shared memory.
        data = np.ndarray(
            (3,),
            dtype=np.float64,
            buffer=shm.buf
        )

        # Notify the parent process that the worker is ready.
        ready_event.set()

        # Receive OptiTrack frames until shutdown is requested.
        while not stop_event.is_set():

            # Wait for the next OptiTrack frame.
            mc.waitForNextFrame()

            body = mc.rigidBodies.get(rigid_body_name)
            bb2 = mc.rigidBodies.get("bb2")

            # Skip this frame if the tracked body is not available.
            if body is None or bb2 is None:
                continue

            h = bb2.position

            # Estimate the string endpoint from the point cloud
            # around the current drone position.
            z = measure_z(
                mc.pointCloud,
                [h[0], h[1]],
                0,
                h[2] - 0.1,
                R=0.1
            )

            # Atomically publish the newest measurement.
            with lock:
                data[0] = time.time()
                data[1] = z
                data[2] = h[2]

    finally:
        # Detach from the shared memory segment.
        shm.close()

class OptiTrackReceiver:
    """
    High-level interface for receiving OptiTrack measurements.

    The receiver runs the OptiTrack client in a separate process and
    exposes the latest measurement through shared memory.
    """
    def __init__(self, rigid_body_name, hostname, system_type="optitrack"):
        self.mc = motioncapture.connect(system_type, {"hostname": hostname})
        self.rigid_body_name = rigid_body_name
      

        self._stop_event = mp.Event()
        self._ready_event = mp.Event()

    """
    Return the latest OptiTrack measurement.

    Returns:
        [timestamp, z, h]

    If no measurement has been received yet:
        [None, None, None]
    """

    def get_measurement(self, shm_name, lock):
        if self._process.is_alive():
            shm = shared_memory.SharedMemory(name=shm_name)
            try:
                with lock:
                    data = np.ndarray(
                        (3,),
                        dtype=np.float64,
                        buffer=shm.buf
                    ).copy()
            finally:
                shm.close()
            if np.isnan(data[0]):
                return [None,None,None]
            return [data[0], data[1], data[2]]
        else:
            print("The optitrack worker is not runining yet.")
    # ------------------------------------------------------------------
    def start(self,shm_name,lock, connect_timeout=10.0):
        
        self._process = mp.Process(
            target=_optitrack_worker,
            args=(
                self.mc,
                shm_name,
                lock,
                self._stop_event,
                self._ready_event,
            ),
            daemon=True,
        )
        """Start the receiver and block until the NatNet connection is established."""
        self._process.start()
        connected = self._ready_event.wait(timeout=connect_timeout)
        if not connected:
            raise RuntimeError(f"OptiTrack: failed to connect within {connect_timeout}s")

    def stop(self,shm_name, timeout=1.0):
        self._stop_event.set()
        self._process.join(timeout)

        if self._process.is_alive():
            self._process.terminate()
            self._process.join()
                
        shm = shared_memory.SharedMemory(name=shm_name)
        shm.close()
        shm.unlink()
 
    
    