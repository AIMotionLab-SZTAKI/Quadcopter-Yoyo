# Required external packages for this script:
# pyusb (1.2.1), libusb, libusb-package → for Crazyradio communication
# pynput → for keyboard event handling
# Optitrack Recivier
import sys
import os
import numpy as np
import time
from pynput import keyboard
from crazyradio import Crazyradio
from multiprocessing import shared_memory,Lock
# Custom trajectory generator and orchestrator for drone/yoyo motion,
# shrinking-horizon version: the OCP is re-solved inside every period
# until the next impact (see trajectories_shrinking_horizon.py)
from trajectories_shrinking_horizon import OrchestratorShrinkingHorizon
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/tomi/optitrack/libmotioncapture")

import motioncapture
# -------------------------------------------------------------------------
# IMPORTANT: Force Python to load the modified libmotioncapture version.
# This overrides the venv-installed version, ensuring that the custom
# pointCloud attribute is available.
# -------------------------------------------------------------------------


# OptiTrack receiver and Crazyradio streamer utilities
from flight_utils import OptiTrackReceiver, RadioStreamer

# Flags controlled by keyboard input
exit_flag = False
start_flag = True


def on_press(key):
    """
    Keyboard callback:
    - SPACE → emergency landing (exit_flag = True)
    - ENTER → start yoyo motion (start_flag = True)
    """
    global exit_flag
    global start_flag


    try:
        # Check if the spacebar is pressed
        if key == keyboard.Key.space:
            print("Spacebar pressed. Entering emergency landing...")
            exit_flag = True
            return True  # Stop the listener
    except Exception as e:
        print(f"Error: {e}")

    try:
        if key == keyboard.Key.enter:
            print("Start playing with the yoyo")
            start_flag = True
            return True  # keep listener running
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    shm = shared_memory.SharedMemory(name="shared_memory",create=True, size=3 * np.dtype(np.float64).itemsize)
    lock = Lock()
    data = np.ndarray( (3,), dtype=np.float64, buffer=shm.buf)
    data[:] = np.nan
    # IP address of the OptiTrack Motive server
    optitrack_ip = "192.168.2.141"
    streamer = RadioStreamer(devid=0, channel=90, data_rate=Crazyradio.DR_2MPS)
    # ---------------------------------------------------------------------
    # Connect to OptiTrack using the modified libmotioncapture library.
    # This version supports pointCloud, which is essential for your z-filter.
    # ---------------------------------------------------------------------
   

    # OptiTrack receiver for rigid-body pose streaming
    optitrack = OptiTrackReceiver(
        rigid_body_name="bb2",      # must match Motive rigid body name
        hostname=optitrack_ip,
        system_type="optitrack",
        
    )

    # Start keyboard listener for emergency landing and start command
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    time.sleep(0.5)
    streaming_dt = 0.02  # control loop period (50 Hz)
    # Trajectory orchestrator: handles takeoff → hover → yoyo → landing
    trajectory = OrchestratorShrinkingHorizon(
        takeoff_duration = 10.0,
        hover_duration = 2,
        landing_duration = 10.0,
        hover_height = 1,     # desired hover altitude [m]
        num_periods = 10,        # number of yoyo oscillations
        streaming_dt=streaming_dt,
        debug_flag = False,
        resolve_period = 0.1,      # re-solve every 0.1 s inside a period
        min_remaining_time = 0.25, # no re-solve in the last 0.25 s before the impact
        time_weighted_cost = True  # stage cost ~ integral of u^2 (see the controller)
    )


    optitrack.start(shm_name=shm.name,
        lock=lock,)   # blocks until NatNet connection is ready

    
    start_time = time.time()
    cur_time = start_time
    next_time = start_time
    print("Started streaming setpoints to Crazyradio. Press SPACE for emergency landing or ENTER to start yoyo motion.")
    # ---------------------------------------------------------------------
    # Main control loop: runs until setpoint[3] becomes 0
    # ---------------------------------------------------------------------
    setpoint=np.array([0.0, 0.0, 0.0, 1.0, 0.0])  

    while setpoint[3] != 0:
        
        
        start = time.perf_counter()
        t, z, h = optitrack.get_measurement(shm.name, lock)
        
        measurment_time = time.perf_counter()
       
        setpoint = trajectory.evaluate(cur_time - start_time, z, h)
            
        setpoint_time = time.perf_counter()
        streamer.send(setpoint)
        streamer_time = time.perf_counter()
        # Real-time timing control
        next_time += streaming_dt
        cur_time = time.time()
        sleep_time = next_time - cur_time

        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            print(
                f"Could not be evaluated in real-time "
                f"(late by {-sleep_time * 1000:.2f} ms) | "
                f"streamer time: {(streamer_time - setpoint_time) * 1000:.2f} ms | "
                f"evaluate time: {(setpoint_time - measurment_time) * 1000:.2f} ms | "
                f"measure time: {(measurment_time - start) * 1000:.2f} ms"
            )
            next_time += streaming_dt


       
        # Start yoyo motion when ENTER is pressed
        if start_flag:
            trajectory.start_flag = True
        if exit_flag:
            trajectory.emergency_flag = True
            
    streamer.send([0.0, 0.0, 0.0, 0.0])  # switch to idle mode
    time.sleep(0.5)

    optitrack.stop(shm.name)
    trajectory.ocp_yoyo.close()  # stop the ACADOS worker process
    # Plot debugging outputs
    trajectory.plot_setpoints() # DEBUG the correctness of the setpoints
    trajectory.plot_z_meas_vs_z_pred()
    trajectory.plot_for_filter_calibration() # DEBUG the filter_method
    trajectory.plot_filter_outputs()
    trajectory.plot_ocp_data()
    trajectory.plot_shrinking_horizon() # setpoints with the re-solves and impacts
    trajectory.save_for_filter_calibration()
    trajectory.save_for_real_flight_ocp()
    trajectory.save_setpoints()
    trajectory.save_shrinking_horizon()
