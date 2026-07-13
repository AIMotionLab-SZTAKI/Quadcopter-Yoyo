# Required external packages for this script:
# pyusb (1.2.1), libusb, libusb-package → for Crazyradio communication
# pynput → for keyboard event handling

import time
from pynput import keyboard
from crazyradio import Crazyradio

# Custom trajectory generator and orchestrator for drone/yoyo motion
from trajectories import Orchestrator, SinusoidalTrajectory

# Point-cloud filtering function used for z‑estimation
from identification.collect_data import measure_z

import sys

# -------------------------------------------------------------------------
# IMPORTANT: Force Python to load the modified libmotioncapture version.
# This overrides the venv-installed version, ensuring that the custom
# pointCloud attribute is available.
# -------------------------------------------------------------------------
sys.path.insert(0, "/home/tomi/optitrack/libmotioncapture")

import motioncapture

# OptiTrack receiver and Crazyradio streamer utilities
from flight_utils import OptiTrackReceiver, RadioStreamer

# Flags controlled by keyboard input
exit_flag = False
start_flag = False


def on_press(key):
    """
    Keyboard callback:
    - SPACE → emergency landing (exit_flag = True)
    - ENTER → start yoyo motion (start_flag = True)
    """
    global exit_flag
    global start_flag

    try:
        if key == keyboard.Key.space:
            print("Spacebar pressed. Entering emergency landing...")
            exit_flag = True
            return False  # stop keyboard listener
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

    # IP address of the OptiTrack Motive server
    optitrack_ip = "192.168.2.141"
    #streamer = RadioStreamer(devid=0, channel=90, data_rate=Crazyradio.DR_2MPS)
    # ---------------------------------------------------------------------
    # Connect to OptiTrack using the modified libmotioncapture library.
    # This version supports pointCloud, which is essential for your z-filter.
    # ---------------------------------------------------------------------
    mc = motioncapture.connect("optitrack", {"hostname": optitrack_ip})

    # OptiTrack receiver for rigid-body pose streaming
    #optitrack = OptiTrackReceiver(
    #    rigid_body_name="bb2",      # must match Motive rigid body name
    #    hostname="optitrack_ip",    # NOTE: this is a string literal, not the variable
    #)

    # Start keyboard listener for emergency landing and start command
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    time.sleep(0.5)

    # Trajectory orchestrator: handles takeoff → hover → yoyo → landing
    trajectory = Orchestrator(
        takeoff_duration=3.0,
        hover_duration=1.0,
        landing_duration=3.0,
        hover_height=1.0,     # desired hover altitude [m]
        num_periods=2,        # number of yoyo oscillations

        ekf_debug_flag=True   # Will stream only the SinusoidalTrajectory with
                              # this parameteres: SinusoidalTrajectory(
                              #                    takeoff_duration=3.0,
                              #                    landing_duration=3.0,
                              #                    hover_height=0.6,   # centre altitude [m]
                              #                    amplitude=0.3,      # half-amplitude [m]
                              #                    frequency=0.5,      # oscillation frequency [Hz]
                              #                    num_periods=4,      # number of complete oscillations
                              #                    )
    )

    import matplotlib.pyplot as plt
    import numpy as np
    #optitrack.start()   # blocks until NatNet connection is ready

    streaming_dt = 0.02  # control loop period (50 Hz)
    start_time = time.time()
    cur_time = start_time
    next_time = start_time
    z_prev=None
    # ---------------------------------------------------------------------
    # Main control loop: runs until trajectory.status becomes "done"
    # ---------------------------------------------------------------------
    while trajectory.status != "done":

        # Wait for the next OptiTrack frame
        mc.waitForNextFrame()

        # Point cloud from OptiTrack (requires modified libmotioncapture)
        points = mc.pointCloud

        # Rigid-body position (x, y, z)
        h = mc.rigidBodies["bb2"].position
        # DEBUG_YOYO_POSITON
        # Filter the point cloud to estimate z around the drone
        z = measure_z(points, [h[0], h[1]], 0, h[2] - 0.1, R=0.1, z_prev=None) # filter the point to the yoyo position
                                                                # ofc the yoyo is expected under the drone
                                                                # in a cylinder space
        h = h[2]  # only keep altitude of the yoyo
        z_prev=z
        # Evaluate trajectory: compute next setpoint based on time, height, and filtered z
        setpoint = trajectory.evaluate(cur_time - start_time, z, h)
        print(trajectory.status,trajectory.sp)
        #DEBUG_EKF
        #streamer.send(setpoint)
        # Real-time timing control
        next_time += streaming_dt
        cur_time = time.time()
        sleep_time = next_time - cur_time

        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            print("Could not be evaluated in real-time")
            next_time += streaming_dt

        # Emergency landing sequence
        if exit_flag:
            for _ in range(int(3 / streaming_dt)):
                trajectory.status = "emergency"
                #streamer.send([0.0, 0.0, 0.0, 1.0])
                time.sleep(streaming_dt)
            break

        # Start yoyo motion when ENTER is pressed
        if start_flag:
            trajectory.start_flag = True
    #streamer.send([0.0, 0.0, 0.0, 0.0])  # switch to idle mode
    time.sleep(0.5)

    #optitrack.stop()
    # Plot debugging outputs
    trajectory.plot_setpints() # DEBUG the correctness of the setpoints
    trajectory.plot_for_filter_calibration() # DEBUG the filter_method
    #trajectory.plot_filter_outputs()
    trajectory.save_for_filter_calibration()