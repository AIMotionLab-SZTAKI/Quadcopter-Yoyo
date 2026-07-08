# in addition to other scripts, this one needs the following packages to be installed:
# pyusb (version 1.2.1), libusb, libusb-package, pynput

import time
from pynput import keyboard
from crazyradio import Crazyradio
from trajectories import Orchestrator
from identification.collect_data import filter_points
import motioncapture

exit_flag = False
start_flag = False
def on_press(key):
    global exit_flag
    global start_flag
    try:
        # Check if the spacebar is pressed
        if key == keyboard.Key.space:
            print("Spacebar pressed. Entering emergency landing...")
            exit_flag = True
            return False  # Stop the listener
    except Exception as e:
        print(f"Error: {e}")
    try:
        # Check if the spacebar is pressed
        if key == keyboard.Key.enter:
            print("Start playing with the yoyo")
            start_flag = True
            return True  # Stop the listener
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    #streamer = RadioStreamer(devid=0, channel=90, data_rate=Crazyradio.DR_2MPS)
    #optitrack_ip = "192.168.2.141"
    #mc = motioncapture.connect("optitrack", {"hostname": optitrack_ip})
    #optitrack = OptiTrackReceiver(
    #    rigid_body_name="bb3",          # match the name set in Motive
    #    hostname="optitrack_ip,       # OptiTrack host PC IP
    #)
    #m
    # Keyboard listener for emergency landing / shutoff
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    time.sleep(0.5)

    # trajectory = HoverTrajectory(
    #     duration=10.0,  # total flight duration [s]
    #     takeoff_duration=3.0,
    #     landing_duration=3.0,
    #     hover_height=0.7,     # meters
    # )

    trajectory = Orchestrator(
        takeoff_duration=3.0,
        hover_duration=1.0,
        landing_duration=3.0,
        hover_height=1,   # centre altitude [m]
        num_periods=2,      # number of complete oscillations
    )

    # trajectory.plot()
    # exit()

    #optitrack.start()   # blocks until NatNet connection is ready
    import time
    import matplotlib.pyplot as plt
    import numpy as np
    streaming_dt = 0.02
    start_time = time.time()
    cur_time = start_time
    next_time = start_time



    while trajectory.status != "done":
        #mc.waitForNextFrame()
        #points = mc.pointCloud
        #z=filter_points(points,middle, z_min, z_max, R)
        #h=mc.rigidBodies["bb3"]
        

        setpoint = trajectory.evaluate(cur_time - start_time)
        print(trajectory.status, setpoint,exit_flag)



        # időzítés
        next_time += streaming_dt
        cur_time = time.time()
        sleep_time = next_time - cur_time

        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            print("Could not be evaluated in real-time")
            next_time += streaming_dt

        if exit_flag:
            for _ in range(int(3 / streaming_dt)):
                trajectory.status="emergency"
                #streamer.send([0.0, 0.0, 0.0, 1.0])
                time.sleep(streaming_dt)
            break
        if start_flag:
            trajectory.start_flag=True
    trajectory.plot_setpints()