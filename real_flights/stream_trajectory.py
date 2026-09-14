# in addition to other scripts, this one needs the following packages to be installed:
# pyusb (version 1.2.1), libusb, libusb-package, pynput

import time
from pynput import keyboard
from crazyradio import Crazyradio
from flight_utils import HoverTrajectory, SinusoidalTrajectory, RadioStreamer, OptiTrackReceiver

exit_flag = False

def on_press(key):
    global exit_flag
    try:
        # Check if the spacebar is pressed
        if key == keyboard.Key.space:
            print("Spacebar pressed. Entering emergency landing...")
            exit_flag = True
            return False  # Stop the listener
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    streamer = RadioStreamer(devid=0, channel=90, data_rate=Crazyradio.DR_2MPS)

    optitrack = OptiTrackReceiver(
        rigid_body_name="bb2",          # match the name set in Motive
        hostname="192.168.2.141",       # OptiTrack host PC IP
    )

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

    trajectory = SinusoidalTrajectory(
        takeoff_duration=3.0,
        landing_duration=3.0,
        hover_height=0.6,   # centre altitude [m]
        amplitude=0.3,      # half-amplitude [m]
        frequency=0.5,      # oscillation frequency [Hz]
        num_periods=4,      # number of complete oscillations
    )

    # trajectory.plot()
    # exit()

    optitrack.start()   # blocks until NatNet connection is ready

    streaming_dt = 0.02
    start_time = time.time()
    next_time = time.time()
    cur_time = start_time

    while cur_time - start_time < trajectory.duration:
        setpoint = trajectory.evaluate(cur_time - start_time)
        streamer.send(setpoint)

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
                streamer.send([0.0, 0.0, 0.0, 1.0])
                time.sleep(streaming_dt)
            break

    streamer.send([0.0, 0.0, 0.0, 0.0])  # switch to idle mode
    time.sleep(0.5)

    optitrack.stop()
    optitrack.plot_tracking_error(trajectory, start_time)
    