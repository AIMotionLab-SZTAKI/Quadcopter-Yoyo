
import time
from pynput import keyboard
from crazyradio import Crazyradio
from flight_utils import HoverTrajectory, SinusoidalTrajectory, RadioStreamer, OptiTrackReceiver,OCPYoyoTrajectory
import numpy as np
trajectory = OCPYoyoTrajectory(
     takeoff_duration=3.0,
        landing_duration=3.0,
        hover_height=1,   # centre altitude [m]
        num_periods=3,    
)
for _ in range(trajectory.num_periods+2):
    if _<2:
        trajectory.eval_one_segment(x0= np.array([0, 80, 1, 0, 0.001]))
    else:
        trajectory.eval_one_segment(x0= np.array([0, 80, 0.9, 0, 0.001]))