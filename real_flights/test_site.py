
import time
import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
#from crazyradio import Crazyradio
from trajectories import Orchestrator
import numpy as np
import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

orchestrator=Orchestrator(takeoff_duration=5, hover_duration=5, landing_duration=5, hover_height=1, num_periods=3)
while(orchestrator.status != "done"):
    
    orchestrator.plot_segments()
