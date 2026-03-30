import os
import sys
import pathlib
import numpy as np

# ------------------------------------------------------------------
# Ensure that all project modules can be imported correctly
# by dynamically adding the project root directories to sys.path
# ------------------------------------------------------------------

# Start from the current file location
project_root = pathlib.Path(__file__).parents[0]
sys.path.append(project_root.resolve().as_posix())

# Traverse upwards in the directory tree until the virtual environment
# folder ("aiml_virtual") is found, adding each parent to sys.path
while "aiml_virtual" not in [f.name for f in project_root.iterdir()]:
    project_root = project_root.parents[0]
    sys.path.append(project_root.resolve().as_posix())

# ------------------------------------------------------------------
# Imports after path setup
# ------------------------------------------------------------------

from utils.parameters import *          # Global simulation and controller parameters
import aiml_virtual                     # AIML virtual simulation framework

# Directory containing XML scene descriptions
xml_directory = aiml_virtual.xml_directory

from aiml_virtual import scene, simulator
from trajectory_optimization.drone_yoyo_model import yoyo_bumblebee_MPC

from trajectory_optimization.controller import Controller
from trajectory_optimization.controller_CasAdi import Controller_CasAdi
from trajectory_optimization.controller_Acados import Controller_Acados

# ------------------------------------------------------------------
# Main simulation entry point
# ------------------------------------------------------------------

if __name__ == "__main__":

    # Create an empty simulation scene with a checkerboard ground
    scn = scene.Scene(
        os.path.join(xml_directory, "empty_checkerboard.xml")
    )
    # Instantiate the MPC controller
    # CasADi-based controller (currently active)
    C = Controller_CasAdi(x0_val, x0_init, N, params)

    # ACADOS-based controller (optional alternative)
    C = Controller_Acados(x0_val, N, params)

    # Create the drone–yoyo system with MPC control
    bby = yoyo_bumblebee_MPC.YoyoBumblebee1DOF_MPC(C)
    #bby = yoyo_hand_MPC.YoyoHand1DOF_MPC(C)
    # Add the object to the scene:
    # position, orientation (quaternion), and color
    scn.add_object(bby, "0 0 1.", "1 0 0 0", "0.5 0.5 0.5 1")

    # Set the controller update frequency (1 kHz)
    bby.update_frequency = int(1 / 0.001)

    # Create the simulator
    sim = simulator.Simulator(scn)

    # Launch the simulation
    with sim.launch(fps=240, with_display=False) :
        while sim.data.time < simulation_time and (not sim.display_should_close()):
            sim.tick()
