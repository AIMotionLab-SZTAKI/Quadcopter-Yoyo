
import os
import sys
import pathlib
import numpy as np

# make sure imports work by adding the necessary folders to the path:
project_root = pathlib.Path(__file__).parents[0]
sys.path.append(project_root.resolve().as_posix()) 

while "aiml_virtual" not in [f.name for f in  project_root.iterdir()]:
    project_root = project_root.parents[0]
    sys.path.append(project_root.resolve().as_posix())
from utils.parameters import *
from utils.support import multiple_rk4_steps
import aiml_virtual
xml_directory = aiml_virtual.xml_directory
from aiml_virtual import scene, simulator
from aiml_virtual.simulated_object.dynamic_object.controlled_object.drone import yoyo_bumblebee_MPC
from controller import Controller
from MPC_Casadi.controller_CasAdi import Controller_CasAdi
from MPC_Acados.controller_Acados import Controller_Acados
if __name__ == "__main__":
    
    scn = scene.Scene(os.path.join(xml_directory, "empty_checkerboard.xml"), save_filename=f"result.xml")
    
    #C=Controller_CasAdi(x0_val, x0_init, N, M, params, multiple_rk4_steps)
    C=Controller_Acados(x0_val, N, M, params)
    bby = yoyo_bumblebee_MPC.YoyoBumblebee1DOF_MPC(C)
    scn.add_object(bby, "0 0 1", "1 0 0 0", "0.5 0.5 0.5 1")
    bby.update_frequency=int(1/0.001)
    sim = simulator.Simulator(scn)
    
    with sim.launch(fps=100,with_display=False):
        while sim.data.time<50:
            
            sim.tick()  
