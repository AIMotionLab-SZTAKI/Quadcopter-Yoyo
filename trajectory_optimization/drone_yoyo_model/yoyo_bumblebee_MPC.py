"""
Module that defines a bumblebee drone with an attached 1-DOF yoyo
and an MPC-based control strategy.
"""

from typing import Optional
from xml.etree import ElementTree as ET
import mujoco
import numpy as np
import csv
import pandas as pd
from aiml_virtual.simulated_object.dynamic_object.controlled_object.drone import bumblebee
from utils import parameters, support
from trajectory_optimization.controller import Controller
from utils.support import rk4_step

class YoyoBumblebee1DOF_MPC(bumblebee.Bumblebee):
    """
    Extension of the Bumblebee drone that includes a 1-DOF yoyo model
    and Model Predictive Control (MPC) for vertical motion.
    """

    # --- Physical and geometric parameters ---
    L = parameters.L              # Rope length
    m_yoyo = parameters.m         # Yoyo mass
    r_0 = parameters.r0           # Initial yoyo radius
    J_yoyo = parameters.J         # Yoyo inertia
    alpha = parameters.alpha     # Radius variation coefficient
    beta = parameters.beta       # Impact restitution coefficient
    
    def __init__(self, controller, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # --- Initial state variables ---
        self.theta = parameters.x0_val[0]       # Yoyo rotation angle
        self.theta_dot = parameters.x0_val[1]   # Yoyo angular velocity
        self.h = parameters.x0_val[2]           # Drone vertical position
        self.h_dot = parameters.x0_val[3]       # Drone vertical velocity
        self.h_ddot = 0                          # Drone vertical acceleration
        self.theta_ddot = 0                      # Yoyo angular acceleration
        self.d = 0                               # Distance between drone and yoyo
        self.r = 0                               # Effective yoyo radius

        # --- Auxiliary state variables ---
        self.T = 0           # Rope tension
        self.z = 0           # Yoyo vertical position
        self.z_dot = 0       # Yoyo vertical velocity
        self.z_ddot = 0      # Yoyo vertical acceleration
        self.T_imp = 0       # Impact duration (discrete steps)

        # --- Interpolated MPC trajectories ---
        self.h_opt_interp = []
        self.h_dot_opt_interp = []
        self.h_ddot_opt_interp = []

        # --- Timing and control bookkeeping ---
        self.dt = 0.001
        self.k = 0
        self.index_write = 0
        self.index_control=0
        self.csvdata = []
        self.max_computing_time = parameters.max_computing_time
        self.switch = 0
        self.time=0
        # --- Controller instance ---
        self.control = controller

    @classmethod
    def get_identifiers(cls) -> Optional[list[str]]:
        """Identifier used by the simulation framework."""
        return ["YoyoBumblebee1DOF_Yoyo"]

    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        """
        Extend the drone XML model with a yoyo body, joint, and sensors.
        """

        # Retrieve parent XML structure
        bumblebee_xml = super().create_xml_element(pos, quat, color)
        drone_body = bumblebee_xml["worldbody"][0]
        actuators = bumblebee_xml["actuator"]
        sensors = bumblebee_xml["sensor"]

        yoyo_name = f"{self.name}_yoyo"
        site_name = self.name + "_yoyo_base"

        # Create yoyo body attached to the drone
        yoyo = ET.SubElement(drone_body, "body", name=yoyo_name, pos="0.0085 0 0")

        # Reference site for sensing
        ET.SubElement(yoyo, "site", name=site_name, pos="0 0 0", type="sphere", size="0.003")

        # Sliding joint (1-DOF)
        ET.SubElement(yoyo, "joint", name=f"{yoyo_name}_joint", type="slide")

        # Yoyo head geometry
        yoyo_head = ET.SubElement(
            yoyo, "body", name=f"{yoyo_name}_head", pos="0 0 0", euler="1.5708 0 0"
        )

        ET.SubElement(yoyo_head, "geom", type="cylinder",
                      pos="0 0 0", size="0.005 0.005", mass="0.0001")
        ET.SubElement(yoyo_head, "geom", type="cylinder",
                      pos="0 0 0.015", size="0.050 0.010", mass="0.0001")
        ET.SubElement(yoyo_head, "geom", type="cylinder",
                      pos="0 0 -0.015", size="0.050 0.010", mass="0.0001")

        # Add yoyo sensors
        sensors.append(ET.Element("framepos", objtype="site",
                                  objname=site_name, name=f"{self.name}_yoyo_pos"))
        sensors.append(ET.Element("framelinvel", objtype="site",
                                  objname=site_name, name=f"{self.name}_yoyo_vel"))
        sensors.append(ET.Element("framequat", objtype="site",
                                  objname=site_name, name=f"{self.name}_yoyo_quat"))
        sensors.append(ET.Element("frameangvel", objtype="site",
                                  objname=site_name, name=f"{self.name}_yoyo_ang_vel"))

        return bumblebee_xml

    def bind_to_data(self, data: mujoco.MjData) -> None:
        """
        Bind MuJoCo sensor handles to internal variables.
        """
        super().bind_to_data(data)
        self.sensors["yoyo_pos"] = self.data.sensor(f"{self.name}_yoyo_pos")
        self.sensors["yoyo_vel"] = self.data.sensor(f"{self.name}_yoyo_vel")
        self.sensors["yoyo_quat"] = self.data.sensor(f"{self.name}_yoyo_quat")
        self.sensors["yoyo_ang_vel"] = self.data.sensor(f"{self.name}_yoyo_ang_vel")

    def update(self) -> None:
        """
        Main update loop executed every simulation step.
        """
        
        if self.index_control >= len(self.h_opt_interp):
            self.index_control = len(self.h_opt_interp) - 1
            
            
        # Recompute MPC trajectory if needed
        if self.switch == 1 or len(self.h_opt_interp) == 0:
            self.update_control()

        # Apply interpolated MPC trajectory
        if len(self.h_opt_interp)==0 or len(self.h_dot_opt_interp)==0 or len(self.h_ddot_opt_interp)==0:
                self.h=1
                self.h_ddot=0
                self.h_ddot=0
        else:
            self.h = self.h_opt_interp[self.index_control]
            self.h_dot = self.h_dot_opt_interp[self.index_control]
            self.h_ddot = self.h_ddot_opt_interp[self.index_control]
        self.index_control=int(np.round(self.time/self.dt))
        self.time=self.time+self.dt
        # Detect yoyo impact condition
        if self.theta < 0 and self.switch == 0:
            self.switch = 1
        else:
            self.switch = 0

        # Update yoyo dynamics
        self.update_yoyo_state()

        # Define setpoint for drone controller
        setpoint = {
            "load_mass": 0.0,
            "target_pos": np.array([0, 0, self.h]),
            "target_vel": np.array([0, 0, self.h_dot]),
            "target_acc": np.array([0, 0, self.h_ddot]),
            "target_rpy": np.zeros(3),
            "target_ang_vel": np.zeros(3),
        }

        # Apply rope tension as external force
        self.data.qfrc_applied[2] = -self.T

        # Update yoyo joint displacement
        self.data.qpos[11] = -self.d
        # Compute control input
        self.ctrl_output = self.controller.compute_control(
            state=self.state, setpoint=setpoint
        )


        # Log data
        self.save_drone_state_to_csv()

    def save_drone_state_to_csv(self):
        """
        Save simulation data to CSV for offline analysis.
        """
        cur_pos = self.state['pos']
        cur_vel = self.state['vel']
        cur_acc = self.state['acc']

        motor_thrusts = self.input_matrix @ self.ctrl_output
        thrustsum = 0
        for propeller, thrust in zip(self.propellers, motor_thrusts):
            propeller.ctrl[0] = thrust
            thrustsum += thrust

        header = [
            "Theta", "Theta_dot", "Theta_ddot",
            "h", "h_dot", "h_ddot",
            "pos", "vel", "acc",
            "tension", "d", "f",
            "z", "z_dot", "z_ddot"
        ]

        self.csvdata.append([
            self.theta, self.theta_dot, self.theta_ddot,
            self.h, self.h_dot, self.h_ddot,
            cur_pos[2], cur_vel[2], cur_acc[2] - 9.81,
            self.T, self.d, thrustsum,
            self.z, self.z_dot, self.z_ddot
        ])

        # Write header once
        if self.index_write == 0:
            with open('drone_state.csv', 'w', newline='') as file:
                csv.writer(file).writerow(header)

        # Append data periodically
        if self.index_write % 500 == 0 and self.index_write != 0:
            with open('drone_state.csv', 'a', newline='') as file:
                csv.writer(file).writerows(self.csvdata)
            self.csvdata = []

        self.index_write += 1

    def update_yoyo_state(self):
        """
        Update yoyo dynamics based on current drone motion and rope tension.
        """

        self.r_theta = self.r_0 + self.theta * self.alpha

        cur_pos = self.state['pos']
        cur_vel = self.state['vel']
        cur_acc = self.state['acc']
        
        # Impact / bounce condition
        if self.theta <= 0 and self.theta_dot < 0:
            self.T_imp = round(
                (2 * np.pi) / (abs(self.theta_dot) * (1 + self.beta)) / self.dt, 0
            )
            self.theta_dot = -self.beta * self.theta_dot
            self.yoyo_z = cur_pos[2] - 2.2 - self.L
            self.T = self.m_yoyo * (
                ((1 + self.beta) * abs(self.theta_dot) * self.r_0) /
                (self.dt * self.T_imp) +
                cur_acc[2] - 9.81
            )
        else:
            self.T = self.m_yoyo * (
                cur_acc[2] +
                (self.alpha * self.theta_dot ** 2) + (self.r_theta * self.theta_ddot)
            )
        state=np.vstack((self.theta, self.theta_dot, self.h, self.h_dot))
        next_state, _ =rk4_step(state,self.h_ddot,self.dt)
        self.theta     = float(next_state[0])
        self.theta_dot = float(next_state[1])
        self.theta_ddot = -self.T * self.r_theta / self.J_yoyo
   
        

        self.z = (
            cur_pos[2] - self.L +
            self.r_0 * self.theta +
            (self.alpha / 2) * self.theta ** 2
        )
        self.z_dot = cur_vel[2] + self.r_theta * self.theta_dot
        self.z_ddot = (
            cur_acc[2] - 9.81 +
            self.alpha * self.theta_dot ** 2 +
            self.r_theta * self.theta_ddot
        )

        self.d = cur_pos[2] - self.z

    def update_control(self):
        """
        Update MPC initial conditions and solve the optimization problem.
        """
        self.index_control=0
        self.time=0
        # Enforce symmetry in angular position
        self.control.x0_val[0] = abs(self.theta)
        self.control.x0_val[1] = self.theta_dot
        self.control.x0_val[2] = self.state['pos'][2]
        self.control.x0_val[3] = self.state['vel'][2]

        (
            self.h_opt_interp,
            self.h_dot_opt_interp,
            self.h_ddot_opt_interp
        ) = self.control.solve()
