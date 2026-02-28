import numpy as np
import mujoco
from typing import Optional
from xml.etree import ElementTree as ET
import csv

from aiml_virtual.simulated_object.dynamic_object.controlled_object.controlled_object import ControlledObject
from aiml_virtual.simulated_object.simulated_object import SimulatedObject
from utils import parameters
from utils.support import rk4_step


class YoyoHand1DOF_MPC(ControlledObject):

    # ==== PARAMS ====
    L = parameters.L              # Rope length
    m_yoyo = parameters.m         # Yoyo mass
    r_0 = parameters.r0           # Initial yoyo radius
    J_yoyo = parameters.J         # Yoyo inertia
    alpha = parameters.alpha     # Radius variation coefficient
    beta = parameters.beta       # Impact restitution coefficient

    @classmethod
    def get_identifier(cls) -> Optional[str]:
        return "yoyo_hand"

    def __init__(self, controller=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.controller = controller
        # states
        self.theta = parameters.x0_val[0]       # Yoyo rotation angle
        self.theta_dot = parameters.x0_val[1]   # Yoyo angular velocity
        self.h = parameters.x0_val[2]           # Drone vertical position
        self.h_dot = parameters.x0_val[3]       # Drone vertical velocity
        self.h_ddot = 0                          # Drone vertical acceleration
        self.theta_ddot = 0                

        self.z = self.h
        self.z_dot = 0
        self.z_ddot = 0



        self.h_opt_interp = []
        self.h_dot_opt_interp = []
        self.h_ddot_opt_interp = []
        self.dt = 0.001
        self.k = 0
        self.index_write = 0
        self.index_control = 0
        self.csvdata = []
        self.max_computing_time = parameters.max_computing_time
        self.switch = 0
        self.sensors = {}
        self.T=0
        self.d=0
        # --- Controller instance ---
        self.control = controller

    def set_default_controller(self) -> None:
        pass

    # ================= XML LOAD =================
    def create_xml_element(self, pos: str, quat: str, color: str):

        xml = SimulatedObject.parse_xml("./common/empty.xml")
        shell = xml["worldbody"][0]
        sensors = xml["sensor"]

        yoyo_name = f"{self.name}_yoyo"
        site_name = self.name + "_yoyo_base"

        # Create yoyo body attached to the drone
        yoyo = ET.SubElement(shell, "body", name=yoyo_name, pos="0.0085 0 -0.1")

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

        return xml


    # ================= SENSOR BIND =================
    def bind_to_data(self, data: mujoco.MjData) -> None:
        super().bind_to_data(data)

        self.sensors["yoyo_pos"] = self.data.sensor(f"{self.name}_yoyo_pos")
        self.sensors["yoyo_vel"] = self.data.sensor(f"{self.name}_yoyo_vel")
        self.sensors["yoyo_quat"] = self.data.sensor(f"{self.name}_yoyo_quat")
        self.sensors["yoyo_ang_vel"] = self.data.sensor(f"{self.name}_yoyo_ang_vel")

        

    # ================= MAIN UPDATE =================
    def update(self) -> None:
        # ===== MPC =====
        if self.controller is not None:
            #if self.switch == 1 or len(self.h_opt_interp) == 0:
               #self.update_control()
            if len(self.h_opt_interp)==0 or len(self.h_dot_opt_interp)==0 or len(self.h_ddot_opt_interp)==0 or self.index_control>=len(self.h_opt_interp):
                self.h=parameters.x0_val[2] 
                self.h_dot=0
                self.h_ddot=0
            else:
                self.h = self.h_opt_interp[self.index_control]
                self.h_dot = self.h_dot_opt_interp[self.index_control]
                self.h_ddot = self.h_ddot_opt_interp[self.index_control]
            self.index_control += 1

            if self.theta < 0 and self.switch == 0:
                self.switch = 1
            else:
                self.switch = 0
        
        self.update_yoyo_state()
        self.h+=self.h_dot*self.dt
        self.h_dot+=self.h_ddot*self.dt
        self.data.qfrc_applied[0] = -self.T

        # Update yoyo joint displacement
        self.data.qpos[0] = -self.d
        # yoyo physics
       

   
        self.save_yoyo_state_to_csv()

    # ================= YOYO PHYSICS =================
    def update_yoyo_state(self):

  

        self.r_theta = self.r_0 + self.theta * self.alpha

        cur_pos = self.h
        cur_vel = self.h_dot
        cur_acc = self.h_ddot

        # Impact / bounce condition
        if self.theta <= 0 and self.theta_dot < 0:
            self.T_imp = round(
                (2 * np.pi) / (abs(self.theta_dot) * (1 + self.beta)) / self.dt, 0
            )
            self.theta_dot = -self.beta * self.theta_dot
            self.yoyo_z = cur_pos - 2.2 - self.L
            self.T = self.m_yoyo * (
                ((1 + self.beta) * abs(self.theta_dot) * self.r_0) /
                (self.dt * self.T_imp) +
                cur_acc - 9.81
            )
        else:
            self.T = self.m_yoyo * (
                cur_acc +
                (self.alpha * self.theta_dot ** 2) * (self.r_theta * self.theta_ddot)
            )
        state=np.vstack((self.theta, self.theta_dot, self.h, self.h_dot))
        next_state, _ =rk4_step(state,self.h_ddot,self.dt)
        self.theta     = float(next_state[0])
        self.theta_dot = float(next_state[1])
        self.theta_ddot = -self.T * self.r_theta / self.J_yoyo
   
        

        self.z = (
            cur_pos - self.L +
            self.r_0 * self.theta +
            (self.alpha / 2) * self.theta ** 2
        )
        self.z_dot = cur_vel + self.r_theta * self.theta_dot
        self.z_ddot = (
            cur_acc - 9.81 +
            self.alpha * self.theta_dot ** 2 +
            self.r_theta * self.theta_ddot
        )

        self.d = cur_pos - self.z

    # ================= MPC =================
    def update_control(self):

        

        self.index_control = 0

        self.controller.x0_val[0] = abs(self.theta)
        self.controller.x0_val[1] = self.theta_dot
        self.controller.x0_val[2] = self.h
        self.controller.x0_val[3] = self.h_dot

        (
            self.h_opt_interp,
            self.h_dot_opt_interp,
            self.h_ddot_opt_interp
        ) = self.controller.solve()
    def save_yoyo_state_to_csv(self):
         
 
           
  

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
             self.h, self.h_dot, self.h_ddot - 9.81,
            self.T, self.d, 0,
            self.z, self.z_dot, self.z_ddot
        ])

        # Write header once
        if self.index_write == 0:
            with open('yoyo_state.csv', 'w', newline='') as file:
                csv.writer(file).writerow(header)

        # Append data periodically
        if self.index_write % 500 == 0 and self.index_write != 0:
            with open('yoyo_state.csv', 'a', newline='') as file:
                csv.writer(file).writerows(self.csvdata)
            self.csvdata = []

        self.index_write += 1