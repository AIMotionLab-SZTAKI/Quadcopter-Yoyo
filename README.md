### Control Design for Yoyo Playing with Quadcopters

### Premise
This GitHub repository contains the source code for the **Control Design for Yoyo Playing with Quadcopters**,  
which implements a trajectory optimization planner.  

The documentation for this work can be found in **Yoyo-drone.pdf**.

![Yoyo drone demo](yoyo_drone.gif)


### Installation

#### Step 0: Prerequisites

This repository heavily relies on the **AiMotionLab-Virtual** repository. Before proceeding, make sure it is properly set up:

* AiMotionLab-Virtual GitHub repository: [https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual](https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual)
* **ACADOS** framework: [https://github.com/acados/acados](https://github.com/acados/acados)

  > It is strongly recommended to clone ACADOS **inside** the `AiMotionLab-Virtual` directory for correct integration.

#### Step 1: Clone This Repository

Clone this repository inside the `AiMotionLab-Virtual/scripts` folder:

```bash
cd path/to/AiMotionLab-Virtual/scripts
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git
```

#### Step 2: Create Virtual Environment

Create a Python virtual environment for convenient dependency management:

```bash
cd Quadcopter-Yoyo
python3 -m venv venv
source venv/bin/activate
```
After that, install the dependencies listed in `requirements.txt`. Make sure that **ACADOS** and **AiMotionLab-Virtual** are already installed, as described in **Step 0**.

### Usage

The repository has the following structure:

```
project_root/
├── MPC_Casadi/            # CasADi-based controller implementation
│   └── controller_CasAdi.py
├── MPC_Acados/            # ACADOS-based controller implementation
│   └── controller_Acados.py
├── utils/                 # Helper and visualization functions, and parameters
│   ├── parameters.py
│   ├── support.py
│   ├── datavisualize.py
│   └── processing_times_visualize.py
├── drone_yoyo_model/      # Drone-yoyo model
│   └── yoyo_bumblebee_MPC.py
├── controller.py
├── load_scene.py
└── test_site.py
```
- **test_site.py**: This file allows testing the trajectory optimization algorithm standalone (without MuJoCo simulation).  
- **load_scene.py**: This file loads the drone model into the MuJoCo simulation and applies the trajectory optimization.  
- **utils/**: This folder contains all support functions, visualization tools, and parameters.
