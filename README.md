# Control Design for yoyo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for yoyo Manipulation with a Quadcopter**.

The project includes:

- Trajectory optimization for a quadcopter–yoyo system
- System identification of the yoyo model based on real measurement data
- State estimation using Kalman filtering
- Robustness analysis of the trajectory optimization framework
- Design and fabrication of the yoyo release mechanism
- Simulation and validation within the AiMotionLab-Virtual environment

Documentation related to the project can be found in the `Documentations` folder:

- **Documentation 1** describes the control design and trajectory optimization framework.
- **Documentation 2** presents the system identification procedure, state estimation methods, robustness tests, and the design of the release mechanism.

![yoyo Drone Demo](yoyo_drone.gif)

## Installation

### Step 0: Prerequisites

This repository relies heavily on the **AiMotionLab-Virtual** framework. Before proceeding, make sure the following dependencies are properly installed:

- AiMotionLab-Virtual:
  https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual

- ACADOS:
  https://github.com/acados/acados

> It is strongly recommended to clone ACADOS inside the `AiMotionLab-Virtual` directory for seamless integration.

### Step 1: Clone This Repository

Clone the repository into the `AiMotionLab-Virtual/scripts` directory:

```bash
cd path/to/AiMotionLab-Virtual/scripts
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git
Quadcopter-Yoyo/
│
├── trajectory_optimization/        # MPC-based control and trajectory generation
│   ├── drone_yoyo_model/           # Dynamic model of the quadcopter–yo-yo system
│   ├── controller_CasAdi.py        # CasADi-based MPC implementation
│   ├── controller_Acados.py        # ACADOS-based MPC implementation
│   └── controller.py               # Unified controller interface
│
├── identification/                 # System identification pipeline
│   ├── collect_data.py             # Experimental data collection
│   ├── preprocess_data.py          # Data cleaning and preprocessing
│   ├── dynamics.py                 # Parametric system model
│   └── model_fitting.py            # Parameter estimation and fitting
│
├── state_estimation/               # State estimation methods
│   └── kalman_filter.py            # Kalman filter implementation
│
├── measurements/                   # Experimental datasets
│   ├── data/                       # Raw measurements
│   ├── archived/                   # Archived experiments
│   ├── plots/                     # Visualization outputs
│   └── betas/                     # Identified parameters
│
├── utils/                          # Shared utilities
│   ├── parameters.py              # Global configuration parameters
│   ├── support.py                 # Helper functions
│   ├── datavisualize.py           # Plotting utilities
│   └── processing_times_visualize.py  # Performance analysis tools
│
├── load_scene.py                  # MuJoCo simulation launcher
└── test_site.py                   # Standalone trajectory optimization test
