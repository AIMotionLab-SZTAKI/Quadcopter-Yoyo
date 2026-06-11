# Control Design for Yo-Yo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for Yo-Yo Manipulation with a Quadcopter**.

The project includes trajectory optimization for a quadcopter–yo-yo system, system identification of the yo-yo model based on real measurement data, state estimation using Kalman filtering, robustness analysis of the trajectory optimization framework, design and fabrication of the yo-yo release mechanism, as well as simulation and validation within the AiMotionLab-Virtual environment.

Documentation related to the project can be found in the `Documentations` folder. Documentation 1 describes the control design and trajectory optimization framework, while Documentation 2 presents the system identification procedure, state estimation methods, robustness tests, and the design of the release mechanism.

![Yo-Yo Drone Demo](yoyo_drone.gif)

## Installation

### Prerequisites

This repository relies heavily on the AiMotionLab-Virtual framework. Before proceeding, ensure that it is properly installed together with ACADOS. The recommended setup is to clone ACADOS inside the AiMotionLab-Virtual directory for seamless integration.

AiMotionLab-Virtual can be found here: https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual  
ACADOS can be found here: https://github.com/acados/acados

### Clone the repository

To set up the project, clone it into the scripts directory of AiMotionLab-Virtual:

cd path/to/AiMotionLab-Virtual/scripts  
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git

## Repository Structure

The repository is organized as follows:

Quadcopter-Yoyo/

├── trajectory_optimization/        MPC-based control and trajectory generation  
│   ├── drone_yoyo_model/           Dynamic model of the quadcopter–yo-yo system  
│   ├── controller_CasAdi.py        CasADi-based MPC implementation  
│   ├── controller_Acados.py        ACADOS-based MPC implementation  
│   └── controller.py               Unified controller interface  

├── identification/                 System identification pipeline  
│   ├── collect_data.py             Experimental data collection  
│   ├── preprocess_data.py          Data cleaning and preprocessing  
│   ├── dynamics.py                 Parametric system model  
│   └── model_fitting.py            Parameter estimation and fitting  

├── state_estimation/               State estimation methods  
│   └── kalman_filter.py            Kalman filter implementation  

├── measurements/                   Experimental datasets  
│   ├── data/                       Raw measurements  
│   ├── archived/                   Archived experiments  
│   ├── plots/                      Visualization outputs  
│   └── betas/                      Identified parameters  

├── utils/                          Shared utilities  
│   ├── parameters.py              Global configuration parameters  
│   ├── support.py                 Helper functions  
│   ├── datavisualize.py           Plotting utilities  
│   └── processing_times_visualize.py  Performance analysis tools  

├── load_scene.py                  MuJoCo simulation launcher  
└── test_site.py                   Standalone trajectory optimization test  

## Usage

The main entry points of the repository are:

- `test_site.py`: runs trajectory optimization without simulation  
- `load_scene.py`: launches the full MuJoCo simulation environment

## Documentation

Additional details about the system, control design, identification procedure, state estimation, robustness analysis, and release mechanism design can be found in the `Documentations` folder.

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
