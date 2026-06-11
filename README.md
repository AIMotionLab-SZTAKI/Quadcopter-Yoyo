# Control Design for Yo-Yo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for Yo-Yo Manipulation with a Quadcopter**.

The project includes trajectory optimization for a quadcopter–yo-yo system, system identification of the yo-yo model based on real measurement data, state estimation using Kalman filtering, robustness analysis of the trajectory optimization framework, design and fabrication of the yo-yo release mechanism, as well as simulation and validation within the AiMotionLab-Virtual environment.

![Yo-Yo Drone Demo](yoyo_drone.gif)


## Documentation
Documentation related to the project can be found in the `Documentations` folder:

- **Documentation 1**: Control design and trajectory optimization framework
- **Documentation 2**: System identification, state estimation, robustness tests, and release mechanism design



## Installation

### Prerequisites

This repository relies heavily on the AiMotionLab-Virtual framework. Before proceeding, ensure that it is properly installed together with ACADOS. The recommended setup is to clone ACADOS inside the AiMotionLab-Virtual directory for seamless integration. For the ideiticiation we used the libmoitoncatpure repostory for skae oft he markekr locmotion.

For system identification and data collection, we extended the OptiTrack/libmotioncapture Python bindings to access individual marker and rigid body data directly from Python.

The modification was made in the following file: /PATH_TO_LIBMOITONCAPTURE/libmotioncapture/src/python_bindings.cpp.
and adds additional Python-accessible properties:

```cpp
py::class_<MotionCapture>(m, "MotionCapture")
    .def("waitForNextFrame", &MotionCapture::waitForNextFrame,
         py::call_guard<py::gil_scoped_release>())
    .def_property_readonly("rigidBodies", &MotionCapture::rigidBodies)
    .def_property_readonly("pointCloud", &MotionCapture::pointCloud);
```

This modification is required for the data acquisition pipeline implemented in:
identification/collect_data.py.


AiMotionLab-Virtual can be found here: https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual  
ACADOS can be found here: https://github.com/acados/acados
libmotioncapture can be found here: https://github.com/IMRCLab/libmotioncapture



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

Documentation related to the project can be found in the `Documentations` folder:

- **Documentation 1**: Control design and trajectory optimization framework
- **Documentation 2**: System identification, state estimation, robustness tests, and release mechanism design

## Installation

### Step 0: Prerequisites

This repository relies heavily on the **AiMotionLab-Virtual** framework. Before proceeding, make sure the following dependencies are properly installed:

- AiMotionLab-Virtual:
  https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual

- ACADOS:
  https://github.com/acados/acados

- libmotioncapture:
  https://github.com/IMRCLab/libmotioncapture

> It is strongly recommended to clone ACADOS inside the `AiMotionLab-Virtual` directory for seamless integration.

### Step 1: Clone This Repository

Clone the repository into the `AiMotionLab-Virtual/scripts` directory:

```bash
cd path/to/AiMotionLab-Virtual/scripts
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git
