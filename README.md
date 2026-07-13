# Control Design for Yoyo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for Yoyo Manipulation with a Quadcopter**.

The project includes trajectory optimization for a quadcopter–yoyo system, system identification of the yoyo model based on real measurement data, state estimation using Kalman filtering, robustness analysis of the trajectory optimization framework, design and fabrication of the yoyo release mechanism, as well as simulation and validation within the AiMotionLab-Virtual environment.

## Installation

### Step 0: Prerequisites

This repository relies heavily on the AiMotionLab-Virtual framework. Before proceeding, ensure that it is properly installed together with ACADOS. The recommended setup is to clone ACADOS inside the AiMotionLab-Virtual directory for seamless integration.

For system identification we used the **libmotioncapture** repository to access marker-level motion capture data. The library must be built from source to enable the required Python bindings.

- AiMotionLab-Virtual:
  https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual

- ACADOS:
  https://github.com/acados/acados

For system identification and data collection, we extended the OptiTrack/libmotioncapture Python bindings to access individual marker and rigid body data directly from Python. Therefore, the **libmotioncapture** repository must be built from source.

- libmotioncapture:
  https://github.com/IMRCLab/libmotioncapture

The modification was made in the following file:
`/PATH_TO_LIBMOTIONCAPTURE/libmotioncapture/src/python_bindings.cpp`

It adds additional Python-accessible properties:

```cpp
py::class_<MotionCapture>(m, "MotionCapture")
    .def("waitForNextFrame", &MotionCapture::waitForNextFrame,
         py::call_guard<py::gil_scoped_release>())
    .def_property_readonly("rigidBodies", &MotionCapture::rigidBodies)
    .def_property_readonly("pointCloud", &MotionCapture::pointCloud);
```




### Step 1: Clone This Repository

Clone the repository into the `AiMotionLab-Virtual/scripts` directory:

```bash
cd path/to/AiMotionLab-Virtual/scripts
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git
```

## Repository Structure

The repository is organized as follows:

Quadcopter-Yoyo/

├── trajectory_optimization/        MPC-based control and trajectory generation  
│   ├── drone_yoyo_model/           Dynamic model of the quadcopter–yoyo system  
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
│   └──identification/
|       ├── data/                       Raw measurements  
│       ├── archived/                   Archived experiments  
│       ├── plots/                      Visualization outputs  
│       └── betas/                      Identified parameters
|   └──real_flights/
|       ├── h_ddot/                     Applied acceleration  
│       ├── h_meas/                     Measured drone height  
│       ├── times/                      Timestamps
│       └── z_meas/                     Measured yoyo height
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
