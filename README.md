# Control Design for Yoyo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for Yoyo Manipulation with a Quadcopter**.

The project includes trajectory optimization for a quadcopter–yoyo system, system identification of the yoyo model based on real measurement data, state estimation using Kalman filtering, robustness analysis of the trajectory optimization framework, design and fabrication of the yoyo release mechanism, as well as simulation and validation within the AiMotionLab-Virtual environment.

## Installation



### Step 1: Clone This Repository

Clone the repository:

```bash
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git
```

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

> **Note:** It is recommended to use a dedicated Python virtual environment to avoid dependency conflicts.

### Step 2: Prerequisites

This repository depends heavily on the **AiMotionLab-Virtual** framework. Before proceeding, make sure that both **AiMotionLab-Virtual** and **ACADOS** are installed correctly.

#### AiMotionLab-Virtual

- Repository: https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual

#### ACADOS

- Repository: https://github.com/acados/acados
- Installation Guide: https://docs.acados.org/installation/index.html

> **Note:** ACADOS must be built from source. Follow the official installation guide to build the library, configure the required environment variables, and enable the Python interface, which is required by this project.

#### libmotioncapture

For system identification and data collection, this project requires a modified version of **libmotioncapture**. The Python bindings were extended to expose individual rigid body and marker (point cloud) data directly from Python. Therefore, **libmotioncapture** must also be built from source.

- Repository: https://github.com/IMRCLab/libmotioncapture

Modify the following file:

```text
/PATH_TO_LIBMOTIONCAPTURE/libmotioncapture/src/python_bindings.cpp
```

Add the following properties to the `MotionCapture` Python bindings:

```cpp
py::class_<MotionCapture>(m, "MotionCapture")
    .def("waitForNextFrame", &MotionCapture::waitForNextFrame,
         py::call_guard<py::gil_scoped_release>())
    .def_property_readonly("rigidBodies", &MotionCapture::rigidBodies)
    .def_property_readonly("pointCloud", &MotionCapture::pointCloud);
```

> **Note:** After applying the modifications, rebuild and reinstall **libmotioncapture** from source so that the updated Python bindings become available.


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

- **Önlab 1** (`Onlab_1.pdf`): Control design and trajectory optimization framework
- **Diplomaterv v1** (`Diplomaterv_v1.pdf`): System identification, state estimation, robustness tests, and release mechanism design
- **TDK** (`TDK.pdf`, LaTeX source in `TDK_source.zip`): Control design for yoyo manipulation with a quadcopter

Figures used in the documentation are stored in the `figures` folder.
