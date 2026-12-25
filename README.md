# Control Design for Yoyo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for Yoyo Manipulation with a Quadcopter**.

The goal is to play with a yoyo using a quadcopter: the drone moves vertically so that the yoyo keeps winding up and down on its string. The repository covers:

- **System identification** of the yoyo model from motion capture measurements
- **State estimation** with an extended Kalman filter (EKF) that handles the impacts
- **Trajectory optimization** with CasADi and ACADOS, using two strategies:
  - *one-shot*: the optimal control problem (OCP) is solved once per period, at the impact
  - *shrinking horizon*: the plan is also re-optimized every 100 ms until the next impact
- **Benchmark controller**: a switching PD controller based on Jin and Zacksenhouse [1]
- **Robustness analysis** with model mismatch and Monte Carlo simulations
- **Real flights** with a Bumblebee quadcopter, OptiTrack, and Crazyradio

![Quadcopter playing with a yoyo](figures/yoyo_drone.gif)
<img width="480" height="600" alt="yoyo flight cut" src="https://github.com/user-attachments/assets/c3a382ea-6bcb-45ff-82d3-94d5cc2deb36" />


## Installation

The software was developed with Python 3.12 on Linux.

### Step 1: Clone This Repository

Clone the repository:

```bash
git clone https://github.com/AIMotionLab-SZTAKI/Quadcopter-Yoyo.git
cd Quadcopter-Yoyo
```

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the Python dependencies:

```bash
pip install numpy scipy matplotlib pandas casadi pyusb libusb-package pynput
```

### Step 2: Prerequisites

| Dependency | Needed for |
| --- | --- |
| ACADOS | trajectory optimization, all controllers |
| libmotioncapture (modified) | data collection, real flights, and `test_site.py` |
| AIMotionLab-Virtual | MuJoCo simulation (`load_scene.py`) |

#### AIMotionLab-Virtual

- Repository: https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual

Clone it and install it into the virtual environment with `pip install -e /PATH_TO/AIMotionLab-Virtual`.

#### ACADOS

- Repository: https://github.com/acados/acados
- Installation Guide: https://docs.acados.org/installation/index.html

> **Note:** ACADOS must be built from source. Follow the official installation guide to build the library, configure the required environment variables, and enable the Python interface, which is required by this project.

```bash
pip install -e /PATH_TO/acados/interfaces/acados_template
export ACADOS_SOURCE_DIR="/PATH_TO/acados"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/PATH_TO/acados/lib"
```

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

The path of the modified library is set with `sys.path.insert(...)` at the top of the following files and has to be changed to the local path:

- `identification/collect_data.py`
- `real_flights/flight_utils.py`
- `real_flights/test_site_stream_trajectory.py`
- `real_flights/test_site_stream_trajectory_shrinking_horizon.py`


## Repository Structure

```text
Quadcopter-Yoyo/
├── trajectory_optimization/                     Controllers
│   ├── controller.py                            Common controller interface
│   ├── controller_CasAdi.py                     Reference OCP with CasADi and IPOPT
│   ├── controller_Acados.py                     Real-time OCP with ACADOS (one-shot)
│   ├── controller_Acados_ShrinkingHorizon.py    Shrinking-horizon strategy
│   ├── controller_PD.py                         Switching PD controller (benchmark)
│   └── drone_yoyo_model/                        Drone–yoyo model for the MuJoCo simulation
│
├── identification/                              System identification
│   ├── collect_data.py                          Data recording with OptiTrack
│   ├── preprocess_data.py                       Data loading, impact detection, differentiation
│   ├── dynamics.py                              Yoyo model and RK4 integrator
│   ├── model_fitting.py                         Parameter estimation and open-loop validation
│   └── visualize_data.py                        Plot of the recorded trajectories
│
├── state_estimation/
│   ├── kalman_filter.py                         EKF with impact reset
│   └── debug_filter.py                          Offline re-run of the EKF on recorded flights
│
├── real_flights/                                Real-flight software
│   ├── test_site_stream_trajectory.py           Flight script, one-shot strategy
│   ├── test_site_stream_trajectory_shrinking_horizon.py
│   │                                            Flight script, shrinking horizon
│   ├── trajectories.py                          Trajectory segments, flight state machine, solver process
│   ├── flight_utils.py                          OptiTrack receiver and radio streaming
│   ├── crazyradio.py                            Crazyradio driver (Bitcraze)
│   ├── plot_ocp_flight.py                       Plots of the recorded flights
│   └── plot_shrinking_horizon_flight.py         Thesis figures of a shrinking-horizon flight
│
├── measurements/
│   ├── identification/
│   │   ├── data/                                Recorded yoyo trajectories (yoyo_v1, yoyo_v2, yoyo_v3)
│   │   ├── plots/                               Plots of the recordings
│   │   └── betas/                               Restitution coefficient data
│   └── real_flights/
│       ├── ocp/#1 ... #6/                       Shrinking-horizon flights
│       ├── archive/, real_scucces/              Earlier flights
│       ├── EKF_flight/                          Flight for testing the EKF
│       └── *.csv                                Last recorded flight
│
├── utils/
│   ├── parameters.py                            Physical, OCP, and experiment parameters
│   ├── support.py                               Integrator, interpolation, and plotting helpers
│   ├── data_visualize.py                        Plots of the simulation data
│   ├── data_visualize_from_csv.py               Plots of the simulation data
│   └── proccesing_times_visualize.py            Plot of the solver computation times
│
├── common/                                      MuJoCo scene files
├── figures/                                     Generated figures and videos
├── Documentations/                              Reports and thesis
│
├── test_site.py                                 Identification and state estimation
├── test_site_pd.py                              Simulation of the switching PD controller
├── test_site_shrinking_horizon.py               One-shot and shrinking horizon comparison, dry run
├── test_site_shrinking_horizon_robust.py        Thesis scenarios and Monte Carlo analysis
└── load_scene.py                                MuJoCo simulation launcher
```

Each recorded flight contains the measured drone height (`h_meas.csv`), the measured yoyo height (`z_meas.csv`), the applied vertical acceleration (`h_ddot.csv`), and the timestamps (`times.csv`). The flights in `ocp/` also contain the EKF states (`states.csv`), the planned states (`ctrl_states.csv`), the streamed setpoints (`setpoints.csv`), and the log of the plan switches (`replans.csv`).

## Usage

Run every script from the root folder of the repository.

### Simulation and identification

| Command | Description |
| --- | --- |
| `python test_site.py` | Identifies the yoyo parameters, validates the model, and runs the EKF on recorded data. The one-shot control loops can be enabled in the file. |
| `python test_site_pd.py` | Simulates the switching PD controller with two gain settings. |
| `python test_site_shrinking_horizon.py` | Compares the one-shot and shrinking-horizon strategies with and without model mismatch, then runs the flight software with a simulated drone and yoyo. |
| `python test_site_shrinking_horizon_robust.py` | Runs the thesis scenarios and the Monte Carlo analysis (about 15 minutes; set `MC_RUNS = 0` to skip it). |
| `python load_scene.py` | Launches the MuJoCo simulation. It has not been updated to the current controllers and does not run in its present form. |

The parameters are set in `utils/parameters.py`. `test_site_pd.py` and `test_site_shrinking_horizon_robust.py` override some of them with the values used in the thesis.

### Real flights

```bash
python real_flights/test_site_stream_trajectory.py                      # one-shot
python real_flights/test_site_stream_trajectory_shrinking_horizon.py    # shrinking horizon
```

The scripts require an OptiTrack system, a Crazyradio, and the modified libmotioncapture. Set the OptiTrack IP address, the rigid body name, and the radio channel in the scripts before the flight.

> **Warning:** Press **SPACE** for an emergency landing.

The data is saved to `measurements/real_flights/` and `measurements/real_flights/ocp/`, and the next flight overwrites it. To keep a flight, move the files from `ocp/` to a numbered folder, e.g., `ocp/#7/`.

An actual real flight's video can be found here: https://youtube.com/shorts/-B20k-tjaRE

### Plotting recorded flights

```bash
python real_flights/plot_ocp_flight.py 1 3               # flights #1 and #3
python real_flights/plot_ocp_flight.py                   # all flights
python real_flights/plot_ocp_flight.py 2 --save          # also saves the plots as SVG
python real_flights/plot_shrinking_horizon_flight.py 2   # thesis figures of flight #2
```

## Documentation

The documents are in the `Documentations` folder:

- **Master's thesis** (`Diplomaterv_v2.pdf`): *Developing a drone yoyo game using a quadcopter*, the complete and most recent description of the project
- **TDK** (`TDK.pdf`, LaTeX source in `TDK_source.zip`): *Control Design for Yoyo Manipulation with a Quadcopter*
- **Diplomaterv v1** (`Diplomaterv_v1.pdf`): System identification, state estimation, robustness tests, and release mechanism design
- **Önlab 1** (`Onlab_1.pdf`): Control design and trajectory optimization framework

## References

[1] H.-L. Jin and M. Zacksenhouse, "Robotic Yoyo Playing With Visual Feedback," *IEEE Transactions on Robotics*, vol. 20, no. 4, pp. 736–744, 2004. DOI: [10.1109/TRO.2004.829478](https://doi.org/10.1109/TRO.2004.829478)
