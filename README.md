# Control Design for Yo-Yo Manipulation with a Quadcopter

## Overview

This repository contains the source code developed for the project **Control Design for Yo-Yo Manipulation with a Quadcopter**.

The project includes:

- Trajectory optimization for a quadcopter–yo-yo system
- System identification of the yo-yo model based on real measurement data
- State estimation using Kalman filtering
- Robustness analysis of the trajectory optimization framework
- Design and fabrication of the yo-yo release mechanism
- Simulation and validation within the AiMotionLab-Virtual environment

Documentation related to the project can be found in the `Documentations` folder:

- **Documentation 1** describes the control design and trajectory optimization framework.
- **Documentation 2** presents the system identification procedure, state estimation methods, robustness tests, and the design of the release mechanism.

![Yo-Yo Drone Demo](yoyo_drone.gif)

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
