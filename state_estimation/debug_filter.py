import os
import numpy as np
import csv
import matplotlib.pyplot as plt
from state_estimation.kalman_filter import EKF
from utils.parameters import params,beta,dt_optitrack
def load_states_from_measurements(number):
    measurement_file_path=f'/home/tomi/Quadcopter-Yoyo/measurements/real_flights/ocp/#{number}/states.csv'
    theta_list = []
    theta_dot_list = []
    h_list = []
    h_dot_list = []
    with open(measurement_file_path, 'r') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=',', quotechar='|')
        for row in spamreader:
            theta_list.append(float(row[0]))
            theta_dot_list.append(float(row[1]))
            h_list.append(float(row[2]))
            h_dot_list.append(float(row[3]))
    return theta_list, theta_dot_list, h_list, h_dot_list
def load_filter_inputs_from_measurements(number):
    h_meas_path=f'/home/tomi/Quadcopter-Yoyo/measurements/real_flights/ocp/#{number}/h_meas.csv'
    z_meas_path=f'/home/tomi/Quadcopter-Yoyo/measurements/real_flights/ocp/#{number}/z_meas.csv'
    h_ddot_meas_path=f'/home/tomi/Quadcopter-Yoyo/measurements/real_flights/ocp/#{number}/h_ddot.csv'
    h_meas_list = []
    z_meas_list = []
    h_ddot_meas_list = []
    with open(h_meas_path, 'r') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=',', quotechar='|')
        for row in spamreader:
            h_meas_list.append(float(row[0]))
    with open(z_meas_path, 'r') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=',', quotechar='|')
        for row in spamreader:
            z_meas_list.append(float(row[0]))
    with open(h_ddot_meas_path, 'r') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=',', quotechar='|')
        for row in spamreader:
            h_ddot_meas_list.append(float(row[0]))
    return h_meas_list, z_meas_list, h_ddot_meas_list
def plot_states(theta_list, theta_dot_list, h_list, h_dot_list):
   
    time = np.arange(len(theta_list))
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(time, theta_list)
    plt.title('Theta (rad)')
    plt.subplot(2, 2, 2)
    plt.plot(time, theta_dot_list)
    plt.title('Theta dot (rad/s)')
    plt.subplot(2, 2, 3)
    plt.plot(time, h_list)
    plt.title('Height (m)')
    plt.subplot(2, 2, 4)
    plt.plot(time, h_dot_list)
    plt.title('Height dot (m/s)')
    plt.tight_layout()
    plt.show()
def plot_input(h_meas_list,z_meas_list,h_ddot_meas_list):
    time = np.arange(len(h_meas_list))
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(time, h_meas_list)
    plt.title('drone height (m)')
    plt.subplot(2, 2, 2)
    plt.plot(time, z_meas_list)
    plt.title('yoyo height (m)')
    plt.subplot(2, 2, 3)
    plt.plot(time, h_ddot_meas_list)
    plt.title('drone actuator (m/s^2)')
   
    plt.tight_layout()
    plt.show()
'''
number=3
h_meas_list, z_meas_list, h_ddot_meas_list = load_filter_inputs_from_measurements(number)
theta_list, theta_dot_list, h_list, h_dot_list = load_states_from_measurements(number)
x0=np.array([theta_list[0],theta_dot_list[0],h_meas_list[0],h_dot_list[0]])

def run_EKF(h_meas,z_meas,h_ddot,x0):
    h_pred=[]
    z_pred=[]
    theta_pred =[]
    theta_dot_pred =[]
    h_dot_pred=[]
    f=EKF(params['r0'],params['alpha'],params['m'],params['J'],params['L'],dt_optitrack,beta,x0)
    for h,z,u in zip(h_meas,z_meas,h_ddot):
        x_est = f.step(z,h,u)
        theta_pred.append(x_est[0])
        theta_dot_pred.append(x_est[1])
        h_pred.append(x_est[2])
        h_dot_pred.append(x_est[3])
        z_pred.append(h
            - params["L"]
            + params["r0"] * x_est[0]
            + 0.5 * params["alpha"] * x_est[0]**2)
    return h_pred,z_pred,theta_pred,theta_dot_pred,h_dot_pred
def prediction_vs_reality(h_meas, z_meas, h_pred, z_pred):
    time_h = np.arange(len(h_meas))
    time_z = np.arange(len(z_meas))

    plt.figure(figsize=(12, 8))

    # Drone height
    plt.subplot(2, 1, 1)
    plt.plot(time_h, h_meas, label="Measured")
    plt.plot(time_h, h_pred, label="Predicted")
    plt.title("Drone height")
    plt.xlabel("Time step")
    plt.ylabel("Height (m)")
    plt.legend()
    plt.grid()

    # Yoyo height
    plt.subplot(2, 1, 2)
    plt.plot(time_z, z_meas, label="Measured")
    plt.plot(time_z, z_pred, label="Predicted")
    plt.title("Yoyo height")
    plt.xlabel("Time step")
    plt.ylabel("Height (m)")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

h_pred,z_pred,theta_pred,theta_dot_pred,h_dot_pred=run_EKF(h_meas_list,z_meas_list,h_ddot_meas_list,x0)
prediction_vs_reality(h_meas_list,z_meas_list,h_pred,z_pred)
plot_states(theta_list, theta_dot_list, h_list,h_dot_list)
plot_states(theta_pred, theta_dot_pred ,h_pred,h_dot_pred)
'''