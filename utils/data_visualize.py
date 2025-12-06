import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read CSV file
df = pd.read_csv("drone_state.csv", header=0)

# Sampling time
dt = 0.001
time = df.index * dt

# --- Identify time points where Theta < 0 ---
theta_negative_times = time[df["Theta"] < 0]

# Function to plot vertical dashed lines
def plot_vertical_lines(ax, times):
    for t in times:
        ax.axvline(t, color='red', linestyle='--', alpha=0.5)
'''
# --- Yoyo Angular Dynamics ---
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
fig.suptitle("Yoyo Angular Dynamics", fontsize=16)

axs[0].plot(time, df["Theta"], color="blue", linewidth=0.9, label="Angle")
plot_vertical_lines(axs[0], theta_negative_times)
axs[0].set_ylabel(r"$\theta$ [rad]")
axs[0].set_title("Angle")
axs[0].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[1].plot(time, df["Theta_dot"], color="green", linewidth=0.9, label="Angular velocity")
plot_vertical_lines(axs[1], theta_negative_times)
axs[1].set_ylabel(r"$\dot{\theta}$ [rad/s]")
axs[1].set_title("Angular Velocity")
axs[1].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[2].plot(time, df["Theta_ddot"], color="red", linewidth=0.9, label="Angular acceleration")
plot_vertical_lines(axs[2], theta_negative_times)
axs[2].set_ylabel(r"$\ddot{\theta}$ [rad/s²]")
axs[2].set_xlabel("Time [s]")
axs[2].set_title("Angular Acceleration")
axs[2].legend(loc="upper left", fontsize=8, framealpha=0.6)
plt.savefig("Figure_1.svg", format="svg")
plt.show()


# --- Yoyo Position Dynamics ---
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
fig.suptitle("Yoyo Position Dynamics", fontsize=16)

axs[0].plot(time, df["z"], color="blue", linewidth=0.9, label="Position")
plot_vertical_lines(axs[0], theta_negative_times)
axs[0].set_ylabel(r"$z$ [m]")
axs[0].set_title("Position")
axs[0].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[1].plot(time, df["z_dot"], color="green", linewidth=0.9, label="Velocity")
plot_vertical_lines(axs[1], theta_negative_times)
axs[1].set_ylabel(r"$\dot{z}$ [m/s]")
axs[1].set_title("Velocity")
axs[1].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[2].plot(time, df["z_ddot"], color="red", linewidth=0.9, label="Acceleration")
plot_vertical_lines(axs[2], theta_negative_times)
axs[2].set_ylabel(r"$\ddot{z}$ [m/s²]")
axs[2].set_xlabel("Time [s]")
axs[2].set_title("Acceleration")
axs[2].legend(loc="upper left", fontsize=8, framealpha=0.6)
plt.savefig("Figure_2.svg", format="svg")

plt.show()
# --- Drone State vs Desired State ---
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
fig.suptitle("Drone State and Desired Trajectories", fontsize=16)

axs[0].plot(time, df["h"], color="red", linewidth=0.9, label="Desired trajectory")
axs[0].plot(time, df["pos"], color="blue", linewidth=0.9, label="Achieved trajectory")
plot_vertical_lines(axs[0], theta_negative_times)
axs[0].set_ylabel(r"$h$ [m]")
axs[0].set_title("Position")
axs[0].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[1].plot(time, df["h_dot"], color="red", linewidth=0.9, label="Desired trajectory")
axs[1].plot(time, df["vel"], color="blue", linewidth=0.9, label="Achieved trajectory")
plot_vertical_lines(axs[1], theta_negative_times)
axs[1].set_ylabel(r"$\dot{h}$ [m/s]")
axs[1].set_title("Velocity")
axs[1].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[2].plot(time, df["h_ddot"], color="red", linewidth=0.9, label="Desired trajectory")
axs[2].plot(time, df["acc"], color="blue", linewidth=0.9, label="Achieved trajectory")
plot_vertical_lines(axs[2], theta_negative_times)
axs[2].set_ylabel(r"$\ddot{h}$ [m/s²]")
axs[2].set_xlabel("Time [s]")
axs[2].set_title("Acceleration")
axs[2].legend(loc="upper left", fontsize=8, framealpha=0.6)
plt.savefig("Figure_3.svg", format="svg")

plt.show()

# --- Forces ---
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
fig.suptitle("Forces", fontsize=16)

axs[0].plot(time, df["tension"], color="blue", linewidth=0.9, label="Cable Tension")
plot_vertical_lines(axs[0], theta_negative_times)
axs[0].set_ylabel("T [N]")
axs[0].set_title("Cable Tension")
axs[0].legend(loc="upper left", fontsize=8, framealpha=0.6)

axs[1].plot(time, df["f"], color="green", linewidth=0.9, label="Applied Propeller Force")
plot_vertical_lines(axs[1], theta_negative_times)
axs[1].set_ylabel("F [N]")
axs[1].set_title("Applied Propeller Force")
axs[1].set_xlabel("Time [s]")
axs[1].legend(loc="upper left", fontsize=8, framealpha=0.6)
plt.savefig("Figure_4.svg", format="svg")
plt.show()
'''
# --- Yoyo Position Dynamics ---
fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
fig.suptitle("Yoyo Position Dynamics", fontsize=16)

# Plot position
ax.plot(time, df["z"], color="blue", linewidth=0.9, label=r"$z$ [m]")

# Vertical dashed lines where Theta < 0
plot_vertical_lines(ax, theta_negative_times)

# Labels and legend
ax.set_xlabel("Time [s]")
ax.set_ylabel(r"$z$ [m]")
ax.legend(loc="upper left", fontsize=8, framealpha=0.6)

# Save as SVG
plt.savefig("Figure_2.svg", format="svg")

plt.show()
