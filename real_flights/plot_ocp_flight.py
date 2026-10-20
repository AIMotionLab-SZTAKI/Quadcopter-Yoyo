"""
Visualize recorded OCP real-flight data from measurements/real_flights/ocp/#<n>/.

Usage:
    python real_flights/plot_ocp_flight.py 1        # plot flight #1
    python real_flights/plot_ocp_flight.py 1 3      # plot flights #1 and #3
    python real_flights/plot_ocp_flight.py          # plot all flights
    python real_flights/plot_ocp_flight.py 2 --save # also save SVGs next to the CSVs
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from utils.parameters import params
from identification.dynamics import impact, g, rk4_step_theta

OCP_DIR = os.path.join(PROJECT_ROOT, "measurements", "real_flights", "ocp")

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "figure.titlesize": 18,
    "legend.fontsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})


def load_ocp_flight(flight_dir):
    """Load times, measurements, h_ddot, EKF states [theta, theta_dot, h, h_dot],
    OCP setpoints [h, h_dot, h_ddot, status, servo] and controller states
    [theta, theta_dot, h, h_dot]."""
    load = lambda name: np.loadtxt(os.path.join(flight_dir, name), delimiter=",")
    data = {
        "t": load("times.csv"),
        "h_meas": load("h_meas.csv"),
        "z_meas": load("z_meas.csv"),
        "h_ddot": load("h_ddot.csv"),
        "states": np.atleast_2d(load("states.csv")),
    }
    # older flights saved setpoints.csv up to landing; truncating to n keeps them aligned
    if os.path.exists(os.path.join(flight_dir, "setpoints.csv")):
        data["setpoints"] = np.atleast_2d(load("setpoints.csv"))
    if os.path.exists(os.path.join(flight_dir, "ctrl_states.csv")):
        data["ctrl_states"] = np.atleast_2d(load("ctrl_states.csv"))
    n = min(len(data["t"]), len(data["h_meas"]), len(data["z_meas"]),
            len(data["h_ddot"]), len(data["states"]))
    data = {k: v[:n] for k, v in data.items()}
    data["t"] = data["t"] - data["t"][0]
    return data


def find_collisions(t, h_meas, z_meas):
    """Return times where the yoyo string becomes taut (rising edge of impact())."""
    hits = impact(h_meas, z_meas, params["L"])
    rising = np.flatnonzero(hits[1:] & ~hits[:-1]) + 1
    return t[rising]


def reconstruct_controller_states(t, setpoints, states, collisions):
    """
    Controller states [theta, theta_dot, h, h_dot] for flights recorded before
    ctrl_states.csv was logged: theta is propagated open loop with the commanded
    h_ddot, re-initialized from the EKF at every collision (where a new OCP
    segment starts), and h, h_dot are the setpoints.
    """
    h_ddot_sp = setpoints[:, 2]
    reset = np.zeros(len(t), dtype=bool)
    reset[0] = True
    reset[np.searchsorted(t, collisions)] = True

    x_ctrl = np.empty((len(t), 4))
    x_ctrl[:, 2:4] = setpoints[:, 0:2]
    x_theta = states[0, 0:2]
    for k in range(len(t)):
        if reset[k]:
            # states[k] is logged before the EKF step that applies the impact
            # reset, so the post-impact state (as fed to the OCP) is states[k+1]
            x_theta = states[min(k + 1, len(t) - 1), 0:2]
        x_ctrl[k, 0:2] = x_theta
        if k + 1 < len(t):
            x_theta = np.asarray(rk4_step_theta(x_theta, params["r0"], params["alpha"], params["m"],
                                                params["J"], h_ddot_sp[k], t[k + 1] - t[k])).flatten()
    return x_ctrl


def controller_z(ctrl_states):
    """Yoyo height the controller expects: z = g(x) on the controller states."""
    return np.array([float(g(x, params["L"], params["r0"], params["alpha"])[0])
                     for x in ctrl_states])


def mark_collisions(axs, collisions):
    for ax in axs:
        for tc in collisions:
            ax.axvline(tc, color="red", alpha=0.5, linestyle="--")


def plot_flight(name, data, save_dir=None):
    t = data["t"]
    theta, theta_dot, h, h_dot = data["states"].T
    collisions = find_collisions(t, data["h_meas"], data["z_meas"])

    ctrl_states = data.get("ctrl_states")
    ctrl_label = "ctrl"
    if ctrl_states is None and "setpoints" in data:
        ctrl_states = reconstruct_controller_states(t, data["setpoints"], data["states"], collisions)
        ctrl_label = "ctrl (reconstructed)"

    # Figure 1: measurements and control input
    fig1, axs1 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axs1[0].plot(t, data["h_meas"], label="h_meas (drone)")
    axs1[0].plot(t, data["z_meas"], label="z_meas (yoyo)")
    axs1[0].set_ylabel("height [m]")
    axs1[0].legend()
    axs1[1].plot(t, data["h_meas"] - data["z_meas"])
    axs1[1].axhline(params["L"], color="gray", linestyle=":", label="L")
    axs1[1].set_ylabel("h - z [m]")
    axs1[1].legend()
    axs1[2].plot(t, data["h_ddot"])
    axs1[2].set_ylabel("h_ddot [m/s²]")
    axs1[2].set_xlabel("time [s]")
    for ax in axs1:
        ax.grid(True)
    mark_collisions(axs1, collisions)
    fig1.suptitle(f"Measurements ({len(collisions)} collisions)")
    fig1.tight_layout()

    # Figure 2: EKF states vs controller states
    state_labels = ["theta [rad]", "theta_dot [rad/s]", "h [m]", "h_dot [m/s]"]
    fig2, axs2 = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for i, ax in enumerate(axs2):
        ax.plot(t, data["states"][:, i], label="EKF")
        if ctrl_states is not None:
            ax.plot(t, ctrl_states[:, i], linestyle="-.", label=ctrl_label)
        ax.set_ylabel(state_labels[i])
    axs2[2].plot(t, data["h_meas"], alpha=0.6, linestyle="--", label="h_meas")
    axs2[3].set_xlabel("time [s]")
    for ax in axs2:
        ax.grid(True)
        ax.legend()
    mark_collisions(axs2, collisions)
    fig2.suptitle("EKF vs controller states")
    fig2.tight_layout()

    # Figure 3: measured vs predicted yoyo height (observation model)
    z_pred = h - params["L"] + params["r0"] * theta + 0.5 * params["alpha"] * theta**2
    z_ctrl = controller_z(ctrl_states) if ctrl_states is not None else None
    fig3, axs3 = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs3[0].plot(t, data["z_meas"], label="z_meas")
    axs3[0].plot(t, z_pred, linestyle="--", label="z_pred (EKF)")
    if z_ctrl is not None:
        axs3[0].plot(t, z_ctrl, linestyle="-.", label=f"z_ctrl ({ctrl_label})")
    axs3[0].set_ylabel("z [m]")
    axs3[0].legend()
    axs3[1].plot(t, data["z_meas"] - z_pred, label="z_meas - z_pred")
    if z_ctrl is not None:
        axs3[1].plot(t, data["z_meas"] - z_ctrl, label="z_meas - z_ctrl")
    axs3[1].set_ylabel("error [m]")
    axs3[1].legend()
    axs3[1].set_xlabel("time [s]")
    for ax in axs3:
        ax.grid(True)
    mark_collisions(axs3, collisions)
    fig3.suptitle("z_meas vs z_pred vs z_ctrl")
    fig3.tight_layout()

    figs = [(fig1, "measurements"), (fig2, "states"), (fig3, "z_pred")]

    # Figure 2b: difference between EKF and controller states
    if ctrl_states is not None:
        fig5, axs5 = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
        for i, ax in enumerate(axs5):
            ax.plot(t, data["states"][:, i] - ctrl_states[:, i])
            ax.set_ylabel(f"Δ{state_labels[i]}")
            ax.grid(True)
        axs5[3].set_xlabel("time [s]")
        mark_collisions(axs5, collisions)
        fig5.suptitle(f"EKF - controller states ({ctrl_label})")
        fig5.tight_layout()
        figs.append((fig5, "states_diff"))

    # Figure 4: commanded drone height (setpoints) vs measured
    if "setpoints" in data:
        h_sp, h_dot_sp = data["setpoints"][:, 0], data["setpoints"][:, 1]
        fig4, axs4 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axs4[0].plot(t, data["h_meas"], label="h_meas")
        axs4[0].plot(t, h_sp, linestyle="--", label="h_ctrl (setpoint)")
        axs4[0].set_ylabel("h [m]")
        axs4[0].legend()
        axs4[1].plot(t, data["h_meas"] - h_sp)
        axs4[1].set_ylabel("h_meas - h_ctrl [m]")
        axs4[2].plot(t, h_dot, label="h_dot (EKF)")
        axs4[2].plot(t, h_dot_sp, linestyle="--", label="h_dot_ctrl (setpoint)")
        axs4[2].set_ylabel("h_dot [m/s]")
        axs4[2].legend()
        axs4[2].set_xlabel("time [s]")
        for ax in axs4:
            ax.grid(True)
        mark_collisions(axs4, collisions)
        fig4.suptitle("h_ctrl vs h_meas")
        fig4.tight_layout()
        figs.append((fig4, "h_tracking"))

    if save_dir is not None:
        for fig, tag in figs:
            fig.savefig(os.path.join(save_dir, f"{tag}.svg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flights", nargs="*", help="flight numbers (default: all)")
    parser.add_argument("--save", action="store_true", help="save SVGs into each flight folder")
    args = parser.parse_args()

    if args.flights:
        flight_dirs = [os.path.join(OCP_DIR, f"#{n.lstrip('#')}") for n in args.flights]
    else:
        flight_dirs = sorted(glob.glob(os.path.join(OCP_DIR, "#*")),
                             key=lambda d: int(os.path.basename(d).lstrip("#")))

    for flight_dir in flight_dirs:
        if not os.path.isdir(flight_dir):
            print(f"Skipping {flight_dir}: not found")
            continue
        name = os.path.basename(flight_dir)
        plot_flight(name, load_ocp_flight(flight_dir), flight_dir if args.save else None)

    plt.show()


if __name__ == "__main__":
    main()
