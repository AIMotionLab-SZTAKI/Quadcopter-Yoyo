# ================================================================
# 0) IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from utils.parameters import *
from utils.support import yoyo_height
from trajectory_optimization.controller_PD import Controller_PD

# ================================================================
# 1) SETTINGS
# ================================================================
CYCLES = 100              # impacts per simulation (same as test_site_shrinking_horizon.py)
SEED = 0

# PD controller of Jin & Zacksenhouse (2004), eq. (3)
KAPPA = 0.3               # push = KAPPA * g, stable for kappa > kappa_s (~0.146 with beta)
C1, C2 = 10.0, 60.0       # PD gains of the return phase (paper Table II)

RUN_OCP = True            # one-shot OCP (one solve per period) on the same nominal plant

N_CYCLES_SHOWN = 6        # periods in the time plots
FIG_PREFIX = "figures/pd_vs_ocp"


# ================================================================
# 2) METRICS
# ================================================================
def mean_height_per_period(log):
    """Mean drone height between consecutive impacts."""
    t, h, ti = log["t"], log["x"][:, 2], log["t_impacts"]
    return np.array([h[(t >= a) & (t < b)].mean() for a, b in zip(ti[:-1], ti[1:])])


def constraint_metrics(log, label):
    """
    Same impact errors as print_metrics, plus the constraints of the OCP:
    input bounds [U_min, U_max] on the commanded acceleration, state bounds
    on h and theta, and the drift of the drone height over the periods.
    """
    x = log["x"]
    u = log["u_cmd"] if "u_cmd" in log else log["u"]
    theta_dot_err = log["theta_dot_impacts"][1:] - theta_dot_ref
    h_err = log["h_impacts"][1:] - h_ref
    h_mean = mean_height_per_period(log)
    periods = np.arange(len(h_mean))

    below, above = u < U_min - 1e-9, u > U_max + 1e-9
    viol = np.maximum(U_min - u, 0) + np.maximum(u - U_max, 0)

    print(f"\n--- {label} ---")
    print(f"impacts:                   {len(log['t_impacts'])}")
    print(f"period (mean):             {np.mean(log['T_real']):.3f} s")
    print(f"theta_dot error at impact: mean {np.mean(theta_dot_err):+.2f}, "
          f"RMS {np.sqrt(np.mean(theta_dot_err ** 2)):.2f} rad/s")
    print(f"h error at impact:         mean {np.mean(h_err) * 1000:+.1f}, "
          f"RMS {np.sqrt(np.mean(h_err ** 2)) * 1000:.1f} mm")
    print(f"u range (commanded):       {u.min():.2f} .. {u.max():.2f} m/s^2 "
          f"(limits {U_min:.2f} .. {U_max})")
    print(f"input bound violated:      {100 * np.mean(below | above):.1f} % of the time "
          f"(below U_min {100 * np.mean(below):.1f} %, above U_max {100 * np.mean(above):.1f} %), "
          f"max {viol.max():.2f} m/s^2")
    print(f"h range:                   {x[:, 2].min():.3f} .. {x[:, 2].max():.3f} m "
          f"(limits {h_min} .. {h_max})")
    print(f"theta max:                 {x[:, 0].max():.1f} rad (limit {theta_max:.1f})")
    if len(h_mean) > 2:
        slope = np.polyfit(periods, h_mean, 1)[0]
        print(f"mean drone height/period:  first {h_mean[0]:.3f}, last {h_mean[-1]:.3f} m, "
              f"offset to h_ref {np.mean(h_mean[-10:] - h_ref) * 1000:+.1f} mm, "
              f"trend {slope * 1000:+.2f} mm/period")


# ================================================================
# 3) PLOTS
# ================================================================
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_time_traces(logs, labels, filename=None, n_cycles=N_CYCLES_SHOWN):
    """Yoyo height, drone height and commanded acceleration, first n_cycles periods."""
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for log, label, color in zip(logs, labels, COLORS):
        t_end = log["t_impacts"][min(n_cycles, len(log["t_impacts"])) - 1]
        shown = log["t"] <= t_end
        t, x = log["t"][shown], log["x"][shown]
        u = (log["u_cmd"] if "u_cmd" in log else log["u"])[shown]
        axs[0].plot(t, yoyo_height(x[:, 0], x[:, 2]), color=color, label=label)
        axs[1].plot(t, x[:, 2], color=color, label=label)
        axs[2].step(t, u, where="post", color=color, label=label)

    axs[0].set_ylabel(r'$z\,[\mathrm{m}]$')
    axs[0].set_title("Yoyo height")
    axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    axs[1].axhline(h_ref, color="black", linestyle=":", alpha=0.6)
    axs[1].set_ylabel(r'$h\,[\mathrm{m}]$')
    axs[1].set_title("Drone height (dotted: h_ref)")
    axs[2].axhline(U_min, color="red", linestyle="--", alpha=0.7)
    axs[2].axhline(U_max, color="red", linestyle="--", alpha=0.7)
    axs[2].set_ylabel(r'$u\,[\mathrm{m/s^2}]$')
    axs[2].set_xlabel("Time [s]")
    axs[2].set_title("Commanded acceleration (dashed: input bounds)")
    for ax in axs:
        ax.grid(True, alpha=0.6)
    if filename is not None:
        plt.savefig(filename, bbox_inches="tight")
    plt.show()


def plot_impacts(logs, labels, filename=None):
    """Angular velocity and drone height at the impacts, mean drone height per period."""
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for log, label, color in zip(logs, labels, COLORS):
        impacts = np.arange(1, len(log["t_impacts"]) + 1)
        axs[0].plot(impacts, log["theta_dot_impacts"], color=color, marker="o",
                    markersize=3, linewidth=1.2, label=label)
        axs[1].plot(impacts, log["h_impacts"], color=color, marker="o",
                    markersize=3, linewidth=1.2, label=label)
        axs[2].plot(impacts[1:], mean_height_per_period(log), color=color, marker="o",
                    markersize=3, linewidth=1.2, label=label)

    axs[0].axhline(theta_dot_ref, color="black", linestyle=":", alpha=0.6)
    axs[0].set_ylabel(r'$\dot{\theta}\,[\mathrm{rad/s}]$')
    axs[0].set_title("Angular velocity before the impact (dotted: target)")
    axs[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    axs[1].axhline(h_ref, color="black", linestyle=":", alpha=0.6)
    axs[1].axhspan(h_ref - h_tolarance, h_ref + h_tolarance, color="grey", alpha=0.12)
    axs[1].set_ylabel(r'$h\,[\mathrm{m}]$')
    axs[1].set_title("Drone height at the impact (dotted: target, band: OCP terminal constraint)")
    axs[2].axhline(h_ref, color="black", linestyle=":", alpha=0.6)
    axs[2].set_ylabel(r'$\bar{h}\,[\mathrm{m}]$')
    axs[2].set_xlabel("Impact")
    axs[2].set_title("Mean drone height over the period")
    for ax in axs:
        ax.grid(True, alpha=0.6)
    if filename is not None:
        plt.savefig(filename, bbox_inches="tight")
    plt.show()


# ================================================================
# 4) SIMULATIONS ON THE NOMINAL PLANT
# ================================================================
if __name__ == "__main__":
    logs, labels = [], []

    # --- 4A: PD (ideal robot) aiming at the OCP target theta_dot_ref ---
    C_PD = Controller_PD(kappa=KAPPA, c1=C1, c2=C2)
    C_PD.summary()

    np.random.seed(SEED)
    logs.append(C_PD.control_loop(CYCLES, x0_val[0:4], saturate=False))
    labels.append("PD")

    # --- 4B: OCP on the same plant ---
    if RUN_OCP:
        from trajectory_optimization.controller_Acados_ShrinkingHorizon import (
            Controller_Acados_ShrinkingHorizon,
        )
        # replan_period=None: only the solve at the impact, i.e.
        # Controller_Acados.solve() once per period (one-shot OCP)
        C_OCP = Controller_Acados_ShrinkingHorizon(x0_val, N, params)
        np.random.seed(SEED)
        logs.append(C_OCP.control_loop(CYCLES, x0_val[0:4], False, plot=False,
                                       replan_period=None))
        labels.append("OCP")

    for log, label in zip(logs, labels):
        constraint_metrics(log, label)

    plot_time_traces(logs, labels, f"{FIG_PREFIX}_time.pdf")
    plot_impacts(logs, labels, f"{FIG_PREFIX}_impacts.pdf")
