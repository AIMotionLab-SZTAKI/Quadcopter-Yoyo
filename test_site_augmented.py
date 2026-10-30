# ================================================================
# Smoke test of the augmented (drone response + bias) methods,
# same structure as test_site.py.
#   1) DRONE_NEUTRAL: augmented OCP / EKF must reproduce the originals
#   2) DRONE_IDENTIFIED: what the drone model changes
# ================================================================
import os
import sys
import numpy as np

from utils.parameters import *
import trajectory_optimization.controller_Acados as base_mod
import trajectory_optimization.controller_Acados_Augmented as aug_mod
from trajectory_optimization.controller_Acados import Controller_Acados
from trajectory_optimization.controller_Acados_Augmented import (
    Controller_Acados_Augmented, DRONE_NEUTRAL, DRONE_IDENTIFIED)
from state_estimation.kalman_filter import EKF
from state_estimation.kalman_filter_augmented import EKF_Augmented
from identification.dynamics import compute_theta

PLOT = "--plot" in sys.argv

# ================================================================
# 0) CAPTURE THE TRAJECTORIES THE CONTROL LOOPS PLOT
# ================================================================
captured = {}

def capture(name, plot_fn):
    # Always keep the trajectories for the comparison, plot only with --plot
    def f(*args, **kwargs):
        captured[name] = args
        if PLOT:
            plot_fn(*args, **kwargs)
    return f

for mod in (base_mod, aug_mod):
    mod.visualize_results = capture("nominal", mod.visualize_results)
    mod.robust_visualize_results_acados = capture("robust", mod.robust_visualize_results_acados)


def run(controller, *loop_args, seed=0, **loop_kwargs):
    np.random.seed(seed)
    captured.clear()
    try:
        controller.control_loop(*loop_args, **loop_kwargs)
    except Exception as e:
        x = controller.x0_val
        print(f"  FAILED after {len(controller.B)} cycles: {e}  (x0: theta {x[0]:.1f}, "
              f"theta_dot {x[1]:.1f}, h {x[2]:.3f}, h_dot {x[3]:+.3f})")
        controller.E = np.nan
    return captured.get("robust" if len(loop_args) > 2 and loop_args[2] else "nominal")


def report(name, a, b):
    err = np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))
    print(f"  {name:28s} max |diff| = {err:.3e}")
    return err

# ================================================================
# 1) CONTROLLERS: ORIGINAL vs AUGMENTED (NEUTRAL)
# ================================================================
C_Ac = Controller_Acados(x0_val, N, params)
C_Aug0 = Controller_Acados_Augmented(x0_val, N, params, DRONE_NEUTRAL)

print("\n=== 1A nominal control loop (10 cycles), neutral drone ===")
a = run(C_Ac, 10, x0_val)
b = run(C_Aug0, 10, x0_val)
report("states [th, th_dot, h, h_dot]", a[0][:, 0:4], b[0][:, 0:4])
report("control u", a[1], b[1])
report("dt", a[3], b[3])

print("\n=== 1B robust control loop (50 cycles, beta 0.7-0.85), neutral drone ===")
a = run(C_Ac, 50, x0_val[0:4], True, beta, 0.7, 0.85)
b = run(C_Aug0, 50, x0_val[0:4], True, beta, 0.7, 0.85)
report("model states", a[0][:, 0:4], b[0][:, 0:4])
report("simulated states", a[1][:, 0:4], b[1][:, 0:4])
report("control u", a[2], b[2])
print(f"  E original = {C_Ac.E:.4f}, E augmented = {C_Aug0.E:.4f}")

# ================================================================
# 2) CONTROLLERS WITH THE IDENTIFIED DRONE
# ================================================================
C_Aug = Controller_Acados_Augmented(x0_val, N, params, DRONE_IDENTIFIED)

print("\n=== 2A nominal control loop (10 cycles), identified drone model ===")
b = run(C_Aug, 10, x0_val)
print(f"  dt per cycle: {np.round(b[3].flatten(), 4)}")
print(f"  u range: {b[1].min():+.2f} .. {b[1].max():+.2f} m/s^2")

print("\n=== 2B robust loop (20 cycles), plant = identified drone ===")
# Original method: plans with h_ddot = u, the plant is the real drone
C_Aug0.control_loop_reset()
a = run(C_Aug0, 20, x0_val[0:4], True, beta, 0.7, 0.85, drone_sim=DRONE_IDENTIFIED)
E_orig = C_Aug0.E
b = run(C_Aug, 20, x0_val[0:4], True, beta, 0.7, 0.85, drone_sim=DRONE_IDENTIFIED)
print(f"  model-plant mismatch E: plain model {E_orig:.2f}, augmented model {C_Aug.E:.2f}")
for name, res in (("plain", a), ("augmented", b)):
    if res is None:
        continue
    dz = (res[1][:, 2] - L + r0 * res[1][:, 0]) - (res[0][:, 2] - L + r0 * res[0][:, 0])
    print(f"  {name:10s} yoyo height plan vs plant: RMS {np.sqrt(np.mean(dz**2))*1000:.1f} mm, "
          f"max {np.max(np.abs(dz))*1000:.1f} mm, plant |theta_dot| peak in last cycle "
          f"{np.max(np.abs(res[1][-N:, 1])):.1f} rad/s, mean u {np.mean(res[2]):+.2f} m/s^2")

# ================================================================
# 3) EKF: ORIGINAL vs AUGMENTED ON THE OCP FLIGHTS
# ================================================================
def load(flight):
    d = os.path.join("measurements", "real_flights", "ocp", f"#{flight}")
    ld = lambda f: np.loadtxt(os.path.join(d, f), delimiter=",")
    out = {k: ld(f"{k}.csv") for k in ("h_meas", "z_meas", "h_ddot", "times")}
    out["setpoints"] = np.atleast_2d(ld("setpoints.csv"))
    n = min(len(v) for v in out.values())
    return {k: v[:n] for k, v in out.items()}


def run_ekf(f, data, with_sp):
    X = []
    for k in range(len(data["z_meas"])):
        if with_sp:
            sp = data["setpoints"][k]
            X.append(f.step(data["z_meas"][k], data["h_meas"][k], sp[2], sp[0], sp[1]))
        else:
            X.append(f.step(data["z_meas"][k], data["h_meas"][k], data["h_ddot"][k]))
    return np.array(X)


dt_flight = 0.02
for flight in (1, 2):
    data = load(flight)
    x0 = np.array([compute_theta(data["z_meas"][0], L, data["h_meas"][0], r0, alpha),
                   0.0, data["h_meas"][0], 0.0])
    mk = lambda cls, **kw: cls(r0, alpha, m, J, L, dt_flight, beta, x0.copy(), **kw)

    X_base = run_ekf(mk(EKF), data, False)
    X_neu = run_ekf(mk(EKF_Augmented, drone=DRONE_NEUTRAL, q_d=0.0, p_d0=0.0), data, False)
    X_id = run_ekf(mk(EKF_Augmented, drone=DRONE_IDENTIFIED), data, True)

    print(f"\n=== 3 EKF on OCP flight #{flight} ===")
    report("neutral vs original", X_base, X_neu[:, 0:4])
    for name, X in (("original", X_base), ("augmented", X_id)):
        z_pred = X[:, 2] - L + r0 * X[:, 0] + 0.5 * alpha * X[:, 0]**2
        print(f"  {name:10s} z innovation RMS {np.sqrt(np.mean((data['z_meas'] - z_pred)**2))*1000:.1f} mm, "
              f"h RMS {np.sqrt(np.mean((data['h_meas'] - X[:, 2])**2))*1000:.2f} mm")
    print(f"  estimated bias d: start {X_id[0, 4]:+.2f}, mean {X_id[:, 4].mean():+.2f}, "
          f"end {X_id[-1, 4]:+.2f} m/s^2")
