"""
Switching PD controller of Jin & Zacksenhouse, "Robotic Yoyo Playing With
Visual Feedback", IEEE T-RO 20(4), 2004, applied to the nominal drone-yoyo
model of the OCP (same plant, same integrator, same impact law as
Controller_Acados_ShrinkingHorizon.control_loop).

Control law (paper eq. (3)):
    s(t) = 1  if theta < Theta_set and theta_dot < 0     (yoyo unwinding, near the bottom)
           0  else
    h_ddot = kappa * g                             for s = 1  (constant upward push)
    h_ddot = -c1 * h_dot - c2 * (h - h_ref)        for s = 0  (PD back to the origin)

Mapping of the paper's 1-DOF model to this model (alpha ~ 0, so r ~ r0):
    theta_ddot = -gamma (g + h_ddot),  gamma = m r0 / (J + m r0^2)
    e_eq = beta (restitution at the impact)

The desired amplitude Theta* is chosen so that the steady state impact speed
is the OCP target theta_dot_ref (eq. (24)-(25)):
    theta_dot(t_j^-)^2 = 2 (1 + (1 - mu*) kappa) gamma g Theta*
and Theta_set = (1 - mu*) Theta* (eq. (16)), mu* from eq. (11).
"""
import numpy as np
import matplotlib.pyplot as plt

from utils.parameters import *
from utils.support import rk4_step_CasADi

DT_SAMPLE = 0.001   # Controller and plant sampling time [s], as in the shrinking horizon simulation


def fixed_point_mu(kappa, e_eq):
    """Physically relevant fixed point mu* of the return map, eq. (11)."""
    return ((1 + e_eq) * kappa - (1 - e_eq)) ** 2 / (
        ((1 + e_eq) ** 2 * kappa + (1 - e_eq) ** 2) * kappa)


def stability_bound(e_eq):
    """kappa_s of eq. (15): the fixed point is stable for kappa > kappa_s."""
    return (1 - e_eq) * (3 + e_eq ** 2) / (1 + e_eq) ** 3


class Controller_PD:
    def __init__(self, kappa=0.3, c1=10.0, c2=60.0, h_ref=h_ref,
                 theta_dot_target=theta_dot_ref, Theta_star=None,
                 e_eq=beta, J_model=J, alpha_model=alpha):
        """
        Args:
            kappa: Upward acceleration of the push in units of g (paper: kappa)
            c1, c2: PD gains of the return phase (paper Table II: 10, 60)
            h_ref: Origin of the drone (the OCP target height)
            theta_dot_target: Desired angular velocity before the impact; it
                sets Theta* when Theta_star is None
            Theta_star: Desired amplitude [rad]; overrides theta_dot_target
            e_eq: Restitution used for the design (beta, or beta_avg)
            J_model, alpha_model: Model parameters of the design
        """
        self.kappa = kappa
        self.c1 = c1
        self.c2 = c2
        self.h_ref = h_ref
        self.e_eq = e_eq

        r_model = r0 + alpha_model * 0.0
        self.gamma = m * r_model / (J_model + m * r_model ** 2)
        self.kappa_s = stability_bound(e_eq)
        self.mu_star = fixed_point_mu(kappa, e_eq)

        if Theta_star is None:
            Theta_star = theta_dot_target ** 2 / (
                2 * (1 + (1 - self.mu_star) * kappa) * self.gamma * g)
        self.Theta_star = Theta_star
        self.Theta_set = (1 - self.mu_star) * Theta_star

        # Predicted steady state at the impact (Appendix I, eq. (24)-(26))
        phi = (-np.sqrt(self.mu_star) + np.sqrt(1 + (1 - self.mu_star) * kappa)) / (1 + kappa)
        self.theta_dot_impact = -np.sqrt(2 * (1 + (1 - self.mu_star) * kappa) * self.gamma * g * Theta_star)
        self.h_rise = kappa * phi ** 2 * Theta_star / self.gamma
        self.h_dot_impact = kappa * g * phi * np.sqrt(2 * Theta_star / (self.gamma * g))

    def summary(self, theta_max=theta_max):
        print("\n--- PD (switching) controller design ---")
        print(f"kappa = {self.kappa:.3f}  (stable for kappa > {self.kappa_s:.3f}, "
              f"kappa*g = {self.kappa * g:.2f} m/s^2, U_max = {U_max})")
        print(f"c1 = {self.c1}, c2 = {self.c2}, h_ref = {self.h_ref} m")
        print(f"mu* = {self.mu_star:.3f}, Theta* = {self.Theta_star:.2f} rad "
              f"(theta_max = {theta_max:.2f}), Theta_set = {self.Theta_set:.2f} rad")
        print(f"predicted at the impact: theta_dot = {self.theta_dot_impact:.1f} rad/s, "
              f"h - h_ref = {self.h_rise * 1000:.0f} mm, h_dot = {self.h_dot_impact:.2f} m/s")
        print(f"first PD command after the impact: "
              f"{-self.c1 * self.h_dot_impact - self.c2 * self.h_rise:.1f} m/s^2 (U_min = {U_min:.2f})")

    def switch(self, x):
        """Switching signal s(t) of eq. (3a)."""
        return 1 if (x[0] < self.Theta_set and x[1] < 0) else 0

    def control(self, x):
        """Reference acceleration of eq. (3b), unsaturated."""
        if self.switch(x):
            return self.kappa * g
        return -self.c1 * x[3] - self.c2 * (x[2] - self.h_ref)

    def control_loop(
        self,
        cycle_times,
        x0,
        robust: bool = False,
        beta_avg: float = None,
        beta_min: float = None,
        beta_max: float = None,
        saturate: bool = False,
        max_cycle_time: float = 3.0,
    ):
        """
        Closed-loop simulation, same plant and impact handling as
        Controller_Acados_ShrinkingHorizon.control_loop: RK4 on a DT_SAMPLE
        grid, impact when theta reaches 0 while unwinding, then
        theta_dot -> -beta_real * theta_dot. The controller sees the true
        state (nominal: no estimator, no delay, like the paper's Section III).
        The random draws are made in the same order as in the OCP loop, so
        with the same seed both controllers fly the same plant.

        Args:
            saturate: Clip the commanded acceleration to [U_min, U_max]
                (what the drone can do); False is the ideal robot of the paper

        Returns:
            log dict with the keys of the shrinking horizon log
        """
        J_sim, alpha_sim = J, alpha
        if robust:
            J_sim = np.random.uniform(J_mean - J_e, J_mean + J_e)
            alpha_sim = np.random.uniform(alpha_mean - alpha_e, alpha_mean + alpha_e)

        max_steps = int(round(max_cycle_time / DT_SAMPLE))
        x = np.array(x0[:4], dtype=float)
        t = 0.0

        log = {
            "t": [], "x": [], "x_plan": [], "u": [], "u_cmd": [], "s": [],
            "t_impacts": [], "theta_dot_impacts": [], "h_impacts": [], "h_dot_impacts": [],
            "T_planned": [], "T_real": [],
            "t_replans": [], "solve_times": [], "failed_replans": 0,
            "impact_failure": None,
            "replan_period": None, "robust": False, "saturate": saturate,
        }

        for cycle in range(cycle_times):
            beta_real = np.random.uniform(beta_min, beta_max) if robust else beta

            impact = False
            for k_cycle in range(max_steps):
                u_cmd = self.control(x)
                u = float(np.clip(u_cmd, U_min, U_max)) if saturate else u_cmd

                log["t"].append(t)
                log["x"].append(x.copy())
                log["x_plan"].append([np.nan, np.nan, np.nan])
                log["u"].append(u)
                log["u_cmd"].append(u_cmd)
                log["s"].append(self.switch(x))

                x_next, _ = rk4_step_CasADi(x, u, DT_SAMPLE, J_sim, alpha_sim)
                x = np.array(x_next).flatten()
                t += DT_SAMPLE

                if x[0] <= 0 and x[1] < 0:
                    impact = True
                    break

            if not impact:
                print(f"PD: no impact in cycle {cycle} for {max_cycle_time} s, stopping the simulation.")
                break

            log["t_impacts"].append(t)
            log["theta_dot_impacts"].append(x[1])
            log["h_impacts"].append(x[2])
            log["h_dot_impacts"].append(x[3])
            log["T_real"].append((k_cycle + 1) * DT_SAMPLE)
            log["solve_times"].append(0.0)
            x[1] = -beta_real * x[1]

        for key in ("t", "x", "x_plan", "u", "u_cmd", "s", "t_impacts", "theta_dot_impacts",
                    "h_impacts", "h_dot_impacts", "T_planned", "T_real", "t_replans", "solve_times"):
            log[key] = np.array(log[key])
        return log
