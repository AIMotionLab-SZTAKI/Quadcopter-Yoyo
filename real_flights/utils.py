import atexit
import array
import time
from crazyradio import Crazyradio

class VerticalTrajectory:
    """
    Smooth vertical trajectory: takeoff → hover → land.

    Takeoff and landing phases use a 5th-order minimum-jerk polynomial so that
    position, velocity, and acceleration are all zero at ground contact and
    continuous across phase boundaries.

    Args:
        duration:         Total trajectory duration [s]. hover_duration is
                          inferred as duration - takeoff_duration - landing_duration.
        takeoff_duration: Time spent climbing from 0 to hover_height [s].
        landing_duration: Time spent descending from hover_height to 0 [s].
        hover_height:     Target hover altitude [m].
        hover_duration:   Override hover time [s]. If provided, duration is ignored.
    """

    def __init__(self, duration, takeoff_duration, landing_duration, hover_height,
                 hover_duration=None):
        if hover_duration is None:
            hover_duration = duration - takeoff_duration - landing_duration
        if hover_duration < 0:
            raise ValueError("hover_duration is negative — check that takeoff + landing <= duration")

        self.duration = duration
        self.takeoff_duration = takeoff_duration
        self.hover_duration = hover_duration
        self.landing_duration = landing_duration
        self.hover_height = hover_height

        self._t1 = takeoff_duration
        self._t2 = takeoff_duration + hover_duration
        self._t3 = takeoff_duration + hover_duration + landing_duration


    # ------------------------------------------------------------------
    @staticmethod
    def _min_jerk(t, T, h0, h1):
        """5th-order minimum-jerk segment from h0 to h1 over duration T."""
        tau = t / T
        tau2 = tau * tau
        tau3 = tau2 * tau
        tau4 = tau3 * tau
        tau5 = tau4 * tau
        dh = h1 - h0
        pos = h0 + dh * (10*tau3 - 15*tau4 + 6*tau5)
        vel = (dh / T) * (30*tau2 - 60*tau3 + 30*tau4)
        acc = (dh / T**2) * (60*tau - 180*tau2 + 120*tau3)
        return pos, vel, acc

    # ------------------------------------------------------------------
    def evaluate(self, t):
        """Return [pos_ref, vel_ref, acc_ref, status] at trajectory time t [s]."""
        t = max(0.0, min(t, self._t3))

        if t <= self._t1:
            pos, vel, acc = self._min_jerk(t, self.takeoff_duration, 0.0, self.hover_height)
        elif t <= self._t2:
            pos, vel, acc = self.hover_height, 0.0, 0.0
        else:
            pos, vel, acc = self._min_jerk(t - self._t2, self.landing_duration,
                                           self.hover_height, 0.0)

        status = 1.0 if t < self._t3 else 0.0
        return [pos, vel, acc, status]

    # ------------------------------------------------------------------
    def plot(self, dt=0.01):
        """Plot position, velocity, and acceleration vs time."""
        import numpy as np
        import matplotlib.pyplot as plt

        times = np.arange(0.0, self._t3 + dt, dt)
        results = np.array([self.evaluate(t) for t in times])

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ["Position [m]", "Velocity [m/s]", "Acceleration [m/s²]"]
        for ax, data, label in zip(axes, results[:, :3].T, labels):
            ax.plot(times, data)
            ax.set_ylabel(label)
            ax.grid(True)

        axes[-1].set_xlabel("Time [s]")
        fig.suptitle("Vertical Trajectory")
        plt.tight_layout()
        plt.show()

class RadioStreamer:
    """
    This class implements streaming control inputs via Crazyradio.
    """

    def __init__(self, devid, channel, data_rate, mode=Crazyradio.MODE_PTX):
        self.radio = Crazyradio(devid=devid)
        self.radio.set_channel(channel)
        self.radio.set_data_rate(data_rate)
        self.radio.set_mode(mode)
        self.radio.set_power(Crazyradio.P_0DBM)
        self.radio.set_arc(0)   # no retries — pure streaming
        self.radio.set_ard_bytes(0)
        atexit.register(self.close)
        self.start_time = time.time()

    def send(self, data):
        self.radio.send_packet(array.array("f", data), wait_for_ack=False)

    def close(self):
        self.radio.close()
