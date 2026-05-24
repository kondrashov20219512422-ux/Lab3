import matplotlib
matplotlib.use("TkAgg")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def gaussian_pulse(x, mean, sigma):
    return np.exp(-(x - mean) ** 2 / (2 * sigma ** 2))


class FDTD1D_Maxwell:
    """
    1D FDTD (Yee)
    """

    def __init__(self, x_dim, time_tot, c, dx, S,
                 eps=1.0, mu=1.0):

        self.x_dim = x_dim
        self.time_tot = time_tot
        self.c = c
        self.dx = dx
        self.S = S
        self.dt = S * dx / c

        # --- тепер eps — СКАЛЯР ---
        self.eps = eps
        self.mu = mu

        # зонди
        self.probe_ref = 60
        self.probe_trn = 170

        self.signal_ref = np.zeros(time_tot)
        self.signal_trn = np.zeros(time_tot)

        # поля
        self.E = np.zeros(x_dim)
        self.E_old = np.zeros(x_dim)

        self.J = np.zeros(x_dim)
        self.J_old = np.zeros(x_dim)

        self.H = np.zeros(x_dim - 1)

        self.t_step = 0

        self.source_pos = x_dim // 2
        self.sigma_0 = 5

        # --- шар ---
        self.layer_start = 110
        self.layer_end = 140
        self.eps_r = 1.0

        # --- параметри Лоренца ---
        self.eps_inf = 2.0
        self.eps_s = 5.0

        self.omega0 = 2 * np.pi * 0.08
        self.delta = 0.08 * self.omega0

        self.delta_eps = self.eps_s - self.eps_inf

        # --- коефіцієнти ADE ---
        self.alpha = (
                2 - (self.omega0 * self.dt) ** 2
        ) / (1 + self.delta * self.dt)

        self.ksi = (
                self.delta * self.dt - 1
        ) / (1 + self.delta * self.dt)

        self.gamma = (
                self.delta_eps
                * self.omega0 ** 2
                * self.dt
        ) / (1 + self.delta * self.dt)

        denominator = (
                2 * self.eps_inf
                + self.gamma * self.dt
        )

        self.C1 = (
                2 * self.eps_inf
        ) / denominator

        self.C2 = (
                2 * self.dt
        ) / denominator

        self.C3 = (
                self.dt
        ) / denominator

        # --- маска шару---
        self.mask = np.zeros(x_dim, dtype=bool)
        self.mask[self.layer_start:self.layer_end] = True
        self.mask_mid = self.mask[1:-1]

        # --- джерело ---
        self.iL = 50

        self.t0 = 40
        self.tw = 12

        # --- probes ---
        self.probe_ref = 30
        self.probe_trn = 170

        self.signal_ref = np.zeros(time_tot)
        self.signal_trn = np.zeros(time_tot)

    def gaussian(self, t):

        return np.exp(
            -((t - self.t0) / self.tw) ** 2
        )

    # -------------------------------------------------

    def update_H(self):

        self.H += (
                self.dt
                / (self.mu * self.dx)
        ) * (
                self.E[1:] - self.E[:-1]
        )

    # -------------------------------------------------

    def update_E(self):

        curl = (
                self.H[1:] - self.H[:-1]
        ) / self.dx

        E_mid = self.E[1:-1]
        J_mid = self.J[1:-1]

        E_old_mid = self.E_old[1:-1]
        J_old_mid = self.J_old[1:-1]

        # --- вакуум ---
        E_mid[~self.mask_mid] += (
                self.dt
                * curl[~self.mask_mid]
                / self.eps
        )

        # --- Лоренц ---
        E_prev = E_mid.copy()
        J_prev = J_mid.copy()

        E_mid[self.mask_mid] += (
                self.dt
                * (
                        curl[self.mask_mid]
                        - J_prev[self.mask_mid]
                )
                / self.eps_inf
        )

        J_mid[self.mask_mid] = (
                self.alpha * J_prev[self.mask_mid]
                + self.ksi * J_old_mid[self.mask_mid]
                + self.gamma * (
                        E_mid[self.mask_mid]
                        - E_old_mid[self.mask_mid]
                )
        )

    # -------------------------------------------------

    def apply_source(self):

        pulse = self.gaussian(self.t_step)

        self.E[self.iL] += pulse

    # -------------------------------------------------

    def apply_BC(self):

        self.E[0] = self.E[1]
        self.E[-1] = self.E[-2]

    # -------------------------------------------------

    def record(self):

        if self.t_step < self.time_tot:

            self.signal_ref[self.t_step] = (
                self.E[self.probe_ref]
            )

            self.signal_trn[self.t_step] = (
                self.E[self.probe_trn]
            )

    # -------------------------------------------------

    def step(self):

        self.E_old[:] = self.E[:]
        self.J_old[:] = self.J[:]

        self.update_H()

        self.update_E()

        self.apply_source()

        self.apply_BC()

        self.record()

        self.t_step += 1

    # -------------------------------------------------

    def animate(self):

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.axvspan(
            self.layer_start,
            self.layer_end,
            color='gray',
            alpha=0.3,
            label='Lorentz layer'
        )

        ax.set_xlim(0, self.x_dim)
        ax.set_ylim(-1.5, 1.5)

        ax.set_title("1D FDTD Lorentz ADE")

        x = np.arange(self.x_dim)

        lineE, = ax.plot(
            x,
            self.E,
            lw=2,
            color='blue',
            label='E'
        )

        ax.legend()

        def update(frame):

            # кілька кроків за кадр
            for _ in range(5):
                self.step()

            lineE.set_ydata(self.E)

            return lineE,

        self.anim = animation.FuncAnimation(
            fig,
            update,
            frames=self.time_tot,
            interval=20,
            blit=False,
            repeat=False
        )

        plt.show()

    # -------------------------------------------------

    def epsilon(self, omega):

        return (
                self.eps_inf
                + (
                        self.delta_eps
                        * self.omega0 ** 2
                ) / (
                        self.omega0 ** 2
                        - omega ** 2
                        + 2j * self.delta * omega
                )
        )

    # -------------------------------------------------

    def spectrum(self):

        ref_spectrum = np.fft.fft(
            self.signal_ref
        )

        trn_spectrum = np.fft.fft(
            self.signal_trn
        )

        freq = np.fft.fftfreq(
            len(ref_spectrum),
            d=self.dt
        )

        pos = freq > 0

        omega = 2 * np.pi * freq[pos]

        eps_complex = self.epsilon(omega)

        plt.figure(figsize=(10, 5))

        plt.plot(
            omega,
            np.abs(ref_spectrum[pos]),
            label="Reflected spectrum"
        )

        plt.plot(
            omega,
            np.abs(trn_spectrum[pos]),
            label="Transmitted spectrum"
        )

        plt.plot(
            omega,
            eps_complex.real,
            '--',
            label="Re(epsilon)"
        )

        plt.plot(
            omega,
            eps_complex.imag,
            '--',
            label="Im(epsilon)"
        )

        plt.xlabel("omega")
        plt.ylabel("Amplitude")

        plt.title("Lorentz Spectrum")

        plt.grid()
        plt.legend()

        plt.show()


# -------------------------------------------------
# запуск
# -------------------------------------------------

sim = FDTD1D_Maxwell(
    x_dim=200,
    time_tot=600,
    c=1.0,
    dx=1.0,
    S=0.95
)

# СПОЧАТКУ анімація
sim.animate()

# ПІСЛЯ закриття анімації:
sim.spectrum()