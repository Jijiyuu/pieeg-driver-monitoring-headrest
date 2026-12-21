"""Pin-level EEG + artefact generator for 1-3 headrest boards.

Signal model per pin i on board b (µV):
  v_i = A_i * [ Σ_k a_k(t) w_ik s_bk(t) + 0.3 pink_i(t) ]       EEG (bands k: δ θ α β, 1/f)
        + EMG_b(t) + blink(t)                                     physiological artefacts
        + m_i(t)                                                  motion (road vibration) artefact
        + L_i sin(2π 50 t + φ_i) + n_i(t) + DC_i(t)               electrode / environment

  A_i = Zin / (Zin + Z_i)   divider between electrode impedance Z_i and ADC input
        impedance (ADS131M08: 330 kΩ at gain <= 4, >= 1 MΩ at gain >= 8; we use 1.2 MΩ)
  L_i = 0.6 µV x Z_i / 100 kΩ   mains pickup grows with impedance (assumption)
  s_bk = ρ g_k + sqrt(1-ρ²) l_bk  sources shared across boards (ρ = 0.6) + board-local

State effects on band POWER (x = latent drowsiness; PROVISIONAL, see S5):
  θ: 1 + 0.9 x e,  α: 1 + (0.5 x - 0.3 x²) e,  β: 1 - 0.25 x e,  δ: 1 + 0.5 x e   (e = effect_scale)
  eyes closed: α x alpha_reactivity;  microsleep: θ x3, δ x3, α x0.5, β x0.7

Motion artefact (problem 1):
  m_i(t) = (1 + 0.2 sin(2π t / T_i + φ_i)) c_i · (h_i * g * a)(t)   coherent with the IMU
           + β_nl c_iz (h_i * g * a_z)^2                              weak nonlinearity
           + u_i(t)                                                   incoherent part (fraction ρ_u of power)
  g: electrode transfer, first-order high-pass at f_e = 15 Hz (ASSUMPTION). The
     transfer from headrest acceleration to electrode voltage has not been
     measured. Without the tilt the artefact is theta/alpha-heavy (body
     resonances at 4.5 and 12 Hz) and could lower (θ+α)/β by 40 % at most, and
     only when it swamped the EEG 20:1; the prototype saw a 43 % drop, which
     needs a flatter 2-20 Hz artefact. f_e = 15 Hz makes the artefact roughly flat
     over 2-20 Hz, as the prototype report describes it. Measure the real
     transfer and coherence on the bench (BENCH_GUIDE.md, section 6).
  h_i: first-order lag, τ_i in 2-8 ms (contact mechanics); c_i ~ N(0, σ_c) µV per m/s².
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..boards import Board
from .driver import DriverParams

PINK_B = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
PINK_A = [1, -2.494956002, 2.017265875, -0.522189400]
BANDS = ("delta", "theta", "alpha", "beta", "pink")


@dataclass
class ContactProfile:
    z_median_ohm: float = 400e3
    z_sigma_log: float = 0.5
    bad_fraction: float = 0.10      # pins with poor contact (Z x 10)
    dead_fraction: float = 0.03     # pins not touching (floating)
    zin_gain4: float = 330e3
    zin_gain8: float = 1.2e6


@dataclass
class MotionProfile:
    coupling_uv_per_ms2: float = 9.7   # σ_c, calibrated in S2 so that "typical" road reproduces the 43 % index drop
    electrode_hp_hz: float = 15.0      # f_e, electrode transfer tilt (assumption, see module docstring)
    incoherent_frac: float = 0.05      # ρ_u: artefact power not predictable from the IMU
    nonlinear: float = 0.05
    gain_mod: float = 0.2


class _Bank:
    """Unit-variance band-limited noise sources with streaming state."""

    def __init__(self, sos, n_streams, rng):
        self.sos = sos
        self.zi = np.zeros((sos.shape[0], 2, n_streams))
        self.rng = rng
        w = np.random.default_rng(7).standard_normal(30000)
        self.k = 1.0 / np.std(signal.sosfilt(sos, w)[5000:])

    def gen(self, n):
        y, self.zi = signal.sosfilt(self.sos, self.rng.standard_normal((n, self.zi.shape[2])), axis=0, zi=self.zi)
        return y * self.k


class _Pink:
    def __init__(self, n_streams, rng):
        self.zi = np.zeros((3, n_streams))
        self.rng = rng
        w = np.random.default_rng(8).standard_normal(60000)
        self.k = 1.0 / np.std(signal.lfilter(PINK_B, PINK_A, w)[10000:])

    def gen(self, n):
        y, self.zi = signal.lfilter(PINK_B, PINK_A, self.rng.standard_normal((n, self.zi.shape[1])), axis=0, zi=self.zi)
        return y * self.k


class HeadrestEEG:
    def __init__(self, boards: list[Board], driver: DriverParams, fs: float = 250.0, seed: int = 0,
                 contact: ContactProfile | None = None, motion: MotionProfile | None = None,
                 montage: str = "headrest", mains_hz: float = 50.0):
        self.boards = boards
        self.B = len(boards)
        self.C = sum(b.n_ch for b in boards)
        self.board_of = np.repeat(np.arange(self.B), [b.n_ch for b in boards])
        self.fs = fs
        self.p = driver
        self.rng = np.random.default_rng(seed)
        self.contact = contact or ContactProfile()
        self.motion = motion or MotionProfile()
        self.montage = montage
        self.mains = mains_hz
        self.t = 0.0
        rng = self.rng
        C = self.C
        # --- electrodes
        z = self.contact.z_median_ohm * np.exp(rng.normal(0, self.contact.z_sigma_log, C))
        bad = rng.random(C) < self.contact.bad_fraction
        dead = rng.random(C) < self.contact.dead_fraction
        z[bad] *= 10.0
        z[dead] = 50e6
        self.Z = z
        self.dead = dead
        zin = np.array([self.contact.zin_gain8 if b.gain >= 8 else self.contact.zin_gain4 for b in boards])[self.board_of]
        self.A = zin / (zin + z)
        self.line_amp = 0.6 * z / 100e3
        self.line_ph = rng.normal(0, 0.2, C)
        self.noise_rms = 0.3 + 0.4 * z / 1e6
        self.dc = rng.normal(0, 8000.0, C)
        self.full_scale_uv = np.array([1.2 / b.gain * 1e6 if b.kind != "ironbci16" else 4.5e6 for b in boards])[self.board_of]
        # --- sources
        f_lo = max(driver.iaf - 1.0, 6.0)
        sos = {
            "delta": signal.butter(2, [1.0, 4.0], btype="bandpass", fs=fs, output="sos"),
            "theta": signal.butter(2, [4.0, 7.5], btype="bandpass", fs=fs, output="sos"),
            "alpha": signal.butter(2, [f_lo, driver.iaf + 1.0], btype="bandpass", fs=fs, output="sos"),
            "beta": signal.butter(2, [14.0, 28.0], btype="bandpass", fs=fs, output="sos"),
        }
        self.glob = {k: _Bank(s, 1, rng) for k, s in sos.items()}
        self.loc = {k: _Bank(s, self.B, rng) for k, s in sos.items()}
        self.glob["pink"] = _Pink(1, rng)
        self.loc["pink"] = _Pink(self.B, rng)
        self.pin_pink = _Pink(C, rng)
        self.rho = 0.6
        self.w = {k: 1.0 + 0.15 * rng.standard_normal(C) for k in BANDS}
        self.board_gain = np.asarray(driver.board_gain[: self.B])[self.board_of]
        # --- EMG
        self.emg_src = _Bank(signal.butter(4, [20.0, 110.0], btype="bandpass", fs=fs, output="sos"), self.B, rng)
        self.emg_env = np.zeros(self.B)
        self.emg_bursts: list[list[float]] = [[] for _ in range(self.B)]  # per board: [t_end, amp]
        # --- motion coupling
        sc = self.motion.coupling_uv_per_ms2
        self.c = rng.normal(0, sc, (C, 3))
        self.lag_tau = rng.choice([0.002, 0.004, 0.006, 0.008], C)
        self.lag_groups = np.unique(self.lag_tau)
        self.lag_zi = {tau: np.zeros((1, 3)) for tau in self.lag_groups}
        fe = self.motion.electrode_hp_hz
        self.elec_ba = signal.bilinear([1.0, 0.0], [1.0, 2 * np.pi * fe], fs) if fe and fe > 0 else None
        self.elec_zi = np.zeros((1, 3))
        self.mod_T = rng.uniform(10.0, 40.0, C)
        self.mod_ph = rng.uniform(0, 2 * np.pi, C)
        self.inc_src = _Bank(signal.butter(2, [2.0, 20.0], btype="bandpass", fs=fs, output="sos"), C, rng)
        self._pc = None   # running coherent / incoherent artefact power per pin
        self._pu = None
        self.inc_zi = np.zeros((1, C))
        # --- contact transitions
        self.was_on = np.ones(C, bool)
        self.trans = np.zeros(C)

    # power gains
    def _gains(self, x, eyes, ms):
        e = self.p.effect_scale
        g = {
            "delta": 1 + 0.5 * x * e,
            "theta": 1 + 0.9 * x * e,
            "alpha": 1 + (0.5 * x - 0.3 * x**2) * e,
            "beta": 1 - 0.25 * x * e,
            "pink": np.ones_like(x),
        }
        g["alpha"] = np.where(eyes, g["alpha"] * self.p.alpha_reactivity, g["alpha"])
        g["theta"] = np.where(ms, g["theta"] * 3.0, g["theta"])
        g["delta"] = np.where(ms, g["delta"] * 3.0, g["delta"])
        g["alpha"] = np.where(ms, g["alpha"] * 0.5 / np.where(eyes, self.p.alpha_reactivity, 1.0), g["alpha"])
        g["beta"] = np.where(ms, g["beta"] * 0.7, g["beta"])
        return g

    def generate(self, n: int, st: dict, accel: np.ndarray):
        """st: per-sample arrays x, eyes_closed, microsleep, clench, blink, head_on (bool),
        board_off (n, B) bool for partial contact. accel: (n, 3) m/s^2 at the headrest.

        Returns raw counts per board (list of (n,16) int), clean EEG (n, C) µV, artefact (n, C) µV.
        """
        p, rng, C, B = self.p, self.rng, self.C, self.B
        t = self.t + np.arange(n) / self.fs
        self.t += n / self.fs
        x = st["x"]
        g = self._gains(x, st["eyes_closed"], st["microsleep"])
        amp0 = {"delta": p.delta0, "theta": p.theta0, "alpha": p.alpha0, "beta": p.beta0, "pink": p.pink0}
        eeg = np.zeros((n, C))
        for k in BANDS:
            src = self.rho * self.glob[k].gen(n) + np.sqrt(1 - self.rho**2) * self.loc[k].gen(n)  # (n, B)
            a = amp0[k] * np.sqrt(g[k])  # (n,)
            eeg += (a[:, None] * src[:, self.board_of]) * self.w[k][None, :]
        eeg += 0.3 * p.pink0 * self.pin_pink.gen(n)
        eeg *= self.board_gain[None, :]

        on = np.repeat(st["head_on"][:, None], C, axis=1)
        if "board_off" in st:
            on &= ~st["board_off"][:, self.board_of]
        on &= ~self.dead[None, :]
        A = np.where(on, self.A[None, :], 0.02)
        clean = eeg * A

        # EMG: spontaneous neck bursts + clench
        art = np.zeros((n, C))
        emg = self.emg_src.gen(n)  # (n, B)
        env = np.full((n, B), 0.3)
        for b in range(B):
            if rng.random() < (3.0 / 60.0) * n / self.fs:
                self.emg_bursts[b].append([self.t + rng.uniform(0.3, 1.5), p.neck_emg_uv * rng.uniform(0.5, 2.0)])
            self.emg_bursts[b] = [bb for bb in self.emg_bursts[b] if bb[0] > t[0]]
            for t_end, amp in self.emg_bursts[b]:
                env[:, b] += amp * (t < t_end)
        clench_amp = 25.0
        env += clench_amp * st["clench"][:, None]
        art += (emg * env)[:, self.board_of] * np.where(on, 1.0, 0.0)
        # blink
        blink_amp = 150.0 if self.montage == "forehead" else 1.0
        if st["blink"].any():
            art += blink_amp * st["blink"][:, None] * np.sin(np.pi * ((t * 1e3) % 300) / 300)[:, None]

        # motion artefact
        m = np.zeros((n, C))
        if np.any(accel):
            if self.elec_ba is not None:
                accel, self.elec_zi = signal.lfilter(*self.elec_ba, accel, axis=0, zi=self.elec_zi)
            for tau in self.lag_groups:
                aa = np.exp(-1.0 / (self.fs * tau))
                y, self.lag_zi[tau] = signal.lfilter([1 - aa], [1, -aa], accel, axis=0, zi=self.lag_zi[tau])
                cols = self.lag_tau == tau
                mod = 1 + self.motion.gain_mod * np.sin(2 * np.pi * t[:, None] / self.mod_T[cols][None, :] + self.mod_ph[cols][None, :])
                coh = (y @ self.c[cols].T) * mod
                nl = self.motion.nonlinear * self.c[cols][:, 2][None, :] * (y[:, 2:3] ** 2 - np.mean(y[:, 2] ** 2))
                m[:, cols] = coh + nl
            rho = self.motion.incoherent_frac
            if rho > 0:
                # incoherent part: same spectral shape as the coherent part, power = ρ/(1-ρ) of it
                u = self.inc_src.gen(n)
                if self.elec_ba is not None:
                    u, self.inc_zi = signal.lfilter(*self.elec_ba, u, axis=0, zi=self.inc_zi)
                pc, pu = np.mean(m**2, axis=0), np.mean(u**2, axis=0)
                k = 0.1 if self._pc is not None else 1.0
                self._pc = pc if self._pc is None else self._pc + k * (pc - self._pc)
                self._pu = pu if self._pu is None else self._pu + k * (pu - self._pu)
                m += u * np.sqrt(rho / max(1 - rho, 1e-6) * self._pc / np.maximum(self._pu, 1e-12))[None, :]
            m *= on
        art += m

        # electrode / environment
        line = np.where(on, self.line_amp[None, :], 300.0) \
            * np.sin(2 * np.pi * self.mains * t[:, None] + self.line_ph[None, :])
        noise = self.noise_rms[None, :] * rng.standard_normal((n, C)) * np.where(on, 1.0, 30.0)
        # DC: random walk; faster when floating; contact transitions add a step
        on_now = on[-1]
        changed = on_now != self.was_on
        self.trans[changed] += rng.normal(0, 4000.0, changed.sum())
        self.was_on = on_now.copy()
        tr = self.trans[None, :] * np.exp(-np.arange(1, n + 1)[:, None] / (0.5 * self.fs))
        self.trans *= np.exp(-n / (0.5 * self.fs))
        # random-walk diffusion (µV/sqrt(s)): its PSD D^2/(2 pi^2 f^2) must stay well below EEG
        # in band (5 µV/sqrt(s) -> 0.035 µV^2/Hz at 6 Hz); floating pins wander fast
        step = np.where(on, 5.0, 3000.0) * np.sqrt(1.0 / self.fs)
        drift = np.cumsum(step * rng.standard_normal((n, C)), axis=0)
        dc = self.dc[None, :] + drift
        self.dc = dc[-1]
        total = clean + art + line + noise + dc + tr
        raws = []
        for b, bd in enumerate(self.boards):
            cols = self.board_of == b
            raw = np.round(total[:, cols] / bd.uv_per_count)
            raws.append(np.clip(raw, -0x7FFFFF, 0x7FFFFF).astype(np.int32))
        return raws, clean, art
