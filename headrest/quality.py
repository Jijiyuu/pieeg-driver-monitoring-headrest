"""Per-pin contact quality, electrode selection and the head-on-headrest gate.

The ADS131M08 (Octopus) has no lead-off detection and the IronBCI BLE packet
does not carry the ADS1299 lead-off bits, so contact is inferred from the signal:

  sub-score       evidence                                       physics
  -----------     ---------------------------------------------  ------------------------------------
  line            50 Hz amplitude (before the notch)             mains pickup grows with electrode impedance
  flat            1-30 Hz RMS below the ADC/electrode floor       pin shorted to REF / dead input
  amplitude       1-30 Hz RMS far above EEG                       pin lifting, popping, gross motion
  rail            raw samples near full scale                     floating input, DC offset > range
  spikes          peak-to-peak / RMS                               intermittent contact ("popping")
  loss            fraction of samples delivered                  BLE loss on that board

contact   = product of the contact sub-scores          (is the pin on the scalp?)
usability = contact x EMG sub-score x motion sub-score (can its EEG be trusted now?)

Motion-aware feature weight (problem 1, study S2): after the canceller, the
residual vibration on pin i is roughly ρ_u y_i^2, where y_i is the canceller's
own estimate of the coherent artefact and ρ_u the incoherent fraction (a prior,
5 %, to be measured on the bench). Relative to the EEG power e_i^2 that is
r_i = ρ_u (y_i / e_i)^2, and the feature weight is w_i = 1 / (1 + r_i / r_0),
r_0 = 0.05. Coupling differs a lot between pins (contact pressure), so on a
rough road the index would be carried by the pins that vibrate least.
OFF by default (motion_residual_frac = 0): S2 found that reweighting pins moves
the index by up to ±10 % on its own, because the pins' own index values differ
and the baseline was taken with other weights. It needs per-pin baselines first.

Selection uses hysteresis (on >= select_on, off < select_off) so pins do not
flap in and out of the feature average from one window to the next.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import QualityConfig

STATE_OFF, STATE_POOR, STATE_FAIR, STATE_GOOD = 0, 1, 2, 3
STATE_NAMES = {STATE_OFF: "off", STATE_POOR: "poor", STATE_FAIR: "fair", STATE_GOOD: "good"}


def _ramp_down(x, ok, bad):
    """1 at x <= ok, 0 at x >= bad, linear in between."""
    return np.clip((bad - x) / (bad - ok), 0.0, 1.0)


@dataclass
class QualityReport:
    contact: np.ndarray       # (C,) 0..1
    usability: np.ndarray     # (C,) 0..1
    state: np.ndarray         # (C,) int STATE_*
    selected: np.ndarray      # (C,) bool
    board_contact: np.ndarray  # (B,) fraction of pins with state >= FAIR
    head_present: bool
    n_selected: int
    motion_weight: np.ndarray  # (C,) feature weight from the expected residual vibration
    detail: dict


class QualityMonitor:
    def __init__(self, cfg: QualityConfig, ch_per_board: list[int], full_scale_uv: list[float],
                 hop_s: float = 0.2, tau_s: float = 1.0):
        self.cfg = cfg
        self.ch_per_board = ch_per_board
        self.C = sum(ch_per_board)
        self.board_of = np.repeat(np.arange(len(ch_per_board)), ch_per_board)
        self.fs_uv = np.repeat(np.asarray(full_scale_uv, float), ch_per_board)
        self.alpha = 1.0 - np.exp(-hop_s / tau_s)
        self.contact = np.zeros(self.C)
        self.usab = np.zeros(self.C)
        self.selected = np.zeros(self.C, bool)
        self._present_count = 0
        self.head_present = False
        self.mot_ratio2 = np.zeros(self.C)

    def update(self, eeg_w: np.ndarray, line_w: np.ndarray, emg_w: np.ndarray, raw_w: np.ndarray,
               valid_w: np.ndarray, motion_rms: np.ndarray | None = None,
               clean_rms: np.ndarray | None = None) -> QualityReport:
        """All inputs (n, C) over the analysis window, µV. valid_w bool."""
        c = self.cfg
        vf = valid_w.mean(axis=0)
        with np.errstate(invalid="ignore"):
            rms = np.sqrt(np.nanmean(eeg_w**2, axis=0))
            line_amp = np.sqrt(2.0 * np.nanmean(line_w**2, axis=0))
            emg = np.sqrt(np.nanmean(emg_w**2, axis=0))
            ptp = np.nanmax(eeg_w, axis=0) - np.nanmin(eeg_w, axis=0)
            rail = np.nanmean(np.abs(raw_w) > 0.95 * self.fs_uv, axis=0)
        rms = np.nan_to_num(rms, nan=0.0)
        line_amp = np.nan_to_num(line_amp, nan=1e3)
        emg = np.nan_to_num(emg, nan=0.0)
        rail = np.nan_to_num(rail, nan=1.0)
        s_line = _ramp_down(line_amp, c.line_ok_uv, c.line_bad_uv)
        s_flat = np.clip((rms - c.flat_rms_uv) / c.flat_rms_uv, 0, 1)
        s_amp = _ramp_down(rms, c.max_rms_uv, 2 * c.max_rms_uv)
        s_rail = (rail < c.rail_fraction_bad).astype(float)
        s_spk = _ramp_down(ptp / np.maximum(rms, 1e-6), 10.0, 20.0)
        s_loss = np.clip((vf - 0.8) / 0.2, 0, 1)
        contact_now = s_line * s_flat * s_amp * s_rail * np.maximum(s_spk, 0.3) * s_loss
        s_emg = _ramp_down(emg, c.emg_ok_uv, c.emg_bad_uv)
        if motion_rms is not None:
            s_mot = _ramp_down(motion_rms / np.maximum(rms, 1e-6), 0.5, 3.0)
        else:
            s_mot = np.ones(self.C)
        usab_now = contact_now * (0.3 + 0.7 * s_emg) * (0.5 + 0.5 * s_mot)

        a = self.alpha
        if motion_rms is not None and clean_rms is not None:
            ratio2 = (np.nan_to_num(motion_rms) / np.maximum(np.nan_to_num(clean_rms), 0.5)) ** 2
            self.mot_ratio2 += a * (ratio2 - self.mot_ratio2)
        mw = 1.0 / (1.0 + c.motion_residual_frac * self.mot_ratio2 / c.motion_r0)
        self.contact += a * (contact_now - self.contact)
        self.usab += a * (usab_now - self.usab)
        # a hard failure (floating / railed / flat) is applied immediately, not smoothed
        hard = (s_rail == 0) | (s_flat == 0) | (s_line == 0)
        self.contact[hard] = contact_now[hard]
        self.usab[hard] = 0.0

        state = np.full(self.C, STATE_GOOD)
        state[self.contact < 0.7] = STATE_FAIR
        state[self.contact < 0.4] = STATE_POOR
        state[hard | (self.contact < 0.1)] = STATE_OFF

        on = self.usab >= c.select_on
        off = self.usab < c.select_off
        sel = (self.selected | on) & ~off
        # cap per board (keep the best)
        for b in range(len(self.ch_per_board)):
            idx = np.flatnonzero((self.board_of == b) & sel)
            if len(idx) > c.max_per_board:
                drop = idx[np.argsort(self.usab[idx])[: len(idx) - c.max_per_board]]
                sel[drop] = False
        self.selected = sel

        board_contact = np.array([np.mean(state[self.board_of == b] >= STATE_FAIR)
                                  for b in range(len(self.ch_per_board))])
        present_now = bool(np.any(board_contact >= 0.3))
        # debounce: 3 consecutive windows (0.6 s) to change state
        if present_now != self.head_present:
            self._present_count += 1
            if self._present_count >= 3:
                self.head_present = present_now
                self._present_count = 0
        else:
            self._present_count = 0

        return QualityReport(self.contact.copy(), self.usab.copy(), state, sel.copy(), board_contact,
                             self.head_present, int(sel.sum()), mw,
                             {"rms": rms, "line": line_amp, "emg": emg, "rail": rail, "valid": vf,
                              "s_line": s_line, "s_emg": s_emg, "s_mot": s_mot})
