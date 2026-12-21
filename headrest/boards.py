"""Board descriptors: channel count, scale, pin geometry, headrest position."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .protocol import uv_per_count_ads131, uv_per_count_ads1299

# Pin coordinates in mm, from Octopus_16 firmware (COORDS_16_X / COORDS_16_Y).
# Two rings: 8 pins at r = 10.5 mm, 8 pins at r = 5.5 mm; REF and GND near the centre.
OCTO_X = np.array([10.14, 7.43, 2.75, 2.72, -2.72, -2.75, -7.42, -10.14,
                   -10.14, -7.43, -2.75, -2.72, 2.72, 2.75, 7.43, 10.14])
OCTO_Y = np.array([-2.72, -7.43, -4.77, -10.15, -10.14, -4.77, -7.42, -2.73,
                   2.72, 7.43, 4.76, 10.14, 10.15, 4.77, 7.42, 2.71])

# Headrest layout (mm, x to the driver's right, y up), centre board over Oz/POz.
POSITIONS = {
    "left": (-45.0, 0.0, "O1/PO7"),
    "center": (0.0, 10.0, "Oz/POz"),
    "right": (45.0, 0.0, "O2/PO8"),
}
DEFAULT_ORDER = ("center", "left", "right")


@dataclass
class Board:
    board_id: str
    kind: str = "octopus16"          # octopus16 | ironbci16 | sim
    position: str = "center"
    gain: int = 8
    n_ch: int = 16
    address: str | None = None       # BLE address for live mode
    pins_xy: np.ndarray = field(default_factory=lambda: np.c_[OCTO_X, OCTO_Y])

    @property
    def uv_per_count(self) -> float:
        if self.kind == "ironbci16":
            return uv_per_count_ads1299(gain=1)
        return uv_per_count_ads131(self.gain)

    @property
    def has_counter(self) -> bool:
        return self.kind != "ironbci16"

    def pin_positions_headrest(self) -> np.ndarray:
        ox, oy, _ = POSITIONS.get(self.position, (0.0, 0.0, ""))
        return self.pins_xy + np.array([ox, oy])

    def channel_labels(self) -> list[str]:
        return [f"{self.position[0].upper()}{i + 1:02d}" for i in range(self.n_ch)]


def default_boards(n: int = 3, gain: int = 8, kind: str = "octopus16") -> list[Board]:
    if not 1 <= n <= 3:
        raise ValueError("the headrest supports 1 to 3 boards")
    return [Board(board_id=f"B{i}", kind=kind, position=DEFAULT_ORDER[i], gain=gain) for i in range(n)]
