"""Driver-state CAN message for driver-assistance systems.

Message DMS_HeadrestState, ID 0x3A0, 8 bytes, 10 Hz, Intel byte order:

  byte 0      state           0 init/baseline, 1 alert, 2 mild, 3 drowsy, 4 microsleep,
                              5 no contact (head off), 6 uncertain, 7 fault
  byte 1      bits 0-1 alert_level (0..3), bits 2-4 adas_flags, bits 5-6 fit_to_drive
              (0 unknown, 1 go, 2 caution, 3 no-go), bit 7 eeg_valid
  byte 2      drowsiness      0..250 = 0..1.00 (0.004 / bit), 255 = not available
  byte 3      confidence      0..250 = 0..1.00, 255 = n/a
  byte 4      attention       0..250 = 0..1.00, 255 = n/a
  byte 5      bits 0-3 source mask (EEG, camera rPPG, camera eyelid, vehicle),
              bits 4-5 driver_id_match (0 unknown, 1 match, 2 mismatch), bits 6-7 reserved
  byte 6      bits 0-3 rolling counter (0..15), bits 4-7 microsleep count (saturating 15)
  byte 7      CRC-8 SAE J1850 (poly 0x1D, init 0xFF, xor-out 0xFF) over bytes 0-6 and the
              message ID low byte (data ID), AUTOSAR E2E profile-1 style

The receiver must check counter continuity and CRC, and treat a timeout
(> 3 periods) as "headrest unavailable". The signal is advisory driver-state
information; it carries no safety integrity claim.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

STATE_CODES = {"BASELINE": 0, "ALERT": 1, "MILD": 2, "DROWSY": 3, "MICROSLEEP": 4,
               "NO_CONTACT": 5, "UNCERTAIN": 6, "FAULT": 7}
STATE_FROM_CODE = {v: k for k, v in STATE_CODES.items()}
FTD_CODES = {"UNKNOWN": 0, "GO": 1, "CAUTION": 2, "NO-GO": 3}
SRC_EEG, SRC_RPPG, SRC_EYELID, SRC_VEHICLE = 1, 2, 4, 8


def crc8_j1850(data: bytes) -> int:
    crc = 0xFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1D) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc ^ 0xFF


def _u8(x: float | None) -> int:
    if x is None or x != x:  # NaN
        return 255
    return int(round(min(max(x, 0.0), 1.0) * 250))


@dataclass
class DriverStateMsg:
    state: str
    level: int
    adas_flags: int
    fit_to_drive: str
    eeg_valid: bool
    drowsiness: float | None
    confidence: float | None
    attention: float | None
    sources: int
    id_match: int
    counter: int
    microsleeps: int


def encode(msg: DriverStateMsg, msg_id: int = 0x3A0) -> bytes:
    b = bytearray(8)
    b[0] = STATE_CODES.get(msg.state, 7)
    b[1] = (msg.level & 3) | ((msg.adas_flags & 7) << 2) | ((FTD_CODES.get(msg.fit_to_drive, 0) & 3) << 5) \
        | (0x80 if msg.eeg_valid else 0)
    b[2] = _u8(msg.drowsiness)
    b[3] = _u8(msg.confidence)
    b[4] = _u8(msg.attention)
    b[5] = (msg.sources & 0xF) | ((msg.id_match & 3) << 4)
    b[6] = (msg.counter & 0xF) | (min(msg.microsleeps, 15) << 4)
    b[7] = crc8_j1850(bytes(b[:7]) + bytes([msg_id & 0xFF]))
    return bytes(b)


def decode(data: bytes, msg_id: int = 0x3A0) -> DriverStateMsg:
    if len(data) != 8:
        raise ValueError("DMS_HeadrestState is 8 bytes")
    if crc8_j1850(bytes(data[:7]) + bytes([msg_id & 0xFF])) != data[7]:
        raise ValueError("CRC mismatch")
    inv = {v: k for k, v in FTD_CODES.items()}

    def f(v):
        return None if v == 255 else v / 250.0
    return DriverStateMsg(STATE_FROM_CODE.get(data[0], "FAULT"), data[1] & 3, (data[1] >> 2) & 7,
                          inv[(data[1] >> 5) & 3], bool(data[1] & 0x80), f(data[2]), f(data[3]), f(data[4]),
                          data[5] & 0xF, (data[5] >> 4) & 3, data[6] & 0xF, data[6] >> 4)


class CanPublisher:
    """Sends on SocketCAN when available (python-can + vcan0/can0), else keeps a candump-style log."""

    def __init__(self, msg_id: int = 0x3A0, channel: str = "vcan0", interface: str = "socketcan",
                 enable_bus: bool = True):
        self.msg_id = msg_id
        self.counter = 0
        self.bus = None
        self.log: list[str] = []
        if enable_bus:
            try:
                import can  # noqa: F401
                self.bus = can.interface.Bus(channel=channel, interface=interface)
            except Exception:
                self.bus = None

    def publish(self, msg: DriverStateMsg) -> bytes:
        msg.counter = self.counter
        data = encode(msg, self.msg_id)
        self.counter = (self.counter + 1) & 0xF
        line = f"({time.time():.6f}) headrest {self.msg_id:03X}#{data.hex().upper()}"
        self.log.append(line)
        if len(self.log) > 2000:
            del self.log[:1000]
        if self.bus is not None:
            try:
                import can
                self.bus.send(can.Message(arbitration_id=self.msg_id, data=data, is_extended_id=False))
            except Exception:
                pass
        return data


DBC = """VERSION "1.0"

NS_ :

BS_:

BU_: HEADREST ADAS

BO_ 928 DMS_HeadrestState: 8 HEADREST
 SG_ State : 0|8@1+ (1,0) [0|7] "" ADAS
 SG_ AlertLevel : 8|2@1+ (1,0) [0|3] "" ADAS
 SG_ AdasFlags : 10|3@1+ (1,0) [0|7] "" ADAS
 SG_ FitToDrive : 13|2@1+ (1,0) [0|3] "" ADAS
 SG_ EegValid : 15|1@1+ (1,0) [0|1] "" ADAS
 SG_ Drowsiness : 16|8@1+ (0.004,0) [0|1] "" ADAS
 SG_ Confidence : 24|8@1+ (0.004,0) [0|1] "" ADAS
 SG_ Attention : 32|8@1+ (0.004,0) [0|1] "" ADAS
 SG_ SourceMask : 40|4@1+ (1,0) [0|15] "" ADAS
 SG_ DriverIdMatch : 44|2@1+ (1,0) [0|3] "" ADAS
 SG_ RollingCounter : 48|4@1+ (1,0) [0|15] "" ADAS
 SG_ MicrosleepCount : 52|4@1+ (1,0) [0|15] "" ADAS
 SG_ Crc8 : 56|8@1+ (1,0) [0|255] "" ADAS

CM_ BO_ 928 "Advisory EEG driver state from the PiEEG headrest. Not safety-rated. Values 255 in Drowsiness/Confidence/Attention = not available. CRC-8 SAE J1850 over bytes 0-6 plus data ID 0xA0.";
CM_ SG_ 928 AdasFlags "bit0 assist_increase, bit1 attention_critical (microsleep), bit2 driver_unobservable";
VAL_ 928 State 0 "init_baseline" 1 "alert" 2 "mild" 3 "drowsy" 4 "microsleep" 5 "no_contact" 6 "uncertain" 7 "fault" ;
VAL_ 928 AlertLevel 0 "none" 1 "chime" 2 "seat_vibration" 3 "take_a_break" ;
VAL_ 928 FitToDrive 0 "unknown" 1 "go" 2 "caution" 3 "no_go" ;
VAL_ 928 DriverIdMatch 0 "unknown" 1 "match" 2 "mismatch" ;
"""
