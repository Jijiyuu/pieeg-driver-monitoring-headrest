"""Live BLE acquisition from 1-3 boards (Octopus 16, Octopus 16 + IMU patch, IronBCI-16).

Per board:
  connect -> (Octopus) configure through the command characteristic:
               GAIN1 = GAIN2 = gain code for every channel, read back and verified
               optional self-test: inputs shorted (CHn_CFG MUX = 01) for 2 s, noise floor
               measured, inputs restored (MUX = 00) and read back
          -> subscribe to the data characteristic
          -> every notification: (t_arrival, board_index, bytes) -> callback
  on disconnect: reconnect with exponential back-off (1, 2, 4 ... 30 s); the
  synchroniser marks the board's samples invalid meanwhile (timeout 1 s).

The arrival time is taken from the event loop's monotonic clock at the moment
the notification callback runs: this is the time base the synchroniser fits.

STATUS: written against the Octopus_16 firmware and bleak 0.22+ APIs; tested in
this repository with a protocol-faithful fake device (tests/test_live.py), NOT
yet on hardware. See docs/BENCH_GUIDE.md for the first-light procedure.
Safety: boards must run from their own battery, never from a mains-connected
USB supply, while electrodes touch a person.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from ..boards import Board
from ..protocol import (IRON_NAME_PREFIXES, IRON_NOTIFY, IRON_SERVICE, MUX_NORMAL, MUX_SHORTED,
                        OCTO_CMD, OCTO_DATA, OCTO_NAME_PREFIXES, OCTO_SERVICE, REG_GAIN1, REG_GAIN2,
                        REG_ID, ch_cfg_reg, cmd_read, cmd_write, cmd_write_masked, decode_octopus,
                        gain_register_value, parse_cmd_reply)


@dataclass
class BoardStatus:
    board_id: str
    address: str | None = None
    connected: bool = False
    configured: bool = False
    gain_verified: bool = False
    adc_id: int | None = None
    self_test: dict = field(default_factory=dict)
    reconnects: int = 0
    last_error: str = ""
    notifications: int = 0


def _default_client_factory(address: str):
    from bleak import BleakClient
    return BleakClient(address)


async def scan(timeout: float = 5.0) -> list[dict]:
    """Find PiEEG boards nearby (by service UUID or name prefix)."""
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    out = []
    for addr, (dev, adv) in found.items():
        uuids = [u.lower() for u in (adv.service_uuids or [])]
        name = dev.name or adv.local_name or ""
        kind = None
        if OCTO_SERVICE in uuids or name.startswith(OCTO_NAME_PREFIXES):
            kind = "octopus16"
        elif IRON_SERVICE in uuids or name.startswith(IRON_NAME_PREFIXES):
            kind = "ironbci16"
        if kind:
            out.append({"address": addr, "name": name, "kind": kind, "rssi": adv.rssi})
    return sorted(out, key=lambda d: -d["rssi"])


class BoardConnection:
    def __init__(self, index: int, board: Board, on_data, client_factory=None, self_test: bool = True,
                 clock=None):
        self.index = index
        self.board = board
        self.on_data = on_data
        self.client_factory = client_factory or _default_client_factory
        self.do_self_test = self_test
        self.status = BoardStatus(board.board_id, board.address)
        self.client = None
        self._reply: asyncio.Queue | None = None
        self._stop = asyncio.Event()
        self._disconnected = asyncio.Event()
        self.clock = clock or time.monotonic
        self._selftest_buf: list[np.ndarray] | None = None

    # ---- command bridge (Octopus) ------------------------------------------------
    def _on_cmd(self, _char, data: bytearray):
        if self._reply is not None:
            self._reply.put_nowait(bytes(data))

    async def read_reg(self, addr: int, timeout: float = 1.0) -> int | None:
        while not self._reply.empty():
            self._reply.get_nowait()
        await self.client.write_gatt_char(OCTO_CMD, cmd_read(addr), response=True)
        try:
            data = await asyncio.wait_for(self._reply.get(), timeout)
        except asyncio.TimeoutError:
            return None
        r = parse_cmd_reply(data)
        return r[1] if r and r[0] == addr else None

    async def write_reg(self, addr: int, value: int, mask: int | None = None):
        msg = cmd_write(addr, value) if mask is None else cmd_write_masked(addr, value, mask)
        await self.client.write_gatt_char(OCTO_CMD, msg, response=True)
        await asyncio.sleep(0.02)

    async def configure(self):
        st = self.status
        st.adc_id = await self.read_reg(REG_ID)
        val = gain_register_value(self.board.gain)
        await self.write_reg(REG_GAIN1, val)
        await self.write_reg(REG_GAIN2, val)
        g1, g2 = await self.read_reg(REG_GAIN1), await self.read_reg(REG_GAIN2)
        # read-back comes from ADC1; the firmware writes both ADCs with the same value
        st.gain_verified = (g1 == val and g2 == val)
        if not st.gain_verified:
            st.last_error = f"gain read-back mismatch: GAIN1={g1} GAIN2={g2} expected {val:#06x}"
        st.configured = True

    async def self_test(self, seconds: float = 2.0):
        """Inputs shorted -> noise floor (µV RMS per channel); then restored."""
        for ch in range(8):
            await self.write_reg(ch_cfg_reg(ch), MUX_SHORTED, mask=0x0003)
        self._selftest_buf = []
        await asyncio.sleep(0.3 + seconds)
        buf, self._selftest_buf = self._selftest_buf, None
        for ch in range(8):
            await self.write_reg(ch_cfg_reg(ch), MUX_NORMAL, mask=0x0003)
        restored = [(await self.read_reg(ch_cfg_reg(ch)) or 0) & 0x3 for ch in range(8)]
        res = {"restored": all(m == MUX_NORMAL for m in restored)}
        if buf:
            x = np.vstack(buf)[int(0.3 * 250):].astype(float) * self.board.uv_per_count
            x = x - x.mean(axis=0)
            rms = x.std(axis=0)
            res.update({"noise_uv_rms": rms.round(3).tolist(), "median_uv_rms": float(np.median(rms)),
                        "pass": bool(np.median(rms) < 1.5 and res["restored"])})
        self.status.self_test = res

    # ---- data ----------------------------------------------------------------------
    def _on_notify(self, _char, data: bytearray):
        t = self.clock()
        self.status.notifications += 1
        if self._selftest_buf is not None and self.board.kind != "ironbci16":
            d = decode_octopus(bytes(data))
            if len(d.raw):
                self._selftest_buf.append(d.raw)
            return  # shorted inputs are not EEG: not forwarded
        self.on_data(t, self.index, bytes(data))

    def _on_disconnect(self, _client):
        self.status.connected = False
        self._disconnected.set()

    async def run(self):
        delay = 1.0
        while not self._stop.is_set():
            try:
                self.client = self.client_factory(self.board.address)
                if hasattr(self.client, "set_disconnected_callback"):
                    self.client.set_disconnected_callback(self._on_disconnect)
                await self.client.connect()
                self.status.connected = True
                self._disconnected.clear()
                delay = 1.0
                if self.board.kind == "ironbci16":
                    await self.client.start_notify(IRON_NOTIFY, self._on_notify)
                else:
                    self._reply = asyncio.Queue()
                    await self.client.start_notify(OCTO_CMD, self._on_cmd)
                    await self.client.start_notify(OCTO_DATA, self._on_notify)
                    await self.configure()
                    if self.do_self_test and not self.status.self_test:
                        await self.self_test()
                stop = asyncio.create_task(self._stop.wait())
                disc = asyncio.create_task(self._disconnected.wait())
                await asyncio.wait({stop, disc}, return_when=asyncio.FIRST_COMPLETED)
                for tk in (stop, disc):
                    tk.cancel()
            except Exception as e:  # BLE stacks raise many types; keep the loop alive
                self.status.last_error = f"{type(e).__name__}: {e}"
            finally:
                try:
                    if self.client is not None and getattr(self.client, "is_connected", False):
                        await self.client.disconnect()
                except Exception:
                    pass
                self.status.connected = False
            if self._stop.is_set():
                break
            self.status.reconnects += 1
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            delay = min(30.0, delay * 2)

    def stop(self):
        self._stop.set()


class LiveHeadrest:
    """Runs one BoardConnection per board; calls on_data(t, board, bytes) for every notification."""

    def __init__(self, boards: list[Board], on_data, client_factory=None, self_test: bool = True, clock=None):
        if not 1 <= len(boards) <= 3:
            raise ValueError("1 to 3 boards")
        missing = [b.board_id for b in boards if not b.address]
        if missing:
            raise ValueError(f"no BLE address for {missing}: run `python -m headrest scan` first")
        self.conns = [BoardConnection(i, b, on_data, client_factory, self_test, clock) for i, b in enumerate(boards)]
        self.tasks: list[asyncio.Task] = []

    async def start(self):
        self.tasks = [asyncio.create_task(c.run()) for c in self.conns]

    async def stop(self):
        for c in self.conns:
            c.stop()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

    def status(self) -> list[dict]:
        return [c.status.__dict__ for c in self.conns]
