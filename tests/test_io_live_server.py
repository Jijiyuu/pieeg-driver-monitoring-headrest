import re
import asyncio
import socket

import numpy as np
import pytest

from headrest.boards import Board
from headrest.config import Config
from headrest.io.recorder import Recorder, list_recordings
from headrest.io.replay import StreamReplay, load_table, split_block
from headrest.pipeline import HeadrestMonitor
from headrest.protocol import OCTO_CMD, OCTO_DATA, encode_octopus, gain_register_value
from headrest.sim.runner import SimRunner


# ---------------------------------------------------------------- record / replay
def test_record_and_replay_roundtrip(tmp_path):
    r = SimRunner(scenario="flat", seed=7, path="ble", fit_check=False, sim_kwargs={"lift_rate_per_min": 0})
    rec = Recorder(tmp_path, r.sim.boards, Config().to_json(), "sim")
    r.on_notification = rec.notification
    r.run(50)
    rec.close()
    assert list_recordings(tmp_path)[0]["bytes"] > 100000
    rp = StreamReplay(rec.dir)
    mon = HeadrestMonitor(Config(), rp.boards, fit_check=False)
    frames = []
    for _, blk in rp.blocks():
        frames += mon.process_block(blk)
    live = {round(f.t, 1): f.drowsiness for f in r.log.frames if f.mode == "MONITOR"}
    rep = {round(f.t, 1): f.drowsiness for f in frames if f.mode == "MONITOR"}
    common = sorted(set(live) & set(rep))
    assert len(common) > 20
    a, b = np.array([live[k] for k in common]), np.array([rep[k] for k in common])
    assert np.corrcoef(a, b)[0, 1] > 0.9


def test_load_octopus_public_table(tmp_path):
    import pandas as pd
    n = 1000
    df = pd.DataFrame({"Time (s)": np.arange(n) / 250, "Counter": np.arange(n) % 256,
                       **{f"CH{i}": (np.random.default_rng(i).standard_normal(n) * 300).astype(int) for i in range(1, 17)}})
    df.loc[n] = ["MIN"] + [0] * 17  # footer rows like the published xlsx
    p = tmp_path / "x.csv"
    df.to_csv(p, index=False)
    blk, info = load_table(p, gain=4, units="counts")
    assert blk.n == n and info["lost_packets"] == 0 and info["channels"] == 16
    assert len(list(split_block(blk, 100))) == 10


# ---------------------------------------------------------------- live BLE with a fake device
class FakeOctopus:
    """Protocol-faithful fake: register bridge on the command characteristic, 0xA0 frames on data."""

    def __init__(self, address, fail_first=False):
        self.address = address
        self.regs = {0x00: 0x2800, 0x04: gain_register_value(4), 0x05: gain_register_value(4),
                     **{0x09 + 5 * c: 0 for c in range(8)}}
        self.cb = {}
        self.is_connected = False
        self.task = None
        self.counter = 0
        self.disc_cb = None
        self.fail_first = fail_first
        FakeOctopus.instances.append(self)

    instances: list = []

    def set_disconnected_callback(self, cb):
        self.disc_cb = cb

    async def connect(self):
        if self.fail_first and len(FakeOctopus.instances) == 1:
            raise OSError("simulated connection failure")
        self.is_connected = True

    async def start_notify(self, uuid, cb):
        self.cb[uuid] = cb
        if uuid == OCTO_DATA:
            self.task = asyncio.create_task(self._stream())

    async def _stream(self):
        rng = np.random.default_rng(0)
        while self.is_connected:
            shorted = all(self.regs[0x09 + 5 * c] & 3 == 1 for c in range(8))
            amp = 10 if shorted else 2000
            raw = rng.integers(-amp, amp, 16)
            self.cb[OCTO_DATA](None, bytearray(encode_octopus(self.counter, raw)))
            self.counter = (self.counter + 1) & 0xFF
            await asyncio.sleep(0.004)

    async def write_gatt_char(self, uuid, data, response=True):
        assert uuid == OCTO_CMD
        if len(data) == 1:
            v = self.regs.get(data[0], 0)
            self.cb[OCTO_CMD](None, bytearray([data[0], v >> 8, v & 0xFF]))
        elif len(data) == 3:
            self.regs[data[0]] = (data[1] << 8) | data[2]
        elif len(data) == 5:
            val, mask = (data[1] << 8) | data[2], (data[3] << 8) | data[4]
            self.regs[data[0]] = (self.regs.get(data[0], 0) & ~mask) | (val & mask)

    async def disconnect(self):
        self.is_connected = False


def test_live_configure_selftest_and_stream():
    from headrest.live.ble import LiveHeadrest
    FakeOctopus.instances = []
    got = []

    async def main():
        b = Board("B0", gain=8, address="AA:BB")
        live = LiveHeadrest([b], lambda t, i, d: got.append((t, i, d)), client_factory=FakeOctopus)
        await live.start()
        await asyncio.sleep(3.5)
        st = live.status()[0]
        dev = FakeOctopus.instances[-1]
        await live.stop()
        return st, dev
    st, dev = asyncio.run(main())
    assert st["gain_verified"] and dev.regs[0x04] == 0x3333 and dev.regs[0x05] == 0x3333
    assert st["self_test"]["restored"] and st["self_test"]["pass"]
    assert all(dev.regs[0x09 + 5 * c] & 3 == 0 for c in range(8))  # inputs back to normal
    assert len(got) > 50  # EEG notifications forwarded after the self-test


def test_live_reconnects_after_failure():
    from headrest.live.ble import LiveHeadrest
    FakeOctopus.instances = []

    async def main():
        b = Board("B0", gain=8, address="AA:BB")
        live = LiveHeadrest([b], lambda *a: None, client_factory=lambda a: FakeOctopus(a, fail_first=True),
                            self_test=False)
        await live.start()
        await asyncio.sleep(2.0)
        st = live.status()[0]
        await live.stop()
        return st
    st = asyncio.run(main())
    assert st["reconnects"] >= 1 and st["connected"] is False or st["configured"]


def test_live_requires_addresses():
    from headrest.live.ble import LiveHeadrest
    with pytest.raises(ValueError):
        LiveHeadrest([Board("B0")], lambda *a: None)


# ---------------------------------------------------------------- server
def test_server_pages_api_ws(tmp_path):
    from fastapi.testclient import TestClient
    from headrest.server.app import Engine, create_app
    cfg = Config()
    cfg.data_dir = str(tmp_path)
    eng = Engine(cfg, "sim", speed=50, camera=False)
    with TestClient(create_app(eng)) as client:
        r = client.get("/")
        assert r.status_code == 200 and "default-src 'self'" in r.headers["content-security-policy"]
        assert "http://" not in r.text and "https://" not in r.text
        assert client.get("/api/status").json()["mode"] == "sim"
        assert client.post("/api/sim", json={"action": "road", "value": "rough"}).json()["ok"]
        with client.websocket_connect("/ws?view=engineer") as ws:
            assert ws.receive_json()["type"] == "hello"
        assert "BO_ 928" in client.get("/api/dbc").text


def test_server_refuses_non_loopback():
    from headrest.server.app import serve
    with pytest.raises(SystemExit):
        serve(None, host="0.0.0.0")


# ---------------------------------------------------------------- privacy (S12)
def test_no_network_egress(monkeypatch, tmp_path):
    """Run the whole chain (sim, pipeline, fit check, profiles, recording, CAN log) with every
    non-loopback socket connection forbidden. Any attempt fails the test."""
    attempts = []
    real_connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            attempts.append(address)
            raise OSError("egress blocked by test")
        return real_connect(self, address)
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (attempts.append(a), (_ for _ in ()).throw(OSError()))[1])
    from headrest.identity import ProfileStore
    store = ProfileStore(tmp_path / "profiles")
    r = SimRunner(seed=1, path="ble", camera=True, store=store, driver_name="eve")
    rec = Recorder(tmp_path, r.sim.boards, Config().to_json(), "sim")
    r.on_notification = rec.notification
    r.run(60)
    r.mon.ftd.save_to_profile(enroll=True)
    rec.close()
    assert attempts == []


def test_package_has_no_network_clients():
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent / "headrest"
    banned = ("import requests", "import urllib", "from urllib", "http.client", "import httpx", "aiohttp")
    url = re.compile(r"https?://(?!127\.0\.0\.1|localhost|\{)")  # only loopback URLs may appear
    for p in root.rglob("*"):
        if p.suffix in (".py", ".js", ".html", ".css") and p.is_file():
            txt = p.read_text(encoding="utf-8")
            for b in banned:
                assert b not in txt, f"{p.name} contains {b!r}"
            assert not url.search(txt), f"{p.name} contains a non-loopback URL"
