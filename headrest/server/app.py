"""Local web server: driver dashboard, engineer view, WebSocket streams, CAN output.

Binds to 127.0.0.1 only (loopback): nothing is reachable from the network and
nothing is fetched from it; the pages use no CDN, fonts or analytics. A strict
Content-Security-Policy ('self' only) is sent with every page.

    /                driver dashboard          /engineer        engineer view
    /ws              decisions (5 Hz) + engineer snapshots (2 Hz) + events
    /ws/pieeg        PiEEG-server-style per-sample JSON {"t","n","channels"} of the cleaned EEG
    /api/...         status, simulation controls, recording, profiles, CAN log, DBC

The Engine runs one source at a time: simulation (BLE path, real time or faster),
replay of a recording, or live boards.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

import numpy as np

from .. import __version__
from ..boards import Board, default_boards
from ..can_output import DBC, CanPublisher, encode
from ..config import Config
from ..identity import ProfileStore
from ..io.recorder import Recorder, list_recordings
from ..pipeline import HeadrestMonitor
from ..protocol import decode_ironbci, decode_octopus
from ..sync import Synchronizer

try:  # module level: FastAPI resolves the (string) annotations of the route functions here
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
except ImportError:  # server extra not installed; the rest of the package works without it
    FastAPI = WebSocket = WebSocketDisconnect = FileResponse = JSONResponse = PlainTextResponse = None

STATIC = Path(__file__).parent / "static"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; frame-ancestors 'none'; base-uri 'none'")


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


class Engine:
    def __init__(self, cfg: Config, mode: str = "sim", scenario: str = "night_drive", road: str = "typical",
                 n_boards: int = 3, seed: int = 0, speed: float = 1.0, replay_path: str | None = None,
                 boards: list[Board] | None = None, driver: str | None = None, camera: bool = True,
                 can_channel: str | None = None):
        self.cfg = cfg
        self.mode = mode
        self.scenario, self.road, self.n_boards, self.seed = scenario, road, n_boards, seed
        self.speed = speed
        self.replay_path = replay_path
        self.live_boards = boards
        self.driver = driver
        self.camera = camera
        self.store = ProfileStore(cfg.data_path() / "profiles")
        self.clients: set = set()
        self.raw_clients: set = set()
        self.events: list[dict] = []
        self.recorder: Recorder | None = None
        self.can = CanPublisher(cfg.can.msg_id, can_channel or cfg.can.channel, cfg.can.interface,
                                enable_bus=can_channel is not None)
        self.running = False
        self.task = None
        self.live = None
        self.n_raw = 0
        self._build()

    # ------------------------------------------------------------------ sources
    def _build(self):
        self.runner = None
        self.replay = None
        if self.mode == "sim":
            from ..sim.runner import SimRunner
            self.runner = SimRunner(self.cfg, self.scenario, self.road, self.n_boards, self.seed, path="ble",
                                    camera=self.camera, store=self.store, driver_name=self.driver)
            self.runner.on_notification = self._on_notification
            self.mon = self.runner.mon
            self.boards = self.runner.sim.boards
            self.sync = self.runner.sync
            self.mon.on_challenge = self._wrap_challenge(self.mon.on_challenge)
            self.mon.on_alert = self._wrap_alert(self.mon.on_alert)
        else:
            if self.mode == "replay":
                from ..io.replay import StreamReplay
                self.replay = StreamReplay(self.replay_path)
                self.boards = self.replay.boards
            else:
                self.boards = self.live_boards or default_boards(self.n_boards, self.cfg.gain)
            self.sync = Synchronizer(self.boards, self.cfg.fs)
            self.mon = HeadrestMonitor(self.cfg, self.boards, store=self.store, driver_name=self.driver,
                                       sync_stats=self.sync.stats, on_challenge=self._wrap_challenge(None),
                                       on_alert=self._wrap_alert(None))

    def _wrap_challenge(self, inner):
        def f(ch):
            if inner:
                inner(ch)
            self.event("challenge", challenge=ch.kind, t_cue=ch.t_cue, prompt=ch.prompt)
        return f

    def _wrap_alert(self, inner):
        def f(a):
            if inner:
                inner(a)
            self.event("alert", level=a.level, reason=a.reason)
        return f

    def _on_notification(self, t, b, data):
        if self.recorder is not None:
            self.recorder.notification(t, b, data)

    def event(self, kind: str, **info):
        t = float(self.mon.last.t) if self.mon.last is not None else 0.0
        e = {"t": t, "kind": kind, "wall": time.time(), **info}
        self.events.append(e)
        del self.events[:-500]
        if self.recorder is not None:
            self.recorder.event(t, kind, **info)
        self._broadcast({"type": "event", **e})

    # ------------------------------------------------------------------ loop
    async def start(self):
        self.running = True
        self.task = asyncio.create_task(self._loop())

    async def stop(self):
        self.running = False
        if self.live is not None:
            await self.live.stop()
        if self.task:
            self.task.cancel()
        if self.recorder:
            self.recorder.close()

    async def _loop(self):
        if self.mode == "live":
            from ..live.ble import LiveHeadrest
            loop = asyncio.get_running_loop()

            def on_data(t, b, data):
                self._on_notification(t, b, data)
                bd = self.boards[b]
                self.sync.push(b, decode_ironbci(data) if bd.kind == "ironbci16" else decode_octopus(data), t)
            self.live = LiveHeadrest(self.boards, on_data, clock=loop.time)
            await self.live.start()
        replay_iter = self.replay.blocks(0.1) if self.replay is not None else None
        last_ui = last_eng = last_can = 0.0
        t_wall0 = time.monotonic()
        t_sim0 = None
        fit_done_reported = False
        while self.running:
            frames = []
            try:
                if self.mode == "sim":
                    frames = self.runner.step(0.1)
                    if self.runner.last_block is not None:
                        self._raw(self.runner.last_block)
                elif self.mode == "replay":
                    try:
                        t_now, blk = next(replay_iter)
                    except StopIteration:
                        self.event("replay_end")
                        self.running = False
                        break
                    if t_sim0 is None:
                        t_sim0 = t_now
                    frames = self.mon.process_block(blk)
                    self._raw(blk)
                else:
                    blk = self.sync.pull(asyncio.get_running_loop().time())
                    if blk is not None and blk.n:
                        frames = self.mon.process_block(blk)
                        self._raw(blk)
            except Exception as e:  # keep the service alive; report the fault
                self.event("fault", error=f"{type(e).__name__}: {e}")
            for f in frames:
                if self.recorder is not None:
                    self.recorder.decision(f)
            f = self.mon.last
            if f is not None and not fit_done_reported and f.mode != "FIT_CHECK" and self.mon.ftd is not None:
                r = self.mon.ftd.result
                trials = [{"kind": tr.get("kind"), "s": tr.get("s"), "llr": tr.get("llr")}
                          for tr in self.mon.ftd.verifier.sprt.trials] if self.mon.ftd.verifier else []
                self.event("fit_to_drive", decision=r.decision, reasons=r.reasons, liveness=r.liveness,
                           identity=r.identity, liveness_trials=trials)
                fit_done_reported = True
            now = time.monotonic()
            if f is not None and now - last_ui >= 0.2:
                live = self.mon.ftd.result.liveness if self.mon.ftd is not None else None
                self._broadcast({"type": "decision", **_clean(f.to_dict()), "sync": _clean(self.sync.stats()),
                                 "liveness": live,
                                 "source": self.mode, "recording": self.recorder is not None,
                                 "driver": self.driver})
                last_ui = now
            if now - last_eng >= 0.5 and self.mon.r_t.count > 0:
                snap = self.mon.engineer_snapshot()
                snap["can_log"] = self.can.log[-8:]
                snap["live"] = self.live.status() if self.live is not None else None
                snap["motion_resets"] = self.mon.motion.n_resets
                self._broadcast({"type": "engineer", **_clean(snap)}, engineer_only=True)
                last_eng = now
            if now - last_can >= self.cfg.can.period_s:
                self.can.publish(self.mon.can_message())
                last_can = now
            # pacing
            if self.mode == "sim":
                target = (self.runner.t / self.speed)
                await asyncio.sleep(max(0.0, target - (time.monotonic() - t_wall0)))
            elif self.mode == "replay":
                target = (t_now - t_sim0) / self.speed
                await asyncio.sleep(max(0.0, target - (time.monotonic() - t_wall0)))
            else:
                await asyncio.sleep(0.05)

    def _raw(self, blk):
        if not self.raw_clients:
            return
        msgs = []
        for i in range(0, blk.n, 2):
            msgs.append(json.dumps({"t": float(blk.t[i]), "n": self.n_raw + i,
                                    "channels": [None if not np.isfinite(v) else round(float(v), 3) for v in blk.eeg[i]]}))
        self.n_raw += blk.n
        for ws in list(self.raw_clients):
            for m in msgs:
                asyncio.ensure_future(_safe_send(ws, m, self.raw_clients))

    def _broadcast(self, msg: dict, engineer_only: bool = False):
        data = json.dumps(msg)
        for ws, view in list(self.clients):
            if engineer_only and view != "engineer":
                continue
            asyncio.ensure_future(_safe_send(ws, data, self.clients, (ws, view)))

    # ------------------------------------------------------------------ controls
    def control(self, cmd: dict) -> dict:
        if self.mode != "sim":
            return {"ok": False, "error": "controls only in simulation mode"}
        sim = self.runner.sim
        t = sim.t
        a = cmd.get("action")
        if a == "road":
            sim.set_road(cmd["value"])
        elif a == "drowsiness":
            v = cmd.get("value")
            sim.driver.set_x(None if v is None else float(v))
        elif a == "head_lift":
            sim.driver.lift_head(t, float(cmd.get("seconds", 5)))
        elif a == "board_contact":
            sim.board_contact(int(cmd["board"]), bool(cmd["on"]))
        elif a == "microsleep":
            sim.driver.ms_until = t + float(cmd.get("seconds", 4))
        elif a == "break":
            sim.driver.take_break(t)
        elif a == "speed":
            self.speed = float(cmd["value"])
        else:
            return {"ok": False, "error": f"unknown action {a}"}
        self.event("sim_control", **cmd)
        return {"ok": True}

    def start_recording(self, label: str = "") -> str:
        if self.recorder is None:
            self.recorder = Recorder(self.cfg.data_path(), self.boards, self.cfg.to_json(), self.mode, label)
            self.event("recording_start", path=str(self.recorder.dir))
        return str(self.recorder.dir)

    def stop_recording(self) -> str | None:
        if self.recorder is None:
            return None
        path = str(self.recorder.dir)
        self.event("recording_stop", path=path)
        self.recorder.close()
        self.recorder = None
        return path

    def status(self) -> dict:
        return _clean({"version": __version__, "mode": self.mode, "boards": [b.__dict__ | {"pins_xy": None}
                                                                              for b in self.boards],
                       "recording": str(self.recorder.dir) if self.recorder else None,
                       "sync": self.sync.stats(), "speed": self.speed, "driver": self.driver,
                       "fit": self.mon.ftd.result.__dict__ | {"baseline": None, "baseline_short": None}
                       if self.mon.ftd else None})


async def _safe_send(ws, data, registry, key=None):
    try:
        await ws.send_text(data)
    except Exception:
        registry.discard(key if key is not None else ws)


def create_app(engine: Engine):
    if FastAPI is None:
        raise SystemExit("the dashboard needs the server extra: pip install -e '.[server]'")
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="PiEEG Headrest (local)", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)

    @app.middleware("http")
    async def csp(request, call_next):
        resp = await call_next(request)
        resp.headers["Content-Security-Policy"] = CSP
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    def page(name):
        return FileResponse(STATIC / name, media_type="text/html")

    @app.get("/")
    async def driver():
        return page("driver.html")

    @app.get("/engineer")
    async def engineer():
        return page("engineer.html")

    @app.get("/static/{name}")
    async def static(name: str):
        p = (STATIC / name).resolve()
        if p.parent != STATIC.resolve() or not p.exists():
            return PlainTextResponse("not found", status_code=404)
        mt = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"}
        return FileResponse(p, media_type=mt.get(p.suffix, "application/octet-stream"))

    @app.get("/api/status")
    async def status():
        return JSONResponse(engine.status())

    @app.post("/api/sim")
    async def sim_control(cmd: dict):
        return JSONResponse(engine.control(cmd))

    @app.post("/api/record/start")
    async def rec_start(body: dict | None = None):
        return {"path": engine.start_recording((body or {}).get("label", ""))}

    @app.post("/api/record/stop")
    async def rec_stop():
        return {"path": engine.stop_recording()}

    @app.get("/api/recordings")
    async def recs():
        return list_recordings(engine.cfg.data_path())

    @app.post("/api/marker")
    async def marker(body: dict):
        engine.event("marker", text=str(body.get("text", ""))[:200])
        return {"ok": True}

    @app.get("/api/profiles")
    async def profiles():
        return engine.store.list()

    @app.get("/api/can")
    async def can_log():
        return PlainTextResponse("\n".join(engine.can.log[-200:]))

    @app.get("/api/dbc")
    async def dbc():
        return PlainTextResponse(DBC, headers={"Content-Disposition": "attachment; filename=headrest.dbc"})

    @app.get("/api/events")
    async def events():
        return JSONResponse(_clean(engine.events[-200:]))

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        view = websocket.query_params.get("view", "driver")
        key = (websocket, view)
        engine.clients.add(key)
        await websocket.send_text(json.dumps({"type": "hello", **engine.status()}))
        try:
            while True:
                await websocket.receive_text()  # keep-alive; commands go through /api
        except WebSocketDisconnect:
            engine.clients.discard(key)

    @app.websocket("/ws/pieeg")
    async def ws_raw(websocket: WebSocket):
        await websocket.accept()
        engine.raw_clients.add(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            engine.raw_clients.discard(websocket)

    return app


def serve(engine: Engine, host: str = "127.0.0.1", port: int = 8765, allow_lan: bool = False):
    import uvicorn
    if host not in ("127.0.0.1", "localhost", "::1") and not allow_lan:
        raise SystemExit("refusing to bind to a non-loopback address; pass --allow-lan to override "
                         "(brain data would then be reachable from that network)")
    uvicorn.run(create_app(engine), host=host, port=port, log_level="warning")
