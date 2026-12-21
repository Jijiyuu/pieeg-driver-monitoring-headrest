"""Command line: every feature from one command.

    python -m headrest sim        headless closed-loop simulation, timeline + summary
    python -m headrest serve      dashboard (driver + engineer) on http://127.0.0.1:8765
    python -m headrest scan       find PiEEG boards over BLE
    python -m headrest live       live boards -> dashboard (same as serve --mode live)
    python -m headrest replay     replay a recording directory or an Octopus xlsx/csv file
    python -m headrest fit-check  run the start-up fit-to-drive check (simulated driver by default)
    python -m headrest profiles   list / delete local driver profiles
    python -m headrest study      run validation studies (S1..S14 or all)
    python -m headrest dbc        print the CAN database (DBC)
    python -m headrest config     print the default configuration (JSON)
"""
from __future__ import annotations

import argparse
import re
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

from .boards import POSITIONS, Board
from .config import Config


def _cfg(args) -> Config:
    cfg = Config.load(getattr(args, "config", None))
    if getattr(args, "data_dir", None):
        cfg.data_dir = args.data_dir
    if getattr(args, "no_motion", False):
        cfg.motion.enabled = False
    if getattr(args, "mains", None):
        cfg.filters.notch_hz = float(args.mains)
    return cfg


def _parse_live_boards(spec: str, kind: str, gain: int) -> list[Board]:
    """'center=AA:BB:..,left=..,right=..' or 'AA:BB:..' (single board at the centre)."""
    boards = []
    for i, item in enumerate(x for x in spec.split(",") if x.strip()):
        if "=" in item:
            pos, addr = item.split("=", 1)
        else:
            pos, addr = ("center", "left", "right")[i], item
        if pos not in POSITIONS:
            raise SystemExit(f"unknown position {pos!r}: use center, left, right")
        boards.append(Board(board_id=f"B{i}", kind=kind, position=pos.strip(), gain=gain, address=addr.strip()))
    return boards


# ------------------------------------------------------------------ commands
def cmd_sim(args):
    from .sim.runner import SimRunner
    cfg = _cfg(args)
    r = SimRunner(cfg, args.scenario, args.road, args.boards, args.seed, path=args.path,
                  camera=args.camera, fit_check=not args.no_fit_check)
    t0 = time.time()
    last_print = [-1e9]

    def progress(rr):
        f = rr.mon.last
        if f is None or rr.t - last_print[0] < args.every:
            return
        last_print[0] = rr.t
        x = rr.sim.truth["x"][-1] if rr.sim.truth else float("nan")
        print(f"t={f.t:7.1f}s  {f.mode:9s} {f.state:10s} p={f.fused_p:.2f} conf={f.fused_conf:.2f} "
              f"level={f.level} ({f.level_name})  pins={f.n_selected:2d}  ms={f.microsleep_count}  [truth x={x:.2f}]")
    log = r.run(args.minutes * 60, progress=progress)
    a = log.arrays()
    res = r.mon.ftd.result if r.mon.ftd else None
    summary = {
        "SIMULATED": True, "scenario": args.scenario, "road": args.road, "boards": args.boards, "path": args.path,
        "duration_s": args.minutes * 60, "wall_s": round(time.time() - t0, 1),
        "realtime_factor": round(args.minutes * 60 / max(time.time() - t0, 1e-9), 1),
        "fit_to_drive": {"decision": res.decision, "reasons": res.reasons, "liveness": res.liveness} if res else None,
        "alerts": [(round(t, 1), lvl, why) for t, lvl, why in log.alerts],
        "microsleeps_true": [(round(t, 1), e) for t, e in log.events if "microsleep" in str(e)],
        "microsleeps_detected": int(max([f.microsleep_count for f in log.frames] or [0])),
        "proc_ms_p99": float(np.percentile([f.proc_ms for f in log.frames], 99)) if log.frames else None,
    }
    if r.sync is not None:
        summary["sync"] = r.sync.stats()
    print(json.dumps(summary, indent=2, default=str))
    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps({"summary": summary, "frames": [f.to_dict() | {"extra": None} for f in log.frames]},
                                  default=str))
        print(f"wrote {out}")


def cmd_serve(args):
    from .server.app import Engine, serve
    cfg = _cfg(args)
    boards = None
    if args.mode == "live":
        if not args.addr:
            raise SystemExit("live mode needs --addr (run `python -m headrest scan`)")
        boards = _parse_live_boards(args.addr, args.kind, cfg.gain)
    eng = Engine(cfg, args.mode, args.scenario, args.road, args.boards, args.seed, args.speed, args.replay,
                 boards, args.driver, camera=not args.no_camera, can_channel=args.can)
    if args.record:
        eng.start_recording(args.record if isinstance(args.record, str) else "")
    print(f"PiEEG Headrest ({args.mode}) on http://{args.host}:{args.port}/  engineer: /engineer   (Ctrl+C to stop)")
    serve(eng, args.host, args.port, args.allow_lan)


def cmd_live(args):
    args.mode = "live"
    cmd_serve(args)


def cmd_scan(args):
    from .live.ble import scan
    found = asyncio.run(scan(args.timeout))
    if not found:
        print("no PiEEG boards found (are they powered from their battery and advertising?)")
    for d in found:
        print(f"{d['address']}  {d['kind']:10s}  rssi {d['rssi']:4d}  {d['name']}")
    if found:
        print("\nuse e.g.:  python -m headrest live --addr center=" + found[0]["address"])


def cmd_replay(args):
    from .io.replay import StreamReplay, load_table, split_block
    from .pipeline import HeadrestMonitor
    cfg = _cfg(args)
    p = Path(args.path)
    frames = []
    if p.is_dir():
        rp = StreamReplay(p)
        mon = HeadrestMonitor(cfg, rp.boards, fit_check=not args.no_fit_check, liveness=False)
        for _, blk in rp.blocks():
            frames += mon.process_block(blk)
        info = {"recording": p.name, "boards": len(rp.boards), "sync": rp.sync.stats()}
    else:
        blk, info = load_table(p, gain=args.gain)
        b = Board("B0", position="center", gain=args.gain)
        cfg.state.baseline_s = min(cfg.state.baseline_s, max(4.0, blk.n / cfg.fs / 2))
        mon = HeadrestMonitor(cfg, [b], fit_check=False)
        for sub in split_block(blk):
            frames += mon.process_block(sub)
    print(json.dumps(info, indent=2, default=str))
    for f in frames[:: max(1, int(args.every / cfg.features.hop_s))]:
        print(f"t={f.t:7.1f}s  {f.mode:9s} {f.state:10s} p={f.drowsiness:.2f} di_ratio={f.di_ratio:.2f} "
              f"conf={f.confidence:.2f} pins={f.n_selected}")
    if mon.ff is not None:
        print(f"last window: theta {mon.ff.theta:.2f} alpha {mon.ff.alpha:.2f} beta {mon.ff.beta:.2f} (log10 µV²) "
              f"IAF {mon.ff.iaf:.1f} Hz")


def cmd_fit(args):
    from .identity import ProfileStore
    from .sim.runner import SimRunner
    cfg = _cfg(args)
    store = ProfileStore(cfg.data_path() / "profiles")
    r = SimRunner(cfg, args.scenario, "parked", args.boards, args.seed, store=store, driver_name=args.driver)
    while r.mon.ftd.phase != "DONE" and r.t < 180:
        r.step(0.1)
        f = r.mon.last
        if f is not None and int(r.t * 10) % 50 == 0:
            print(f"t={r.t:5.1f}s  {r.mon.ftd.phase:9s}  {r.mon.ftd.prompt()}")
    res = r.mon.ftd.result
    print(f"\nFIT-TO-DRIVE [SIMULATED driver]: {res.decision}  (confidence {res.confidence:.2f})")
    for x in res.reasons:
        print(f"  - {x}")
    print(f"  liveness: {res.liveness}; SPRT trials: {[round(t['llr'], 2) for t in r.mon.ftd.verifier.sprt.trials]}")
    print(f"  identity: {res.identity} (score {res.identity_score:.2f})")
    if args.driver:
        r.mon.ftd.save_to_profile(enroll=args.enroll)
        print(f"  profile '{args.driver}' updated in {store.root} (derived features only, no raw EEG)")


def cmd_profiles(args):
    from .identity import ProfileStore
    store = ProfileStore(_cfg(args).data_path() / "profiles")
    if args.action == "list":
        for n in store.list():
            p = store.load(n)
            print(f"{n}: {len(p.baselines)} baselines, IAF {p.iaf:.1f} Hz, template {'yes' if p.template else 'no'}")
    elif args.action == "delete":
        if not args.name:
            raise SystemExit("name required")
        if not args.yes:
            raise SystemExit(f"this deletes the local profile '{args.name}'; re-run with --yes to confirm")
        store.delete(args.name)
        print(f"deleted {args.name}")


def cmd_study(args):
    import importlib
    import pkgutil
    root = Path(__file__).resolve().parent.parent / "studies"
    sys.path.insert(0, str(root.parent))
    mods = sorted(m.name for m in pkgutil.iter_modules([str(root)]) if m.name.startswith("s"))
    def num(x):
        d = re.sub(r"\D", "", x)
        return int(d) if d else -1
    want = mods if args.which == "all" else [m for m in mods if num(m.split("_")[0]) == num(args.which)]
    if not want:
        raise SystemExit(f"no study {args.which}; available: {', '.join(m.split('_')[0] for m in mods)}")
    for m in want:
        print(f"===== {m}")
        mod = importlib.import_module(f"studies.{m}")
        mod.main(quick=args.quick)


def cmd_dbc(args):
    from .can_output import DBC
    print(DBC)


def cmd_config(args):
    print(Config().to_json())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="headrest", description="PiEEG Headrest driver monitoring (local only)")
    ap.add_argument("--config", help="JSON file overriding config sections")
    ap.add_argument("--data-dir", help="where profiles and recordings live (default ~/.pieeg-headrest)")
    ap.add_argument("--mains", type=float, help="mains frequency for the notch (50 or 60)")
    ap.add_argument("--no-motion", action="store_true", help="disable the vibration canceller")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_sim(p):
        p.add_argument("--scenario", default="night_drive", choices=["alert_commute", "night_drive", "sleep_deprived", "flat"])
        p.add_argument("--road", default="typical", choices=["parked", "idle", "smooth", "typical", "rough", "cobble"])
        p.add_argument("--boards", type=int, default=3, choices=[1, 2, 3])
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("sim", help="headless closed-loop simulation")
    common_sim(p)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--path", default="ble", choices=["ble", "aligned"], help="ble: full BLE/decoder/sync path")
    p.add_argument("--camera", action="store_true", help="add the simulated camera (rPPG fusion)")
    p.add_argument("--no-fit-check", action="store_true")
    p.add_argument("--every", type=float, default=30, help="print every N seconds of drive")
    p.add_argument("--out", help="write frames + summary JSON here")
    p.set_defaults(func=cmd_sim)

    def serve_args(p, live=False):
        common_sim(p)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8765)
        p.add_argument("--allow-lan", action="store_true", help="allow a non-loopback bind (NOT recommended)")
        p.add_argument("--speed", type=float, default=1.0, help="simulation / replay speed factor")
        p.add_argument("--replay", help="recording directory (mode replay)")
        p.add_argument("--addr", help="live: 'center=AA:BB:..,left=..,right=..'")
        p.add_argument("--kind", default="octopus16", choices=["octopus16", "ironbci16"])
        p.add_argument("--driver", help="driver profile name (local)")
        p.add_argument("--no-camera", action="store_true")
        p.add_argument("--can", help="SocketCAN channel to send DMS_HeadrestState on, e.g. vcan0")
        p.add_argument("--record", nargs="?", const=True, help="start recording immediately (optional label)")
        if not live:
            p.add_argument("--mode", default="sim", choices=["sim", "replay", "live"])

    p = sub.add_parser("serve", help="dashboard server (sim / replay / live)")
    serve_args(p)
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser("live", help="live boards + dashboard")
    serve_args(p, live=True)
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("scan", help="scan for PiEEG boards over BLE")
    p.add_argument("--timeout", type=float, default=6.0)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("replay", help="headless replay of a recording dir or an xlsx/csv dataset")
    p.add_argument("path")
    p.add_argument("--gain", type=int, default=4, help="ADS131M08 gain of a table recording (Octopus default 4)")
    p.add_argument("--every", type=float, default=2.0)
    p.add_argument("--no-fit-check", action="store_true")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("fit-check", help="start-up fit-to-drive check")
    common_sim(p)
    p.add_argument("--driver", help="profile name: compare with this driver's history")
    p.add_argument("--enroll", action="store_true", help="store the EEG template for this driver")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("profiles", help="local driver profiles")
    p.add_argument("action", choices=["list", "delete"])
    p.add_argument("name", nargs="?")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("study", help="run validation studies")
    p.add_argument("which", nargs="?", default="all", help="s01..s14 or all")
    p.add_argument("--quick", action="store_true", help="shorter runs (CI)")
    p.set_defaults(func=cmd_study)

    sub.add_parser("dbc", help="print the CAN DBC").set_defaults(func=cmd_dbc)
    sub.add_parser("config", help="print the default config").set_defaults(func=cmd_config)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
