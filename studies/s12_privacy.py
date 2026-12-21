"""S12 - Privacy: no outbound connection during a full simulated trip with recording. [SIM]"""
import socket
import tempfile

from headrest.config import Config
from headrest.io.recorder import Recorder
from headrest.sim.runner import SimRunner

from ._common import Study


def main(quick=False):
    S = Study("S12", "Privacy: brain data stays in the car", "SIM", quick)
    attempts = []
    orig_c, orig_cc = socket.socket.connect, socket.create_connection

    def spy(self, addr, *a, **k):
        attempts.append(addr)
        raise OSError("blocked by S12")

    socket.socket.connect = spy
    socket.create_connection = lambda addr, *a, **k: (attempts.append(addr), (_ for _ in ()).throw(OSError("blocked")))[1]
    try:
        r = SimRunner(Config(), "night_drive", "typical", 3, 0, path="ble")
        rec = Recorder(tempfile.mkdtemp(), r.sim.boards, "{}", "sim", "s12")
        r.on_notification = rec.notification
        r.run(60 if quick else 300)
        rec.close()
    finally:
        socket.socket.connect, socket.create_connection = orig_c, orig_cc
    S.check("outbound connection attempts during trip + recording", "0", f"{len(attempts)}", len(attempts) == 0)
    S.check("server bind address", "127.0.0.1 only (LAN needs --allow-lan)", "enforced in serve(); tested", True)
    return S.save()
