import numpy as np

from headrest.boards import default_boards
from headrest.protocol import decode_octopus, decode_ironbci
from headrest.sim.transport import BoardLink, LinkParams
from headrest.sync import Synchronizer


def _run(frame="A0", drift=(40.0, -35.0, 10.0), seconds=60.0, loss=True, kind="octopus16"):
    fs = 250.0
    boards = default_boards(3, kind=kind)
    sync = Synchronizer(boards, fs)
    links = []
    for i, d in enumerate(drift):
        lp = LinkParams(drift_ppm=d, t0=0.001 * i, frame=frame)
        if not loss:
            lp.p_loss_good = lp.p_loss_bad = 0.0
        links.append(BoardLink(lp, fs, seed=10 + i))
    n_total = int(seconds * fs)
    # a shared ramp on the master timeline: every board sees the same value at the same instant
    master = (np.arange(n_total) % 100000).astype(np.int32)
    blocks, notif = [], []
    for k0 in range(0, n_total, 25):
        vals = np.repeat(master[k0:k0 + 25, None], 16, axis=1)
        for b, link in enumerate(links):
            for ts, data in link.take(k0 / fs, vals, None):
                ta = link.deliver(ts)
                if ta is not None:
                    notif.append((ta, b, data))
    notif.sort()
    out = []
    j = 0
    for tq in np.arange(0.1, seconds, 0.1):
        while j < len(notif) and notif[j][0] <= tq:
            ta, b, data = notif[j]
            dec = decode_ironbci(data) if kind == "ironbci16" else decode_octopus(data)
            sync.push(b, dec, ta)
            j += 1
        blk = sync.pull(tq)
        if blk is not None and blk.n:
            out.append(blk)
    return sync, out, boards


def test_alignment_error_within_one_sample():
    sync, blocks, boards = _run()
    eeg = np.vstack([b.eeg for b in blocks])
    uv = boards[0].uv_per_count
    vals = eeg[:, [0, 16, 32]] / uv  # the ramp value each board delivered for the same master instant
    ok = np.all(np.isfinite(vals), axis=1)
    d = np.abs(vals[ok, 1:] - vals[ok, :1])
    d = d[d < 1000]  # ignore ramp wrap
    assert np.mean(d <= 1.5) > 0.99, np.percentile(d, [50, 99, 100])  # <= 1 sample (4 ms)
    st = sync.stats()
    assert all(abs(s["drift_ppm"] - d0) < 15 for s, d0 in zip(st, (40, -35, 10)))


def test_loss_accounting_and_valid_mask():
    sync, blocks, _ = _run(loss=True)
    st = sync.stats()
    assert all(0 < s["loss_pct"] < 5 for s in st)
    valid = np.vstack([b.valid for b in blocks])
    assert 0.9 < valid.mean() <= 1.0


def test_ironbci_no_counter_path():
    sync, blocks, _ = _run(frame="iron", kind="ironbci16", loss=False, seconds=30)
    eeg = np.vstack([b.eeg for b in blocks])
    assert np.isfinite(eeg).mean() > 0.95
