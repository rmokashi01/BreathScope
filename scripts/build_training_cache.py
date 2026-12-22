"""
Build the training cache from the BIDMC records (training dataset only):
  cache/bidmc_30hz.npz : per record 30 Hz input channels (ppg, riiv, riav, rifv) and the
                         impedance-pneumography target (0.05-0.8 Hz), plus breath marks
  cache/bidmc_rrw16.npz: RRWaveNet windows (16 s at 50 Hz, 3 s step) with the reference
                         RR of each window (mean of the two annotators)
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.inputs import channels_30hz, ppg_50hz, FS_MODEL, FS_RRW, RRW_WIN_S  # noqa: E402
from breathscope.signals import resample_to, bandpass  # noqa: E402
from breathscope.rate import ref_rr_from_breath_times  # noqa: E402

CACHE = os.path.join(ROOT, "work", "cache")


def bidmc_reference_rr(d, ends, win_s):
    r1 = ref_rr_from_breath_times(d["breaths_ann1_s"], ends, win_s)
    r2 = ref_rr_from_breath_times(d["breaths_ann2_s"], ends, win_s)
    return np.nanmean(np.vstack([r1, r2]), axis=0)


def main():
    os.makedirs(CACHE, exist_ok=True)
    recs = sorted(glob.glob(os.path.join(ROOT, "data/bidmc/*.npz")))
    out30, X16, y16, g16 = {}, [], [], []
    t0 = time.time()
    for i, f in enumerate(recs):
        d = np.load(f)
        rid = str(d["record"])
        fs = float(d["fs"])
        ch = channels_30hz(d["ppg"], fs)
        resp30 = resample_to(d["resp"], fs, FS_MODEL)[: ch["n"]]
        tgt = bandpass(resp30, 0.05, 0.8, FS_MODEL)
        out30[rid] = np.stack([ch["ppg"], ch["riiv"], ch["riav"], ch["rifv"], tgt]).astype(np.float32)
        # RRWaveNet windows
        p50 = ppg_50hz(d["ppg"], fs)
        w = int(RRW_WIN_S * FS_RRW)
        ends = np.arange(RRW_WIN_S, p50.size / FS_RRW + 1e-9, 3.0)
        ref = bidmc_reference_rr(d, ends, RRW_WIN_S)
        for e, r in zip(ends, ref):
            b = int(round(e * FS_RRW))
            if np.isfinite(r) and b <= p50.size:
                seg = p50[b - w:b]
                X16.append(((seg - seg.mean()) / (seg.std() + 1e-8)).astype(np.float32))
                y16.append(r)
                g16.append(i)
        print(f"{rid}: beats {ch['beats'].peaks.size}, rrw windows so far {len(y16)}  ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(os.path.join(CACHE, "bidmc_30hz.npz"), **out30)
    np.savez_compressed(os.path.join(CACHE, "bidmc_rrw16.npz"), X=np.asarray(X16), y=np.asarray(y16, np.float32),
                        g=np.asarray(g16), records=np.asarray([os.path.basename(r)[:-4] for r in recs]))
    print("saved", len(out30), "records,", len(y16), "RRWaveNet windows")


if __name__ == "__main__":
    main()
