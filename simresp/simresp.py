"""
SimResp: breathing waveform, breathing rate and confidence from a PPG recording.

    from simresp import SimResp
    model = SimResp()                       # loads the five networks (weights/*.npz)
    out = model(ppg, fs)                    # ppg: 1-D array, fs: sampling rate in Hz
    out["waveform"], out["rate"], out["confidence"], out["answered"], out["t_end"]

Only NumPy and SciPy are needed. The signal processing comes from the BreathScope package
(https://github.com/rmokashi01/BreathScope), so the folder "breathscope" must be one
level above this file, or the variable BREATHSCOPE must point to the folder that holds it.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
from scipy.signal import detrend

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.environ.get("BREATHSCOPE", ""), os.path.join(HERE, ".."), os.path.join(HERE, "..", "BreathScope"), os.path.join(HERE, "..", "..", "..", "BreathScope")):
    if p and os.path.isdir(os.path.join(p, "breathscope")):
        sys.path.insert(0, p)
        break
from breathscope.inputs import channels_30hz, stack_windows, window_starts          # noqa: E402
from breathscope.resp_deep import RehanCorrEncoderNP, load_npz                      # noqa: E402
from breathscope.signals import bandpass, stitch_windows, zscore                    # noqa: E402

FS, WIN = 30.0, 288                   # network input: 9.6 s at 30 Hz
CHANNELS = ["riiv", "riav", "rifv"]   # the three modulations; the raw PPG is not an input
THRESHOLD = 0.6                       # set on held-out simulated recordings, never on patients


def rate_and_confidence(wave, ends, win_s=32.0, band=(4.0, 60.0), nfft=8192):
    """Largest spectral peak of the last 32 s, and the share of the power within 3 breaths/min of it."""
    n = int(round(win_s * FS))
    f = np.fft.rfftfreq(nfft, 1 / FS) * 60
    m = (f >= band[0]) & (f <= band[1])
    rate, conf = np.full(len(ends), np.nan), np.full(len(ends), np.nan)
    for i, e in enumerate(ends):
        b = int(round(e * FS))
        if b - n < 0 or b > wave.size:
            continue
        p = np.abs(np.fft.rfft(detrend(wave[b - n:b]) * np.hanning(n), nfft)[m]) ** 2
        rate[i] = f[m][p.argmax()]
        conf[i] = p[np.abs(f[m] - rate[i]) <= 3.0].sum() / p.sum()
    return rate, conf


class SimResp:
    def __init__(self, weights=os.path.join(HERE, "weights")):
        files = sorted(glob.glob(os.path.join(weights, "simresp_*.npz")))
        if not files:
            raise FileNotFoundError(f"no weights in {weights}")
        self.nets = [RehanCorrEncoderNP(load_npz(p)) for p in files]

    def waveform(self, ppg, fs):
        ch = channels_30hz(np.asarray(ppg, float), float(fs))
        starts = window_starts(ch["n"], WIN, 30)                        # one window per second
        x = stack_windows(ch, CHANNELS, starts, WIN, "zscore")
        waves = []
        for net in self.nets:
            y = np.concatenate([net(x[i:i + 256]) for i in range(0, len(x), 256)])[:, 0]
            waves.append(zscore(bandpass(stitch_windows(y, starts, ch["n"]), 0.05, 1.0, FS, order=2)))
        return np.mean(waves, axis=0)

    def __call__(self, ppg, fs, ends=None):
        w = self.waveform(ppg, fs)
        ends = np.arange(32.0, w.size / FS + 1e-9, 3.0) if ends is None else np.asarray(ends, float)
        rate, conf = rate_and_confidence(w, ends)
        return dict(waveform=w, fs=FS, t_end=ends, rate=rate, confidence=conf, answered=conf >= THRESHOLD)


if __name__ == "__main__":
    # example: the first BIDMC recording of the BreathScope data folder
    root = next(p for p in sys.path if os.path.isdir(os.path.join(p, "breathscope")))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "data", "bidmc", "bidmc_01.npz")
    if not os.path.isfile(path):
        sys.exit("usage: python simresp.py recording.npz   (arrays: ppg and fs)")
    d = np.load(path)
    out = SimResp()(d["ppg"], float(d["fs_ppg"] if "fs_ppg" in d.files else d["fs"]))
    print(os.path.basename(path), "| windows:", out["rate"].size, "| answered:", int(out["answered"].sum()))
    print("median rate of the answered windows: %.1f breaths/min" % np.median(out["rate"][out["answered"]]))
