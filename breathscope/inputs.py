"""
Model inputs built from a PPG recording at any sampling rate.

30 Hz channels (CorrEncoder family, 288-sample = 9.6 s windows):
  ppg   PPG band-passed 0.1-8 Hz (keeps the pulse, as in the July 2026 preprocessing)
  riiv  PPG baseline band 0.05-1.0 Hz           (intensity modulation)
  riav  beat amplitude series, interpolated     (amplitude modulation)
  rifv  inter-beat interval series, interpolated (frequency modulation / RSA)
50 Hz signal (RRWaveNet, 16 s windows): PPG band-passed 0.1-8 Hz.
"""
from __future__ import annotations

import numpy as np

from .beats import Beats, detect_beats, beat_values
from .signals import bandpass, fill_gaps, resample_to

FS_MODEL = 30.0
WIN = 288
FS_RRW = 50.0
RRW_WIN_S = 16


def _interp_series(t_src: np.ndarray, v: np.ndarray, n: int, fs: float) -> np.ndarray:
    t = np.arange(n) / fs
    if t_src.size < 2:
        return np.zeros(n)
    u = np.interp(t, t_src, v)
    try:
        return bandpass(u, 0.05, 1.0, fs, order=2)
    except ValueError:
        return u - u.mean()


def channels_30hz(ppg: np.ndarray, fs: float, beats: Beats | None = None) -> dict:
    x = fill_gaps(ppg)
    raw30 = resample_to(x, fs, FS_MODEL)
    n = raw30.size
    beats = beats if beats is not None else detect_beats(x, fs)
    bv = beat_values(x, fs, beats)
    return {
        "ppg": bandpass(raw30, 0.1, 8.0, FS_MODEL),
        "riiv": bandpass(raw30, 0.05, 1.0, FS_MODEL),
        "riav": _interp_series(bv["t"], bv["riav"], n, FS_MODEL),
        "rifv": _interp_series(bv["rifv_t"], bv["rifv"], n, FS_MODEL),
        "beats": beats,
        "n": n,
    }


def ppg_50hz(ppg: np.ndarray, fs: float) -> np.ndarray:
    return bandpass(resample_to(fill_gaps(ppg), fs, FS_RRW), 0.1, 8.0, FS_RRW)


def stack_windows(chans: dict, names: list[str], starts: np.ndarray, win: int = WIN,
                  norm: str = "zscore") -> np.ndarray:
    """(n_windows, n_channels, win) with per-window, per-channel normalisation."""
    idx = starts[:, None] + np.arange(win)[None, :]
    X = np.stack([np.asarray(chans[c])[idx] for c in names], axis=1).astype(np.float64)
    if norm == "zscore":
        X = (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-8)
    elif norm == "minmax":
        lo, hi = X.min(-1, keepdims=True), X.max(-1, keepdims=True)
        X = (X - lo) / (hi - lo + 1e-8)
    return X.astype(np.float32)


def window_starts(n: int, win: int, hop: int) -> np.ndarray:
    if n < win:
        return np.empty(0, dtype=int)
    s = list(range(0, n - win + 1, hop))
    if s[-1] != n - win:
        s.append(n - win)
    return np.asarray(s, dtype=int)
