"""
Basic signal tools shared by every method: resampling, zero-phase filtering,
windowing, normalisation and stitching of overlapping windows.

Design rules carried over from the earlier dissertation code (27-07-2026 handover):
  * resample first, then filter (very low cut-offs are badly conditioned at 300 Hz);
  * filter the whole recording once, then cut it into windows (no edge transients
    in every window);
  * zero-phase filters only, so breath and beat timing is not shifted.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, savgol_filter


# ----------------------------------------------------------------------------- resampling

def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Rational resampling with a built-in anti-alias filter (e.g. 300 -> 30 Hz is 1/10)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if np.isclose(fs_in, fs_out):
        return x.copy()
    frac = Fraction(float(fs_out) / float(fs_in)).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator)


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN / inf samples, then forward/backward fill at the edges
    (same idea as the preprocessing stage of the BIDMC feature paper)."""
    x = np.asarray(x, dtype=np.float64).ravel().copy()
    bad = ~np.isfinite(x)
    if not bad.any():
        return x
    if bad.all():
        return np.zeros_like(x)
    idx = np.arange(x.size)
    x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


# ----------------------------------------------------------------------------- filtering

def bandpass(x: np.ndarray, low_hz: float, high_hz: float, fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass in second-order sections."""
    x = np.asarray(x, dtype=np.float64).ravel()
    nyq = 0.5 * fs
    high_hz = min(high_hz, 0.95 * nyq)
    if not 0 < low_hz < high_hz:
        raise ValueError(f"bad band ({low_hz}, {high_hz}) Hz for fs={fs} Hz")
    sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(x.size - 1, 0))
    return sosfiltfilt(sos, x, padlen=padlen)


def lowpass(x: np.ndarray, cut_hz: float, fs: float, order: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    nyq = 0.5 * fs
    sos = butter(order, min(cut_hz, 0.95 * nyq) / nyq, btype="lowpass", output="sos")
    return sosfiltfilt(sos, x, padlen=min(3 * (2 * len(sos) + 1), max(x.size - 1, 0)))


def highpass(x: np.ndarray, cut_hz: float, fs: float, order: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    nyq = 0.5 * fs
    sos = butter(order, cut_hz / nyq, btype="highpass", output="sos")
    return sosfiltfilt(sos, x, padlen=min(3 * (2 * len(sos) + 1), max(x.size - 1, 0)))


def smooth_savgol(x: np.ndarray, window: int = 11, order: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing (window 11, order 2 at 125 Hz in the BIDMC feature paper)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    window = int(window) | 1
    if x.size <= window:
        return x.copy()
    return savgol_filter(x, window, order)


# ----------------------------------------------------------------------------- normalisation

def zscore(a: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=axis, keepdims=True)) / (a.std(axis=axis, keepdims=True) + eps)


def minmax(a: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    lo = a.min(axis=axis, keepdims=True)
    hi = a.max(axis=axis, keepdims=True)
    return (a - lo) / (hi - lo + eps)


# ----------------------------------------------------------------------------- windows

def make_windows(x: np.ndarray, win_len: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut a 1-D signal into (n_windows, win_len). Returns (windows, start_indices).
    If the signal does not divide evenly, one extra window is aligned to the end so the
    whole recording is covered."""
    x = np.asarray(x).ravel()
    if x.size < win_len:
        return np.empty((0, win_len), dtype=x.dtype), np.empty(0, dtype=int)
    starts = list(range(0, x.size - win_len + 1, hop))
    if starts[-1] != x.size - win_len:
        starts.append(x.size - win_len)
    starts = np.asarray(starts, dtype=int)
    idx = starts[:, None] + np.arange(win_len)[None, :]
    return x[idx], starts


def stitch_windows(windows: np.ndarray, starts: np.ndarray, total_len: int,
                   normalise: bool = True) -> np.ndarray:
    """Hann-weighted overlap-add of window outputs back into one continuous signal.
    Each window is z-scored first so per-window gain differences do not create jumps
    (as in metrics.stitch_windows of the July 2026 code)."""
    windows = np.asarray(windows, dtype=np.float64)
    n_win, win_len = windows.shape
    if normalise:
        windows = zscore(windows, axis=1)
    out = np.zeros(total_len)
    wsum = np.zeros(total_len)
    w = np.hanning(win_len) + 1e-3
    for i in range(n_win):
        s = int(starts[i])
        e = min(s + win_len, total_len)
        out[s:e] += windows[i, :e - s] * w[:e - s]
        wsum[s:e] += w[:e - s]
    return out / np.maximum(wsum, 1e-8)


def time_axis(n: int, fs: float) -> np.ndarray:
    return np.arange(n) / float(fs)
