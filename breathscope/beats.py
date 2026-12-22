"""
PPG beat detection.

Detector: multi-scale peak and trough detection (MSPTD, Bishop & Ercole, 2018), run on
short overlapping windows of a down-sampled signal with the scale search limited to
plausible heart rates, in the spirit of the speed-optimised MSPTDfast configuration
recommended by Charlton et al. (2025, Physiological Measurement; GitHub peterhcharlton/ppg-beats).
This is our own Python implementation of the published description, not a port of the
MATLAB code, and it is validated against the expert beat labels of CapnoBase
(scripts/validate_beats.py).

Outputs are sample indices at the input sampling rate:
  peaks  : systolic peaks
  onsets : pulse onsets (minimum between the previous peak and this peak)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import detrend

from .signals import bandpass, resample_to, fill_gaps, highpass, lowpass


@dataclass
class Beats:
    peaks: np.ndarray        # sample index of each systolic peak
    onsets: np.ndarray       # sample index of the pulse onset belonging to each peak
    fs: float

    @property
    def t_peaks(self) -> np.ndarray:
        return self.peaks / self.fs

    @property
    def ibi(self) -> np.ndarray:
        """inter-beat intervals in seconds (len = n_peaks - 1)"""
        return np.diff(self.peaks) / self.fs


def _msptd_window(x: np.ndarray, max_scale: int) -> np.ndarray:
    """Peaks of one short window with the local-maxima scalogram of AMPD / MSPTD."""
    n = x.size
    if n < 5:
        return np.empty(0, dtype=int)
    x = detrend(x)
    L = int(min(np.ceil(n / 2) - 1, max_scale))
    if L < 1:
        return np.empty(0, dtype=int)
    m = np.zeros((L, n), dtype=bool)          # m[k-1, i] = x[i] is a local max at scale k
    for k in range(1, L + 1):
        m[k - 1, k:n - k] = (x[k:n - k] > x[:n - 2 * k]) & (x[k:n - k] > x[2 * k:])
    gamma = m.sum(axis=1)                      # number of maxima at each scale
    lam = int(np.argmax(gamma)) + 1            # scale with the most maxima
    return np.flatnonzero(m[:lam].all(axis=0))


def detect_beats(ppg: np.ndarray, fs: float, fs_work: float = 20.0, win_s: float = 8.0,
                 overlap_s: float = 2.0, hr_min: float = 30.0, hr_max: float = 220.0,
                 band: tuple[float, float] = (0.5, 8.0)) -> Beats:
    """Detect systolic peaks and pulse onsets in a PPG recording."""
    x = fill_gaps(ppg)
    xf = bandpass(x, band[0], min(band[1], 0.45 * fs), fs)
    xd = resample_to(xf, fs, fs_work)

    win = int(round(win_s * fs_work))
    step = max(1, win - int(round(overlap_s * fs_work)))
    max_scale = int(np.ceil(fs_work * 60.0 / (2.0 * hr_min)))   # half a period at hr_min
    cand = []
    for s in range(0, max(1, xd.size - win + 1), step):
        seg = xd[s:s + win]
        pk = _msptd_window(seg, max_scale)
        # ignore detections in the outer 2 samples, the next window sees them better
        pk = pk[(pk > 1) & (pk < seg.size - 2)] if s + win < xd.size else pk
        cand.append(pk + s)
    if xd.size > win:                                         # make sure the tail is covered
        s = xd.size - win
        cand.append(_msptd_window(xd[s:], max_scale) + s)
    pk = np.unique(np.concatenate(cand)) if cand else np.empty(0, dtype=int)

    # refine on the full-rate filtered signal
    ratio = fs / fs_work
    half = max(1, int(round(ratio)))
    peaks = []
    for p in pk:
        c = int(round(p * ratio))
        a, b = max(0, c - half), min(xf.size, c + half + 1)
        peaks.append(a + int(np.argmax(xf[a:b])))
    peaks = np.unique(np.asarray(peaks, dtype=int))

    # refractory period: keep the higher of two peaks closer than 60/hr_max seconds
    refr = int(round(60.0 / hr_max * fs))
    keep = []
    for p in peaks:
        if keep and p - keep[-1] < refr:
            if xf[p] > xf[keep[-1]]:
                keep[-1] = p
        else:
            keep.append(p)
    peaks = np.asarray(keep, dtype=int)

    # onsets: minimum between consecutive peaks (first beat: up to 0.6 s before)
    onsets = np.empty_like(peaks)
    for i, p in enumerate(peaks):
        a = peaks[i - 1] if i > 0 else max(0, p - int(0.6 * fs))
        seg = xf[a:p + 1]
        onsets[i] = a + int(np.argmin(seg)) if seg.size else p
    return Beats(peaks=peaks, onsets=onsets, fs=float(fs))


def beat_values(ppg: np.ndarray, fs: float, beats: Beats) -> dict:
    """Beat-by-beat respiratory modulation series (Karlen et al., 2013):
       RIIV  intensity  : PPG value at the systolic peak
       RIAV  amplitude  : peak value minus onset value
       RIFV  frequency  : inter-beat interval
    Values are read from a PPG that keeps the respiratory band (no 0.5 Hz high-pass)."""
    x = fill_gaps(ppg)
    keep_resp = lowpass(highpass(x, 0.04, fs, order=2), min(8.0, 0.45 * fs), fs)
    p, o = beats.peaks, beats.onsets
    t = p / fs
    riiv = keep_resp[p]
    riav = keep_resp[p] - keep_resp[o]
    ibi = np.diff(p) / fs
    rifv_t = t[1:]
    return {"t": t, "riiv": riiv, "riav": riav, "rifv_t": rifv_t, "rifv": ibi}


def match_beats(det: np.ndarray, ref: np.ndarray, tol: float) -> tuple[int, int, int]:
    """Greedy one-to-one matching of detected and reference beat times (seconds).
    Returns (true positives, false positives, false negatives)."""
    det = np.sort(np.asarray(det, dtype=float))
    ref = np.sort(np.asarray(ref, dtype=float))
    used = np.zeros(det.size, dtype=bool)
    tp = 0
    j0 = 0
    for r in ref:
        while j0 < det.size and det[j0] < r - tol:
            j0 += 1
        j = j0
        best, best_d = -1, tol + 1
        while j < det.size and det[j] <= r + tol:
            if not used[j] and abs(det[j] - r) < best_d:
                best, best_d = j, abs(det[j] - r)
            j += 1
        if best >= 0:
            used[best] = True
            tp += 1
    return tp, int(det.size - used.sum()), int(ref.size - tp)
