"""
Signal quality index (SQI) for PPG.

Template-matching SQI in the style of Orphanidou et al. (2015, IEEE JBHI) and
Li & Clifford (2012): within each window the beats are cut around their systolic peaks,
averaged into a template, and every beat is correlated with the template. The window
is "acceptable" when
  * the mean beat-to-template correlation is >= 0.86,
  * every beat-to-beat interval is physiologically plausible (0.27 - 2.0 s, i.e. 30-220 bpm),
  * the longest interval is no more than 2.2 x the shortest one.
The thresholds are the published ones; nothing is tuned on the test data.
"""
from __future__ import annotations

import numpy as np

from .beats import Beats
from .signals import bandpass, fill_gaps

SQI_THRESHOLD = 0.86


def beat_template_sqi(xf: np.ndarray, peaks: np.ndarray, fs: float) -> tuple[float, np.ndarray]:
    """Mean correlation of each beat with the average beat, plus the per-beat values."""
    if peaks.size < 3:
        return np.nan, np.array([])
    rr = np.median(np.diff(peaks))
    half = int(round(rr / 2))
    if half < 3:
        return np.nan, np.array([])
    segs = []
    for p in peaks:
        a, b = p - half, p + half
        if a >= 0 and b <= xf.size:
            segs.append(xf[a:b])
    if len(segs) < 3:
        return np.nan, np.array([])
    segs = np.asarray(segs)
    tmpl = segs.mean(axis=0)
    tc = tmpl - tmpl.mean()
    sc = segs - segs.mean(axis=1, keepdims=True)
    r = (sc @ tc) / (np.sqrt((sc ** 2).sum(axis=1) * (tc ** 2).sum()) + 1e-12)
    return float(np.mean(r)), r


def window_sqi(ppg: np.ndarray, fs: float, beats: Beats, win_s: float = 10.0,
               step_s: float = 5.0) -> dict:
    """SQI on sliding windows. Returns window centres (s), sqi, ok flags, heart rate."""
    xf = bandpass(fill_gaps(ppg), 0.5, min(8.0, 0.45 * fs), fs)
    n = xf.size
    win, step = int(win_s * fs), int(step_s * fs)
    centres, sqi, ok, hr = [], [], [], []
    for s in range(0, max(1, n - win + 1), step):
        pk = beats.peaks[(beats.peaks >= s) & (beats.peaks < s + win)]
        q, _ = beat_template_sqi(xf, pk, fs)
        ibi = np.diff(pk) / fs
        plaus = ibi.size >= 2 and ibi.min() >= 0.27 and ibi.max() <= 2.0 and ibi.max() / ibi.min() <= 2.2
        centres.append((s + win / 2) / fs)
        sqi.append(q)
        ok.append(bool(plaus and np.isfinite(q) and q >= SQI_THRESHOLD))
        hr.append(60.0 / np.median(ibi) if ibi.size else np.nan)
    return {"t": np.asarray(centres), "sqi": np.asarray(sqi), "ok": np.asarray(ok), "hr": np.asarray(hr),
            "win_s": win_s, "step_s": step_s}


def fraction_ok(sq: dict, t0: float, t1: float) -> float:
    """Share of SQI windows whose centre falls in [t0, t1] that are acceptable."""
    m = (sq["t"] >= t0) & (sq["t"] <= t1)
    return float(np.mean(sq["ok"][m])) if m.any() else np.nan
