"""
Pulse-rate variability (PRV) features from PPG beat times.

PRV is measured on the pulse wave, so it is not identical to ECG heart-rate variability
(pulse transit time varies beat to beat); the review paper behind this project makes the
same point. Standard HRV definitions (Task Force, 1996) are used:
  time domain   mean IBI, mean HR, SDNN, RMSSD, SDSD, pNN50, CV
  frequency     LF 0.04-0.15 Hz, HF 0.15-0.40 Hz, LF/HF, normalised units (IBI resampled at 4 Hz)
  non-linear    Poincare SD1, SD2, SD1/SD2
Implausible intervals (outside 0.3-2.0 s, or > 20 % away from the local median) are removed.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

PRV_INFO = {
    "ibi_mean_ms": ("Mean inter-beat interval", "ms"),
    "hr_mean_bpm": ("Mean pulse rate", "beats/min"),
    "sdnn_ms": ("SDNN", "ms"),
    "rmssd_ms": ("RMSSD", "ms"),
    "sdsd_ms": ("SDSD", "ms"),
    "pnn50": ("pNN50", "share"),
    "cv_ibi": ("CV of IBI", "-"),
    "lf_ms2": ("LF power", "ms^2"),
    "hf_ms2": ("HF power", "ms^2"),
    "lf_hf": ("LF/HF", "-"),
    "lf_nu": ("LF (normalised)", "-"),
    "hf_nu": ("HF (normalised)", "-"),
    "sd1_ms": ("Poincare SD1", "ms"),
    "sd2_ms": ("Poincare SD2", "ms"),
    "sd1_sd2": ("SD1/SD2", "-"),
}


def clean_ibi(t_peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(time of each interval end, interval in s) after removing implausible intervals."""
    t = np.asarray(t_peaks, dtype=float)
    if t.size < 3:
        return np.array([]), np.array([])
    ibi = np.diff(t)
    te = t[1:]
    ok = (ibi >= 0.3) & (ibi <= 2.0)
    if ok.sum() >= 5:
        med = np.array([np.median(ibi[max(0, i - 5):i + 6]) for i in range(ibi.size)])
        ok &= np.abs(ibi - med) <= 0.2 * med
    return te[ok], ibi[ok]


def prv_features(t_peaks: np.ndarray, t0: float | None = None, t1: float | None = None) -> dict:
    feats = {k: np.nan for k in PRV_INFO}
    t = np.asarray(t_peaks, dtype=float)
    if t0 is not None:
        t = t[(t >= t0) & (t <= t1)]
    te, ibi = clean_ibi(t)
    if ibi.size < 5:
        return feats
    ms = ibi * 1000.0
    d = np.diff(ms)
    # successive differences only between intervals that were adjacent before cleaning
    adj = np.isclose(np.diff(te), ibi[1:], atol=1e-6) if te.size > 1 else np.array([], bool)
    d = d[adj] if adj.size == d.size and adj.any() else d
    feats.update({
        "ibi_mean_ms": float(ms.mean()), "hr_mean_bpm": float(60000.0 / ms.mean()),
        "sdnn_ms": float(ms.std(ddof=1)), "cv_ibi": float(ms.std(ddof=1) / ms.mean()),
    })
    if d.size >= 2:
        feats.update({"rmssd_ms": float(np.sqrt(np.mean(d ** 2))), "sdsd_ms": float(d.std(ddof=1)),
                      "pnn50": float(np.mean(np.abs(d) > 50.0))})
        sd1 = np.sqrt(0.5) * d.std(ddof=1)
        sd2_sq = 2 * ms.std(ddof=1) ** 2 - sd1 ** 2
        sd2 = np.sqrt(sd2_sq) if sd2_sq > 0 else np.nan
        feats.update({"sd1_ms": float(sd1), "sd2_ms": float(sd2),
                      "sd1_sd2": float(sd1 / sd2) if np.isfinite(sd2) and sd2 > 0 else np.nan})
    # spectral, IBI resampled at 4 Hz
    if te[-1] - te[0] >= 30.0:
        tt = np.arange(te[0], te[-1], 0.25)
        u = np.interp(tt, te, ms)
        u = u - u.mean()
        f, p = welch(u, fs=4.0, nperseg=min(u.size, 256))
        lf_m = (f >= 0.04) & (f < 0.15)
        hf_m = (f >= 0.15) & (f < 0.40)
        df = f[1] - f[0]
        lf, hf = float(p[lf_m].sum() * df), float(p[hf_m].sum() * df)
        feats.update({"lf_ms2": lf, "hf_ms2": hf, "lf_hf": lf / hf if hf > 0 else np.nan,
                      "lf_nu": lf / (lf + hf) if lf + hf > 0 else np.nan,
                      "hf_nu": hf / (lf + hf) if lf + hf > 0 else np.nan})
    return feats
