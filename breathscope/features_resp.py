"""
Multi-domain respiratory features - the pipeline of

  S. Wagh, C. J. Bethencourt Estrella, R. L. Rodriguez Exposito, R. I. Mokashi,
  "A Multi-Domain Feature Extraction Pipeline for Characterizing Respiratory Rhythm
  from Real Physiological Signals: Implementation on the BIDMC Dataset".

applied here to ANY respiratory waveform: the reference (impedance, belt, capnogram)
or a waveform reconstructed from PPG by one of the methods.

  preprocessing   gap filling + Savitzky-Golay smoothing (11 samples, order 2 at 125 Hz;
                  the window is scaled to the sampling rate)
  time domain     11 features from peak/trough cycles (Table 3 of the paper)
  spectral        FFT dominant frequency and period
  wavelet         4-level Daubechies-4 decomposition, relative energy of A4, D4..D1
  variability     continuous-wavelet (Morlet) instantaneous frequency spread, and the
                  autocorrelation periodicity (first peak lag and height)

Difference to the paper: the respiratory search band is 4-60 breaths/min (0.067-1 Hz)
instead of 0.1-0.5 Hz, so that fast paediatric breathing (CapnoBase) is not cut off.
"""
from __future__ import annotations

import numpy as np

from .rate import alternating_extrema
from .signals import fill_gaps, smooth_savgol, resample_to

DB4_LO = np.array([-0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
                   -0.02798376941698385, 0.6308807679295904, 0.7148465705525415, 0.23037781330885523])
DB4_HI = np.array([-0.23037781330885523, 0.7148465705525415, -0.6308807679295904, -0.02798376941698385,
                   0.18703481171888114, 0.030841381835986965, -0.032883011666982945, -0.010597401784997278])
BAND_HZ = (4.0 / 60.0, 1.0)

FEATURE_INFO = {
    "rr_bpm": ("Respiratory rate", "breaths/min", "mean of 60 / breath period"),
    "rr_variability_s": ("RR variability", "s", "SD of breath-to-breath intervals"),
    "tidal_volume_rel": ("Tidal volume (relative)", "a.u.", "mean peak-to-trough amplitude"),
    "minute_ventilation_rel": ("Minute ventilation (relative)", "a.u.", "RR x relative tidal volume"),
    "ie_ratio": ("I:E ratio", "-", "inspiratory / expiratory time"),
    "breath_regularity": ("Breath regularity", "0-1", "1 / (1 + SD of intervals)"),
    "resp_sd": ("Respiration SD", "a.u.", "SD of the waveform"),
    "cv_intervals": ("Coefficient of variation", "-", "SD / mean of breath intervals"),
    "apen_intervals": ("Approximate entropy", "-", "ApEn(m=2, r=0.2 SD) of breath intervals"),
    "stability_index": ("Respiratory stability index", "-", "mean / SD of breath intervals"),
    "n_cycles": ("Peak/trough count", "count", "number of detected breath cycles"),
    "fft_dom_freq_hz": ("FFT dominant frequency", "Hz", "largest spectral peak in 0.067-1 Hz"),
    "fft_dom_period_s": ("FFT dominant period", "s", "1 / dominant frequency"),
    "dwt_energy_A4": ("Wavelet energy A4", "share", "relative energy, db4 level-4 approximation"),
    "dwt_energy_D4": ("Wavelet energy D4", "share", "relative energy, level-4 detail"),
    "dwt_energy_D3": ("Wavelet energy D3", "share", "relative energy, level-3 detail"),
    "dwt_energy_D2": ("Wavelet energy D2", "share", "relative energy, level-2 detail"),
    "dwt_energy_D1": ("Wavelet energy D1", "share", "relative energy, level-1 detail"),
    "cwt_freq_sd_hz": ("CWT instantaneous-frequency SD", "Hz", "spread of the Morlet ridge frequency"),
    "cwt_period_sd_s": ("CWT instantaneous-period SD", "s", "spread of the Morlet ridge period"),
    "acf_peak_lag_s": ("Autocorrelation period", "s", "lag of the first autocorrelation peak"),
    "acf_peak_height": ("Autocorrelation strength", "-", "height of that peak (1 = perfectly periodic)"),
}


# ----------------------------------------------------------------------------- helpers

def dwt_db4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One level of the db4 DWT, identical to pywt.dwt(x, 'db4', mode='symmetric')."""
    F = DB4_LO.size
    ext = np.concatenate([x[:F - 1][::-1], x, x[::-1][:F - 1]])
    L = (x.size + F - 1) // 2
    a = np.convolve(ext, DB4_LO)[F::2][:L]
    d = np.convolve(ext, DB4_HI)[F::2][:L]
    return a, d


def wavedec_db4(x: np.ndarray, level: int = 4) -> list[np.ndarray]:
    """[A_level, D_level, ..., D1] like pywt.wavedec."""
    out = []
    a = np.asarray(x, dtype=np.float64)
    for _ in range(level):
        a, d = dwt_db4(a)
        out.insert(0, d)
    out.insert(0, a)
    return out


def approximate_entropy(u: np.ndarray, m: int = 2, r_frac: float = 0.2) -> float:
    u = np.asarray(u, dtype=np.float64)
    n = u.size
    if n < m + 2 or u.std() == 0:
        return np.nan
    r = r_frac * u.std()

    def phi(mm):
        x = np.lib.stride_tricks.sliding_window_view(u, mm)
        d = np.abs(x[:, None, :] - x[None, :, :]).max(axis=2)
        c = (d <= r).mean(axis=1)
        return np.mean(np.log(c))

    return float(phi(m) - phi(m + 1))


def morlet_ridge(x: np.ndarray, fs: float, fmin: float, fmax: float, n_freq: int = 60, w0: float = 6.0):
    """Instantaneous frequency (Hz) = frequency of the largest Morlet-CWT magnitude at
    each time (FFT implementation after Torrence & Compo, 1998)."""
    n = x.size
    xf = np.fft.fft(x - x.mean())
    k = 2 * np.pi * np.fft.fftfreq(n, 1.0 / fs)
    freqs = np.geomspace(fmin, fmax, n_freq)
    four = 4 * np.pi / (w0 + np.sqrt(2 + w0 ** 2))
    scales = 1.0 / (freqs * four)
    power = np.empty((freqs.size, n))
    for i, s in enumerate(scales):
        psi = np.pi ** -0.25 * np.exp(-0.5 * (s * k - w0) ** 2) * (k > 0) * np.sqrt(2 * np.pi * s * fs)
        power[i] = np.abs(np.fft.ifft(xf * psi)) ** 2
    # ignore the cone of influence: half a slowest period at each edge
    edge = int(min(n // 4, 0.5 / fmin * fs))
    ridge = freqs[np.argmax(power[:, edge:n - edge], axis=0)] if n - 2 * edge > 4 else freqs[np.argmax(power, axis=0)]
    return ridge, freqs, power


# ----------------------------------------------------------------------------- main entry

def respiratory_features(sig: np.ndarray, fs: float, rising: str = "inspiration") -> dict:
    """All multi-domain features of one respiratory waveform (any sampling rate)."""
    x = fill_gaps(sig)
    feats = {k: np.nan for k in FEATURE_INFO}
    if x.size < fs * 10 or np.allclose(x.std(), 0):
        return feats
    win = max(5, int(round(11 * fs / 125.0)) | 1)
    xs = smooth_savgol(x, win, 2)

    # ---- time domain (peak / trough cycles)
    pk, tr = alternating_extrema(xs, fs)
    t_pk = pk / fs
    T = np.diff(t_pk)
    T = T[(T > 60.0 / 60.0) & (T < 60.0 / 4.0)]          # plausible 4-60 bpm
    if T.size >= 2:
        sd_t = float(T.std(ddof=1))
        feats["rr_bpm"] = float(np.mean(60.0 / T))
        feats["rr_variability_s"] = sd_t
        feats["breath_regularity"] = 1.0 / (1.0 + sd_t)
        feats["cv_intervals"] = sd_t / T.mean()
        feats["stability_index"] = T.mean() / sd_t if sd_t > 0 else np.nan
        feats["apen_intervals"] = approximate_entropy(T) if T.size >= 6 else np.nan
    amps = []
    for p in pk:
        before = tr[tr < p]
        if before.size:
            amps.append(xs[p] - xs[before[-1]])
    if amps:
        feats["tidal_volume_rel"] = float(np.mean(amps))
        if np.isfinite(feats["rr_bpm"]):
            feats["minute_ventilation_rel"] = feats["rr_bpm"] * feats["tidal_volume_rel"]
    ti, te = [], []
    for j in range(tr.size - 1):
        inner = pk[(pk > tr[j]) & (pk < tr[j + 1])]
        if inner.size == 1:
            rise, fall = (inner[0] - tr[j]) / fs, (tr[j + 1] - inner[0]) / fs
            a, b = (rise, fall) if rising == "inspiration" else (fall, rise)
            if a > 0 and b > 0:
                ti.append(a)
                te.append(b)
    if ti:
        feats["ie_ratio"] = float(np.mean(np.asarray(ti) / np.asarray(te)))
    feats["resp_sd"] = float(xs.std())
    feats["n_cycles"] = int(min(pk.size, tr.size))

    # ---- spectral (FFT)
    xd = xs - xs.mean()
    nfft = int(2 ** np.ceil(np.log2(max(xd.size * 4, 4096))))
    p = np.abs(np.fft.rfft(xd * np.hanning(xd.size), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    m = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    if m.any():
        fd = float(f[m][np.argmax(p[m])])
        feats["fft_dom_freq_hz"] = fd
        feats["fft_dom_period_s"] = 1.0 / fd if fd > 0 else np.nan

    # ---- wavelet energies (db4, 4 levels) on the signal at its own rate
    coeffs = wavedec_db4(xd, 4)
    e = np.array([np.sum(c ** 2) for c in coeffs])
    if e.sum() > 0:
        e = e / e.sum()
        for name, v in zip(["A4", "D4", "D3", "D2", "D1"], e):
            feats[f"dwt_energy_{name}"] = float(v)

    # ---- temporal variability (CWT ridge) and autocorrelation, at 4 Hz
    x4 = resample_to(xd, fs, 4.0)
    if x4.size > 40:
        ridge, _, _ = morlet_ridge(x4, 4.0, BAND_HZ[0], BAND_HZ[1])
        feats["cwt_freq_sd_hz"] = float(np.std(ridge))
        feats["cwt_period_sd_s"] = float(np.std(1.0 / ridge))
        ac = np.correlate(x4, x4, "full")[x4.size - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(4.0 * 1.0), int(4.0 * 15.0)                 # lags 1-15 s
        seg = ac[lo:min(hi, ac.size - 1)]
        if seg.size > 3:
            from scipy.signal import find_peaks
            pks, _ = find_peaks(seg)
            if pks.size:
                j = pks[np.argmax(seg[pks])] if seg[pks].max() > 0 else pks[0]
                feats["acf_peak_lag_s"] = (j + lo) / 4.0
                feats["acf_peak_height"] = float(seg[j])
    return feats
