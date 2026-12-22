"""
Respiratory rate (RR), breath timing and agreement statistics.

Conventions (kept from the July 2026 metrics module):
  * RR is never estimated inside a 9.6 s model window; the reconstructed waveform is
    stitched and RR is estimated over 32 s windows moved in 3 s steps (the window grid
    of the official CapnoBase Smart-Fusion results, Karlen et al. 2013).
  * the search band is 4-60 breaths/min (paediatric CapnoBase cases reach ~45 bpm).
  * duty cycle = Ti / (Ti + Te), I:E = Ti / Te.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal import find_peaks, detrend

RR_BAND = (4.0, 60.0)          # breaths per minute
EVAL_WIN_S = 32.0
EVAL_STEP_S = 3.0


# ----------------------------------------------------------------------------- window grid

def eval_window_ends(duration_s: float, win_s: float = EVAL_WIN_S, step_s: float = EVAL_STEP_S) -> np.ndarray:
    """End times of the evaluation windows (32, 35, 38, ... s)."""
    if duration_s < win_s:
        return np.array([])
    return np.arange(win_s, duration_s + 1e-9, step_s)


# ----------------------------------------------------------------------------- RR estimators

def rr_spectral(x: np.ndarray, fs: float, band: tuple[float, float] = RR_BAND, nfft_min: int = 8192) -> float:
    """Frequency of the largest spectral peak in the respiratory band (Hann window,
    zero-padded FFT), in breaths/min."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 8 or not np.isfinite(x).all() or np.allclose(x.std(), 0):
        return np.nan
    x = detrend(x) * np.hanning(x.size)
    nfft = int(max(nfft_min, 2 ** int(np.ceil(np.log2(x.size * 4)))))
    p = np.abs(np.fft.rfft(x, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs) * 60.0
    m = (f >= band[0]) & (f <= band[1])
    if not m.any() or p[m].max() <= 0:
        return np.nan
    return float(f[m][np.argmax(p[m])])


def rr_peaks(x: np.ndarray, fs: float, band: tuple[float, float] = RR_BAND, prominence_frac: float = 0.15) -> float:
    """Peak counting: 60 / median breath interval (minimum distance set by the band's upper
    limit, prominence 15% of the 5-95 percentile range)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 4 or np.allclose(x.std(), 0):
        return np.nan
    dist = max(1, int(round(60.0 / band[1] * fs)))
    prom = prominence_frac * (np.percentile(x, 95) - np.percentile(x, 5))
    pk, _ = find_peaks(x, distance=dist, prominence=max(prom, 1e-12))
    if pk.size < 2:
        return np.nan
    rr = 60.0 / np.median(np.diff(pk) / fs)
    return float(rr) if band[0] <= rr <= band[1] else np.nan


def rr_series_from_waveform(sig: np.ndarray, fs: float, ends: np.ndarray, method: str = "spectral",
                            win_s: float = EVAL_WIN_S) -> np.ndarray:
    fn = rr_spectral if method == "spectral" else rr_peaks
    out = np.full(ends.size, np.nan)
    n = int(round(win_s * fs))
    for i, e in enumerate(ends):
        b = int(round(e * fs))
        a = b - n
        if a >= 0 and b <= sig.size:
            out[i] = fn(sig[a:b], fs)
    return out


def rr_spectral_irregular(t: np.ndarray, v: np.ndarray, t0: float, t1: float, fs_i: float = 4.0,
                          band: tuple[float, float] = RR_BAND) -> float:
    """RR from a beat-by-beat modulation series (irregular times) inside [t0, t1]:
    linear interpolation at 4 Hz, then the spectral peak (as in Karlen et al., 2013)."""
    m = (t >= t0 - 2.0) & (t <= t1 + 2.0)
    if m.sum() < 6:
        return np.nan
    tt = np.arange(t0, t1, 1.0 / fs_i)
    vv = np.interp(tt, t[m], v[m])
    return rr_spectral(vv, fs_i, band)


# ----------------------------------------------------------------------------- reference RR

def ref_rr_from_breath_times(breaths: np.ndarray, ends: np.ndarray, win_s: float = EVAL_WIN_S) -> np.ndarray:
    """Mean instantaneous RR of the breath intervals that lie completely inside each window."""
    breaths = np.sort(np.asarray(breaths, dtype=float))
    out = np.full(ends.size, np.nan)
    for i, e in enumerate(ends):
        b = breaths[(breaths >= e - win_s) & (breaths <= e)]
        d = np.diff(b)
        d = d[d > 0.5]                      # duplicate / implausibly close marks are ignored
        if d.size >= 1:
            out[i] = float(np.mean(60.0 / d))
    return out


def ref_rr_from_rr_trace(rr_t: np.ndarray, rr: np.ndarray, ends: np.ndarray, win_s: float = EVAL_WIN_S) -> np.ndarray:
    """Mean of a reference instantaneous-RR trace (e.g. CapnoBase rr_co2) inside each window."""
    out = np.full(ends.size, np.nan)
    for i, e in enumerate(ends):
        m = (rr_t > e - win_s) & (rr_t <= e)
        if m.sum() >= 1:
            out[i] = float(np.mean(rr[m]))
    return out


# ----------------------------------------------------------------------------- breath timing

@dataclass
class Morphology:
    n_breaths: int
    duty_cycle: float        # mean Ti / Ttot
    duty_cycle_sd: float
    ie_ratio: float          # median Ti / Te
    ti_s: float
    te_s: float
    ttot_s: float


EMPTY = Morphology(0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)


def alternating_extrema(x: np.ndarray, fs: float, max_rr: float = RR_BAND[1],
                        prominence_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Peaks and troughs that strictly alternate (largest extremum kept in each run)."""
    x = np.asarray(x, dtype=np.float64)
    span = np.percentile(x, 95) - np.percentile(x, 5)
    prom = max(prominence_frac * span, 1e-12)
    dist = max(1, int(round(60.0 / max_rr * fs)))
    pk, _ = find_peaks(x, distance=dist, prominence=prom)
    tr, _ = find_peaks(-x, distance=dist, prominence=prom)
    if pk.size == 0 or tr.size == 0:
        return np.array([], int), np.array([], int)
    marks = sorted([(i, 1) for i in pk] + [(i, -1) for i in tr])
    cleaned = [marks[0]]
    for idx, kind in marks[1:]:
        pidx, pkind = cleaned[-1]
        if kind != pkind:
            cleaned.append((idx, kind))
        elif (x[idx] > x[pidx]) if kind == 1 else (x[idx] < x[pidx]):
            cleaned[-1] = (idx, kind)
    return (np.array([i for i, k in cleaned if k == 1], dtype=int),
            np.array([i for i, k in cleaned if k == -1], dtype=int))


def breath_phases_extrema(x: np.ndarray, fs: float, rising: str = "inspiration") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-breath (start time, Ti, Te) from trough-peak-trough cycles of a volume-like
    waveform. rising='inspiration' (impedance, belt, model output): trough->peak = Ti."""
    pk, tr = alternating_extrema(x, fs)
    starts, ti, te = [], [], []
    for j in range(tr.size - 1):
        t0, t1 = tr[j], tr[j + 1]
        inner = pk[(pk > t0) & (pk < t1)]
        if inner.size != 1:
            continue
        rise, fall = (inner[0] - t0) / fs, (t1 - inner[0]) / fs
        if rise <= 0 or fall <= 0:
            continue
        a, b = (rise, fall) if rising == "inspiration" else (fall, rise)
        starts.append(t0 / fs)
        ti.append(a)
        te.append(b)
    return np.asarray(starts), np.asarray(ti), np.asarray(te)


def breath_phases_labels(insp: np.ndarray, exp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-breath (start, Ti, Te) from expert inspiration / expiration start marks."""
    insp = np.sort(np.asarray(insp, float))
    exp = np.sort(np.asarray(exp, float))
    starts, ti, te = [], [], []
    for k in range(insp.size - 1):
        e = exp[(exp > insp[k]) & (exp < insp[k + 1])]
        if e.size != 1:
            continue
        starts.append(insp[k])
        ti.append(e[0] - insp[k])
        te.append(insp[k + 1] - e[0])
    return np.asarray(starts), np.asarray(ti), np.asarray(te)


def summarise_phases(ti: np.ndarray, te: np.ndarray) -> Morphology:
    ok = (ti > 0) & (te > 0)
    ti, te = ti[ok], te[ok]
    if ti.size == 0:
        return EMPTY
    tot = ti + te
    duty = ti / tot
    return Morphology(int(ti.size), float(duty.mean()), float(duty.std()), float(np.median(ti / te)),
                      float(ti.mean()), float(te.mean()), float(tot.mean()))


def morphology_dict(m: Morphology) -> dict:
    return asdict(m)


# ----------------------------------------------------------------------------- agreement

def agreement(est: np.ndarray, ref: np.ndarray) -> dict:
    """MAE, RMSE, bias and 95 % limits of agreement (Bland-Altman) on paired windows,
    plus coverage (share of windows with an estimate)."""
    est = np.asarray(est, float)
    ref = np.asarray(ref, float)
    have_ref = np.isfinite(ref)
    ok = have_ref & np.isfinite(est)
    out = {"n_windows": int(have_ref.sum()), "n_estimates": int(ok.sum()),
           "coverage": float(ok.sum() / max(1, have_ref.sum()))}
    if ok.sum() == 0:
        out.update({"mae": np.nan, "rmse": np.nan, "bias": np.nan, "loa_low": np.nan, "loa_high": np.nan,
                    "within_2bpm": np.nan, "r": np.nan})
        return out
    err = est[ok] - ref[ok]
    sd = err.std(ddof=1) if err.size > 1 else 0.0
    r = float(np.corrcoef(est[ok], ref[ok])[0, 1]) if ok.sum() > 2 and np.std(ref[ok]) > 0 and np.std(est[ok]) > 0 else np.nan
    out.update({"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                "bias": float(err.mean()), "loa_low": float(err.mean() - 1.96 * sd),
                "loa_high": float(err.mean() + 1.96 * sd), "within_2bpm": float(np.mean(np.abs(err) <= 2.0)),
                "r": r})
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])
