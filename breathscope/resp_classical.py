"""
Method 1 - Classical respiratory-modulation fusion (Karlen et al., 2013, IEEE TBME;
also one of the algorithm families of the RRest toolbox, Charlton et al. 2016).

The PPG is modulated by breathing in three ways:
  RIIV  respiratory-induced intensity variation  (baseline / peak height)
  RIAV  respiratory-induced amplitude variation  (pulse amplitude)
  RIFV  respiratory-induced frequency variation  (inter-beat interval, i.e. RSA)
Each beat-by-beat series is interpolated at 4 Hz and its spectral peak inside a 32 s
window gives one RR estimate. Smart Fusion: if the three estimates agree (standard
deviation <= 4 breaths/min) their mean is reported, otherwise the window is left empty.
"""
from __future__ import annotations

import numpy as np

from .beats import Beats, detect_beats, beat_values
from .rate import EVAL_WIN_S
from .signals import bandpass, zscore

SF_MAX_SD = 4.0     # breaths/min, Karlen et al. (2013)

# sign of each modulation relative to the (polarity-harmonised) BIDMC breathing reference,
# measured on the training records only (scripts/fit_m1_signs.py -> models/m1_signs.json)
def _load_signs() -> dict:
    import json
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "m1_signs.json")
    try:
        return json.load(open(p))["signs"]
    except (OSError, KeyError, ValueError):
        return {"riiv": 1.0, "riav": 1.0, "rifv": 1.0}


DEFAULT_SIGNS = _load_signs()


def modulation_series(ppg: np.ndarray, fs: float, beats: Beats | None = None) -> dict:
    beats = beats if beats is not None else detect_beats(ppg, fs)
    bv = beat_values(ppg, fs, beats)
    return {"riiv": (bv["t"], bv["riiv"]), "riav": (bv["t"], bv["riav"]),
            "rifv": (bv["rifv_t"], bv["rifv"]), "beats": beats}


FS_MOD = 4.0          # modulation series are resampled at 4 Hz
MOD_BAND = (0.067, 1.0)   # 4-60 breaths/min, applied before the window FFT (as in RRest);
                          # chosen on BIDMC (training data): it stops slow trends and Mayer-wave
                          # drift from leaking into the lowest respiratory bins


def uniform_modulation(t: np.ndarray, v: np.ndarray, t_end: float) -> np.ndarray:
    """Beat-by-beat series -> 4 Hz uniform series, band-passed to the respiratory band."""
    tt = np.arange(0.0, t_end, 1.0 / FS_MOD)
    if t.size < 4:
        return np.full(tt.size, np.nan)
    u = np.interp(tt, t, v)
    try:
        return bandpass(u, MOD_BAND[0], MOD_BAND[1], FS_MOD, order=2)
    except ValueError:
        return u - u.mean()


def smart_fusion_rr(series: dict, ends: np.ndarray, win_s: float = EVAL_WIN_S) -> dict:
    from .rate import rr_spectral
    out = {k: np.full(ends.size, np.nan) for k in ("riiv", "riav", "rifv", "fusion", "smart_fusion")}
    t_end = float(ends.max()) + 1.0 if ends.size else 0.0
    uni = {k: uniform_modulation(series[k][0], series[k][1], t_end) for k in ("riiv", "riav", "rifv")}
    n = int(round(win_s * FS_MOD))
    for i, e in enumerate(ends):
        est = []
        b = int(round(e * FS_MOD))
        for k in ("riiv", "riav", "rifv"):
            seg = uni[k][max(0, b - n):b]
            out[k][i] = rr_spectral(seg, FS_MOD) if seg.size >= n - 1 and np.isfinite(seg).all() else np.nan
            est.append(out[k][i])
        est = np.asarray(est)
        if np.isfinite(est).all():
            out["fusion"][i] = est.mean()
            if est.std() <= SF_MAX_SD:
                out["smart_fusion"][i] = est.mean()
    return out


def modulation_waveforms(series: dict, fs_out: float, n_out: int, signs: dict | None = None,
                         band: tuple[float, float] = (0.067, 1.0)) -> dict:
    """Uniformly sampled, band-passed, z-scored modulation waveforms (for display and for
    breath-timing analysis), plus their sign-aligned average ('fused')."""
    signs = signs or DEFAULT_SIGNS
    t_out = np.arange(n_out) / fs_out
    wav = {}
    for k in ("riiv", "riav", "rifv"):
        t, v = series[k]
        if t.size < 4:
            wav[k] = np.zeros(n_out)
            continue
        u = np.interp(t_out, t, v)
        try:
            u = bandpass(u, band[0], band[1], fs_out, order=2)
        except ValueError:
            pass
        wav[k] = signs.get(k, 1.0) * zscore(u)
    wav["fused"] = zscore(np.mean([wav["riiv"], wav["riav"], wav["rifv"]], axis=0))
    return wav
