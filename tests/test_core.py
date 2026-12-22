"""Unit tests of the signal-processing core on signals with a known answer.
Run:  python -m pytest tests   (or: python tests/test_core.py)"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.beats import detect_beats, match_beats  # noqa: E402
from breathscope.features_resp import wavedec_db4, respiratory_features, approximate_entropy  # noqa: E402
from breathscope.rate import (rr_spectral, rr_peaks, breath_phases_extrema, summarise_phases, agreement,  # noqa: E402
                              ref_rr_from_breath_times, eval_window_ends)
from breathscope.prv import prv_features  # noqa: E402


def synthetic_ppg(fs=100.0, dur=120.0, hr=72.0, rr=15.0, seed=0):
    """Pulse train (Gaussian systolic + dicrotic bumps) with respiratory baseline,
    amplitude and frequency modulation."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    resp = np.sin(2 * np.pi * rr / 60 * t)
    inst_hr = hr / 60 * (1 + 0.04 * resp)
    phase = np.cumsum(inst_hr) / fs
    beat_t = np.interp(np.arange(1, int(phase[-1])), phase, t)
    x = np.zeros_like(t)
    for bt in beat_t:
        amp = 1 + 0.15 * np.interp(bt, t, resp)
        x += amp * np.exp(-((t - bt - 0.12) / 0.045) ** 2) + 0.35 * amp * np.exp(-((t - bt - 0.38) / 0.06) ** 2)
    x += 0.3 * resp + 0.02 * rng.standard_normal(t.size)
    return t, x, beat_t + 0.12


def test_beats_found():
    t, x, true_peaks = synthetic_ppg()
    b = detect_beats(x, 100.0)
    tp, fp, fn = match_beats(b.t_peaks, true_peaks, 0.15)
    assert tp / (tp + fn) > 0.98 and tp / (tp + fp) > 0.98


def test_rate_estimators():
    fs = 30.0
    t = np.arange(int(32 * fs)) / fs
    for rr in (6.0, 12.0, 24.0, 45.0):
        x = np.sin(2 * np.pi * rr / 60 * t)
        assert abs(rr_spectral(x, fs) - rr) < 0.5
        assert abs(rr_peaks(x, fs) - rr) < 1.0


def test_duty_cycle_known():
    fs, ti, te = 30.0, 1.5, 3.0              # duty 1/3, I:E 0.5
    cyc = np.concatenate([np.linspace(0, 1, int(ti * fs), endpoint=False), np.linspace(1, 0, int(te * fs), endpoint=False)])
    x = np.tile(cyc, 20)
    _, a, b = breath_phases_extrema(x, fs)
    m = summarise_phases(a, b)
    assert abs(m.duty_cycle - 1 / 3) < 0.03 and abs(m.ie_ratio - 0.5) < 0.05


def test_reference_rr_and_agreement():
    breaths = np.arange(0, 120, 4.0)          # 15 breaths/min
    ends = eval_window_ends(120.0)
    ref = ref_rr_from_breath_times(breaths, ends)
    assert np.allclose(ref[np.isfinite(ref)], 15.0)
    a = agreement(ref + 1.0, ref)
    assert abs(a["mae"] - 1.0) < 1e-9 and abs(a["bias"] - 1.0) < 1e-9 and a["coverage"] == 1.0


def test_dwt_against_pywavelets():
    try:
        import pywt
    except ImportError:
        return
    x = np.random.default_rng(1).standard_normal(1000)
    for a, b in zip(wavedec_db4(x, 4), pywt.wavedec(x, "db4", level=4, mode="symmetric")):
        assert np.allclose(a, b)


def test_features_and_apen():
    fs = 25.0
    t = np.arange(int(120 * fs)) / fs
    f = respiratory_features(np.sin(2 * np.pi * 0.25 * t), fs)
    assert abs(f["rr_bpm"] - 15.0) < 0.5 and abs(f["fft_dom_freq_hz"] - 0.25) < 0.01
    assert f["dwt_energy_A4"] > 0.9
    assert approximate_entropy(np.ones(50) + 1e-9 * np.arange(50)) < 0.2


def test_prv_basic():
    beats = np.cumsum(np.full(120, 0.8))      # 75 bpm, no variability
    f = prv_features(beats)
    assert abs(f["hr_mean_bpm"] - 75.0) < 0.1 and f["sdnn_ms"] < 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
