"""
Stress analysis & detection (box at the bottom of the proposed-model diagram).

Windows of 60 s (15 s step). Features per window:
  prv_*   pulse-rate variability from the PPG beats            (always available)
  resp_*  breathing from a respiration method: rate, rate variability, regularity,
          I:E, breath-interval CV, approximate entropy        (PPG-derived, or the chest
          belt as an oracle when evaluating)
  eda_*, temp_*, acc_*  other wrist channels                    (when the device has them)
Labels (WESAD protocol): 1 baseline, 2 stress (TSST), 3 amusement; the binary task is
stress vs non-stress (baseline + amusement), as in Schmidt et al. (2018).

The classifier is re-fitted from the saved feature table when the app starts (a few
seconds), so no pickled scikit-learn model has to match the installed version.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .features_resp import respiratory_features
from .prv import prv_features
from .signals import lowpass

WIN_S = 60.0
STEP_S = 15.0
LABEL_NAMES = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
RESP_KEYS = {"rr_bpm": "resp_rate", "rr_variability_s": "resp_interval_sd", "breath_regularity": "resp_regularity",
             "cv_intervals": "resp_interval_cv", "ie_ratio": "resp_ie", "apen_intervals": "resp_apen"}


def window_starts(duration: float, win: float = WIN_S, step: float = STEP_S) -> np.ndarray:
    if duration < win:
        return np.array([])
    return np.arange(0.0, duration - win + 1e-9, step)


def resp_features(wave: np.ndarray | None, fs: float, t0: float, t1: float, rr_t=None, rr=None, prefix="resp") -> dict:
    out = {}
    if wave is not None:
        a, b = int(t0 * fs), int(t1 * fs)
        f = respiratory_features(wave[a:b], fs)
        for k, name in RESP_KEYS.items():
            out[name.replace("resp", prefix, 1)] = f[k]
        seg = wave[a:b]
        out[f"{prefix}_amp_cv"] = float(np.std(np.abs(seg)) / (np.mean(np.abs(seg)) + 1e-9))
    if rr is not None:
        m = (rr_t >= t0 + 32.0 - 1e-6) & (rr_t <= t1 + 1e-6)
        v = rr[m]
        out[f"{prefix}_rate_est"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out[f"{prefix}_rate_est_sd"] = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else np.nan
    return out


def eda_features(eda: np.ndarray, fs: float, t0: float, t1: float) -> dict:
    a, b = int(t0 * fs), int(t1 * fs)
    x = eda[a:b]
    if x.size < 8:
        return {}
    t = np.arange(x.size) / fs
    slope = float(np.polyfit(t, x, 1)[0])
    smooth = lowpass(x, 1.0, fs, order=2) if fs > 2.5 else x
    tonic = pd.Series(smooth).rolling(int(8 * fs) | 1, center=True, min_periods=1).median().to_numpy()
    phasic = smooth - tonic
    pk, prop = find_peaks(phasic, prominence=0.01)
    return {"eda_mean": float(x.mean()), "eda_sd": float(x.std()), "eda_slope": slope, "eda_range": float(x.max() - x.min()),
            "eda_scr_count": float(pk.size), "eda_scr_amp": float(prop["prominences"].mean()) if pk.size else 0.0,
            "eda_tonic_mean": float(tonic.mean())}


def temp_features(temp: np.ndarray, fs: float, t0: float, t1: float) -> dict:
    a, b = int(t0 * fs), int(t1 * fs)
    x = temp[a:b]
    if x.size < 8:
        return {}
    t = np.arange(x.size) / fs
    return {"temp_mean": float(x.mean()), "temp_sd": float(x.std()), "temp_slope": float(np.polyfit(t, x, 1)[0])}


def acc_features(acc: np.ndarray, fs: float, t0: float, t1: float) -> dict:
    a, b = int(t0 * fs), int(t1 * fs)
    x = acc[a:b]
    if x.ndim == 2:
        mag = np.sqrt((x.astype(float) ** 2).sum(axis=1)) / 64.0          # E4 units: 1/64 g
    else:
        mag = x.astype(float)
    if mag.size < 8:
        return {}
    return {"acc_mean": float(mag.mean()), "acc_sd": float(mag.std()),
            "acc_p95": float(np.percentile(np.abs(mag - np.median(mag)), 95))}


def window_label(labels_t: np.ndarray, labels_y: np.ndarray, t0: float, t1: float, purity: float = 0.9) -> int:
    m = (labels_t >= t0) & (labels_t < t1)
    if not m.any():
        return 0
    vals, counts = np.unique(labels_y[m], return_counts=True)
    j = np.argmax(counts)
    return int(vals[j]) if counts[j] / counts.sum() >= purity else 0


def feature_table(sh, outputs: dict, resp_keys=("m1", "m2", "m4"), extra: dict | None = None,
                  ref_resp: tuple | None = None, starts: np.ndarray | None = None) -> pd.DataFrame:
    """One row per 60 s window: PRV + breathing from each method in `resp_keys`
    (columns prefixed m1_/m2_/m4_), the chest belt (belt_) and other channels."""
    starts = window_starts(sh.duration) if starts is None else starts
    rows = []
    tpk = sh.beats.t_peaks
    for t0 in starts:
        t1 = t0 + WIN_S
        r = {"t0": t0, "t1": t1}
        r.update({f"prv_{k}": v for k, v in prv_features(tpk, t0, t1).items()})
        m = (sh.sqi["t"] >= t0) & (sh.sqi["t"] <= t1)
        r["ppg_quality_ok"] = float(np.mean(sh.sqi["ok"][m])) if m.any() else np.nan
        for k in resp_keys:
            o = outputs.get(k)
            if o is not None:
                r.update(resp_features(o.waveform, 30.0, t0, t1, sh.ends, o.rr, prefix=k))
        if ref_resp is not None:
            r.update(resp_features(ref_resp[0], ref_resp[1], t0, t1, prefix="belt"))
        for k, (sig, fs) in (extra or {}).items():
            fn = {"eda": eda_features, "temp": temp_features, "acc": acc_features}[k]
            r.update(fn(sig, fs, t0, t1))
        rows.append(r)
    return pd.DataFrame(rows)


FEATURE_SETS = {
    "PRV only": ["prv_"],
    "PRV + breathing (M1 Smart Fusion)": ["prv_", "m1_"],
    "PRV + breathing (M2 CorrEncoder)": ["prv_", "m2_"],
    "PRV + breathing (M4 proposed)": ["prv_", "m4_"],
    "PRV + chest-belt breathing (oracle)": ["prv_", "belt_"],
    "Wrist EDA + TEMP + ACC (no PPG)": ["eda_", "temp_", "acc_"],
    "PRV + M4 breathing + EDA + TEMP + ACC": ["prv_", "m4_", "eda_", "temp_", "acc_"],
}


def columns_for(df: pd.DataFrame, prefixes: list[str]) -> list[str]:
    return [c for c in df.columns if any(c.startswith(p) for p in prefixes)]


def make_classifier(kind: str = "rf", seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                    random_state=seed, n_jobs=1))
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    raise ValueError(kind)


def subject_normalise(df: pd.DataFrame, cols: list[str], group: str = "subject") -> pd.DataFrame:
    """Label-free per-subject z-scoring (uses only the subject's own feature values)."""
    out = df.copy()
    g = out.groupby(group)[cols]
    out[cols] = (out[cols] - g.transform("median")) / (g.transform("std") + 1e-9)
    return out
