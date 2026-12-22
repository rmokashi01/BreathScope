"""
The four methods of the proposed framework and the shared analysis pipeline.

  Method 1  Smart Fusion of RIIV / RIAV / RIFV          (Karlen et al., 2013)        classical
  Method 2  CorrEncoder, official architecture           (Davies & Mandic, 2023)      deep learning
  Method 3  RRWaveNet, official architecture             (Osathitporn et al., 2023)   deep learning, rate only
  Method 4  Quality-aware modulation CorrEncoder          (this work, R. I. Mokashi)   proposed, always on

All learned models were trained on BIDMC only. Every method is evaluated on the same
32 s / 3 s window grid, so their numbers are directly comparable.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from .beats import Beats, detect_beats
from .features_resp import respiratory_features
from .inputs import channels_30hz, ppg_50hz, stack_windows, window_starts, FS_MODEL, WIN, FS_RRW, RRW_WIN_S
from .quality import window_sqi
from .rate import (EVAL_WIN_S, eval_window_ends, rr_series_from_waveform, breath_phases_extrema,
                   summarise_phases, Morphology, RR_BAND)
from .resp_classical import modulation_series, smart_fusion_rr, modulation_waveforms
from .resp_deep import load_model
from .signals import bandpass, fill_gaps, zscore

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(os.path.dirname(HERE), "models")
POST_BAND = (0.05, 1.0)          # post-filter of reconstructed waveforms (keeps up to 60 bpm)

METHOD_INFO = {
    "m1": {
        "short": "Smart Fusion",
        "title": "Method 1 - Respiratory modulation Smart Fusion",
        "kind": "Classical signal processing",
        "reference": "W. Karlen, S. Raman, J. M. Ansermino, G. A. Dumont, \"Multiparameter respiratory rate "
                     "estimation from the photoplethysmogram,\" IEEE Trans. Biomed. Eng., vol. 60, no. 7, "
                     "pp. 1946-1953, 2013.",
        "code": "RRest toolbox - github.com/peterhcharlton/RRest (Charlton et al.)",
        "idea": "Breathing modulates the PPG in three ways: baseline (RIIV), pulse amplitude (RIAV) and pulse "
                "rate (RIFV). Each is turned into a breathing rate; the three are averaged only when they agree "
                "within 4 breaths/min, otherwise the window is rejected.",
        "gives": ["Three modulation waveforms (RIIV, RIAV, RIFV)", "Respiratory rate every 3 s (32 s windows)",
                  "Agreement flag (windows where the three disagree are left empty)"],
        "files": ["waveform.csv - time, RIIV, RIAV, RIFV and their average",
                  "rr.csv - window end time, RR from each modulation, fused RR",
                  "features.csv - multi-domain breathing features", "plot.png - overview figure"],
        "strengths": "No training data needed; transparent; reference method of the CapnoBase benchmark.",
        "limits": "Needs clean beats; rejects many windows; modulations do not reproduce breath shape.",
    },
    "m2": {
        "short": "CorrEncoder",
        "title": "Method 2 - CorrEncoder (official architecture)",
        "kind": "Deep learning - waveform reconstruction",
        "reference": "H. J. Davies, D. P. Mandic, \"Rapid extraction of respiratory waveforms from "
                     "photoplethysmography: A deep corr-encoder approach,\" Biomed. Signal Process. Control, "
                     "vol. 85, 104992, 2023.",
        "code": "github.com/harryjdavies/correncoder_ppg_respiration (architecture and training settings copied)",
        "idea": "A small 1-D convolutional encoder-decoder (kernels 5 s, 2.5 s and 1.7 s long) maps a 9.6 s PPG "
                "window to a 9.6 s respiration window. Windows are stitched and the breathing rate is read from "
                "the spectrum.",
        "gives": ["Respiratory waveform (30 Hz)", "Respiratory rate every 3 s", "Breath timing (Ti, Te, I:E)"],
        "files": ["waveform.csv - time, reconstructed respiration", "rr.csv - window end time, RR",
                  "features.csv - multi-domain breathing features", "plot.png - overview figure"],
        "strengths": "Produces a full breathing waveform; very fast (18 k parameters).",
        "limits": "Trained here on BIDMC impedance; plain MSE training; no signal-quality awareness.",
    },
    "m3": {
        "short": "RRWaveNet",
        "title": "Method 3 - RRWaveNet (official architecture)",
        "kind": "Deep learning - direct rate regression",
        "reference": "P. Osathitporn et al., \"RRWaveNet: A compact end-to-end multiscale residual CNN for robust "
                     "PPG respiratory rate estimation,\" IEEE Internet Things J., vol. 10, no. 18, "
                     "pp. 15943-15952, 2023.",
        "code": "github.com/IoBT-VISTEC/RRWaveNet (Keras model ported layer by layer to PyTorch)",
        "idea": "Three parallel multiscale convolutions followed by eight dense residual blocks regress the "
                "breathing rate of a 16 s PPG window directly, without reconstructing a waveform.",
        "gives": ["Respiratory rate every 3 s (16 s model windows averaged inside each 32 s window)"],
        "files": ["rr.csv - window end time, RR", "plot.png - overview figure"],
        "strengths": "Strong published accuracy; no hand-crafted features.",
        "limits": "No waveform (no breath timing, no I:E); 6.9 M parameters; a black box.",
    },
    "m4": {
        "short": "Rehan (proposed)",
        "title": "Method 4 - Quality-aware modulation CorrEncoder (proposed, R. I. Mokashi)",
        "kind": "Proposed: physiology-informed deep learning with a signal-quality gate",
        "reference": "R. I. Mokashi, M.Tech dissertation, Government College of Engineering, Karad (2026).",
        "code": "This project (breathscope/, scripts/train_correncoder.py --method m4)",
        "idea": "The CorrEncoder is fed the PPG together with its three respiratory modulations (RIIV, RIAV, "
                "RIFV) as extra input channels. It is trained on a polarity-harmonised breathing reference with a "
                "correlation loss plus a smoothness penalty and physiology-consistent time-scale augmentation (heart "
                "and breathing rate stretched together). The rate is read from the reconstructed waveform, and "
                "windows whose PPG fails the quality check are left unanswered; this rule was chosen on BIDMC "
                "cross-validation from four candidate fusion rules.",
        "gives": ["Respiratory waveform (30 Hz)", "Quality-aware respiratory rate every 3 s",
                  "Breath timing (Ti, Te, duty cycle, I:E)", "Signal-quality flags",
                  "Multi-domain breathing features (Wagh et al. pipeline)"],
        "files": ["waveform.csv - time, reconstructed respiration", "rr.csv - window end time, RR, quality",
                  "breaths.csv - every detected breath with Ti, Te, I:E", "features.csv - multi-domain features",
                  "plot.png - overview figure"],
        "strengths": "Waveform + rate + timing + quality in one method; designed for cross-dataset robustness.",
        "limits": "Still trained on one dataset (BIDMC); duty cycle from PPG remains hard for every method.",
    },
}


def m4_config() -> dict:
    p = os.path.join(MODELS_DIR, "m4_config.json")
    if os.path.exists(p):
        return json.load(open(p))
    return {"fusion": "dl_only", "sqi_min_ok": 0.0}


# ----------------------------------------------------------------------------- containers

@dataclass
class Shared:
    fs: float
    duration: float
    ppg: np.ndarray
    ppg_filt: np.ndarray
    beats: Beats
    sqi: dict
    ch30: dict
    ends: np.ndarray
    sqi_ok_frac: np.ndarray
    series: dict


@dataclass
class MethodOutput:
    key: str
    waveform: np.ndarray | None          # 30 Hz, z-scored, inspiration upwards
    rr: np.ndarray                       # one value per evaluation window (NaN = no estimate)
    rr_parts: dict = field(default_factory=dict)
    morph: Morphology | None = None
    breaths: dict | None = None          # per-breath start, Ti, Te
    features: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    notes: list = field(default_factory=list)


class ModelBank:
    """Lazy loader of the trained networks ('final' = trained on all BIDMC records,
    ('fold', k) = the cross-validation model that did not see fold k)."""

    def __init__(self, models_dir: str = MODELS_DIR):
        self.dir = models_dir
        self._cache = {}

    def get(self, key: str, variant="final"):
        tag = {"m2": "m2_official", "m4": "m4_proposed"}.get(key)
        if key == "m3":
            name, kind = "m3_rrwavenet_bidmc", "rrwavenet"
        else:
            suffix = "final" if variant == "final" else f"fold{variant[1]}"
            name, kind = f"{tag}_{suffix}", ("official" if key == "m2" else "rehan")
        if self._cache.get(name) is None:            # missing files are looked for again next time
            path = os.path.join(self.dir, name + ".npz")
            self._cache[name] = load_model(self.dir, name, kind) if os.path.exists(path) else None
        return self._cache[name]

    def available(self, key: str) -> bool:
        if key == "m1":
            return True
        return self.get(key) is not None


# ----------------------------------------------------------------------------- shared stage

def prepare(ppg: np.ndarray, fs: float, ends: np.ndarray | None = None) -> Shared:
    x = fill_gaps(ppg)
    beats = detect_beats(x, fs)
    sq = window_sqi(x, fs, beats)
    ch = channels_30hz(x, fs, beats)
    dur = x.size / fs
    ends = eval_window_ends(dur) if ends is None else np.asarray(ends, float)
    ok = np.full(ends.size, np.nan)
    for i, e in enumerate(ends):
        m = (sq["t"] >= e - EVAL_WIN_S) & (sq["t"] <= e)
        ok[i] = np.mean(sq["ok"][m]) if m.any() else np.nan
    series = modulation_series(x, fs, beats)
    return Shared(fs=float(fs), duration=dur, ppg=x, ppg_filt=bandpass(x, 0.5, min(8.0, 0.45 * fs), fs),
                  beats=beats, sqi=sq, ch30=ch, ends=ends, sqi_ok_frac=ok, series=series)


def _postfilter(sig: np.ndarray) -> np.ndarray:
    try:
        return zscore(bandpass(sig, POST_BAND[0], POST_BAND[1], FS_MODEL, order=2))
    except ValueError:
        return zscore(sig)


def _reconstruct(model, sh: Shared, names: list[str], norm: str, hop: int = 30) -> np.ndarray:
    from .signals import stitch_windows
    n = sh.ch30["n"]
    starts = window_starts(n, WIN, hop)
    X = stack_windows(sh.ch30, names, starts, WIN, norm)
    out = np.concatenate([model(X[i:i + 256]) for i in range(0, len(X), 256)])[:, 0]
    return stitch_windows(out, starts, n)


def _timing(wave: np.ndarray) -> tuple[Morphology, dict]:
    st, ti, te = breath_phases_extrema(wave, FS_MODEL, "inspiration")
    return summarise_phases(ti, te), {"start_s": st, "ti_s": ti, "te_s": te}


# ----------------------------------------------------------------------------- the methods

def run_m1(sh: Shared, signs: dict | None = None) -> MethodOutput:
    t0 = time.time()
    rr = smart_fusion_rr(sh.series, sh.ends)
    wav = modulation_waveforms(sh.series, FS_MODEL, sh.ch30["n"], signs)
    morph, br = _timing(wav["fused"])
    return MethodOutput("m1", wav["fused"], rr["smart_fusion"],
                        {"RIIV": rr["riiv"], "RIAV": rr["riav"], "RIFV": rr["rifv"], "Fusion (mean)": rr["fusion"],
                         "_waves": {"RIIV": wav["riiv"], "RIAV": wav["riav"], "RIFV": wav["rifv"]}},
                        morph, br, respiratory_features(wav["fused"], FS_MODEL), time.time() - t0)


def run_m2(sh: Shared, bank: ModelBank, variant="final") -> MethodOutput:
    t0 = time.time()
    model = bank.get("m2", variant)
    if model is None:
        return MethodOutput("m2", None, np.full(sh.ends.size, np.nan), notes=["model file missing"])
    wave = _postfilter(_reconstruct(model, sh, ["ppg"], "minmax"))
    rr = rr_series_from_waveform(wave, FS_MODEL, sh.ends, "spectral")
    morph, br = _timing(wave)
    return MethodOutput("m2", wave, rr, {}, morph, br, respiratory_features(wave, FS_MODEL), time.time() - t0)


def run_m3(sh: Shared, bank: ModelBank) -> MethodOutput:
    t0 = time.time()
    model = bank.get("m3")
    if model is None:
        return MethodOutput("m3", None, np.full(sh.ends.size, np.nan), notes=["model file missing"])
    p50 = ppg_50hz(sh.ppg, sh.fs)
    w = int(RRW_WIN_S * FS_RRW)
    ends16 = np.arange(RRW_WIN_S, p50.size / FS_RRW + 1e-9, 3.0)
    idx = (np.round(ends16 * FS_RRW).astype(int) - w)[:, None] + np.arange(w)[None, :]
    X = p50[idx]
    X = ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)).astype(np.float32)[:, None, :]
    pred = model(X)[:, 0] if len(X) else np.array([])
    rr = np.full(sh.ends.size, np.nan)
    for i, e in enumerate(sh.ends):
        m = (ends16 >= e - EVAL_WIN_S + RRW_WIN_S - 1e-6) & (ends16 <= e + 1e-6)
        if m.any():
            rr[i] = float(np.clip(pred[m].mean(), RR_BAND[0], RR_BAND[1]))
    return MethodOutput("m3", None, rr, {"_rr16_t": ends16, "_rr16": pred}, runtime_s=time.time() - t0)


def run_m4(sh: Shared, bank: ModelBank, variant="final", m1: MethodOutput | None = None,
           gate: bool = True) -> MethodOutput:
    t0 = time.time()
    model = bank.get("m4", variant)
    if model is None:
        return MethodOutput("m4", None, np.full(sh.ends.size, np.nan), notes=["model file missing"])
    cfg = dict(m4_config())
    if not gate:                                   # quality gate switched off by the user
        cfg["sqi_min_ok"] = 0.0
    wave = _postfilter(_reconstruct(model, sh, ["ppg", "riiv", "riav", "rifv"], "zscore"))
    rr_dl = rr_series_from_waveform(wave, FS_MODEL, sh.ends, "spectral")
    m1 = m1 if m1 is not None else run_m1(sh)
    rr = fuse_m4(rr_dl, m1.rr_parts, sh.sqi_ok_frac, cfg)
    morph, br = _timing(wave)
    return MethodOutput("m4", wave, rr, {"CorrEncoder-mod (DL)": rr_dl, "_sqi_ok": sh.sqi_ok_frac},
                        morph, br, respiratory_features(wave, FS_MODEL), time.time() - t0,
                        notes=[f"rate rule: {cfg.get('fusion')}, quality gate "
                               + (f"on (>= {cfg.get('sqi_min_ok', 0):.0%} of SQI windows acceptable)" if cfg.get("sqi_min_ok", 0) > 0 else "off")])


def fuse_m4(rr_dl: np.ndarray, parts: dict, sqi_ok: np.ndarray, cfg: dict) -> np.ndarray:
    """Quality-aware rate fusion of Method 4 (rule fixed on BIDMC cross-validation only)."""
    rule = cfg.get("fusion", "dl_only")
    cand = np.vstack([rr_dl, parts["RIIV"], parts["RIAV"], parts["RIFV"]])
    if rule == "dl_only":
        rr = rr_dl.copy()
    elif rule == "median4":
        rr = np.nanmedian(cand, axis=0)
    elif rule == "agree4":
        sd = np.nanstd(cand, axis=0)
        mean = np.nanmean(cand, axis=0)
        rr = np.where(sd <= cfg.get("agree_sd", 4.0), mean, rr_dl)
    elif rule == "dl_riiv_mean":
        rr = np.nanmean(np.vstack([rr_dl, parts["RIIV"]]), axis=0)
    else:
        raise ValueError(rule)
    thr = cfg.get("sqi_min_ok", 0.0)
    if thr > 0:
        rr = np.where(np.nan_to_num(sqi_ok, nan=0.0) >= thr, rr, np.nan)
    return rr


def analyse(ppg: np.ndarray, fs: float, methods=("m1", "m2", "m3", "m4"), bank: ModelBank | None = None,
            variant="final", ends: np.ndarray | None = None, m4_gate: bool = True) -> tuple[Shared, dict]:
    bank = bank or ModelBank()
    sh = prepare(ppg, fs, ends)
    out = {}
    m1 = run_m1(sh)
    if "m1" in methods:
        out["m1"] = m1
    if "m2" in methods:
        out["m2"] = run_m2(sh, bank, variant)
    if "m3" in methods:
        out["m3"] = run_m3(sh, bank)
    if "m4" in methods:
        out["m4"] = run_m4(sh, bank, variant, m1, gate=m4_gate)
    return sh, out
