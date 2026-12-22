"""
"Data available in a well-organized file structure for human-eye analysis" (proposed-model
diagram, box 2): every patient gets a folder, every selected method a sub-folder with the
files that method produces.

  <Dataset>/<Patient>/
      input/ppg.csv, input/reference_respiration.csv
      quality.csv                       signal quality per 10 s window
      M1_Smart_Fusion/  waveform.csv rr.csv features.csv plot.png
      M2_CorrEncoder/   waveform.csv rr.csv breaths.csv features.csv plot.png
      M3_RRWaveNet/     rr.csv plot.png
      M4_Rehan_proposed/ waveform.csv rr.csv breaths.csv features.csv plot.png
      comparison.csv                    one row per method
      stress.csv                        stress probability per 60 s window (when computed)
      README.txt
"""
from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pandas as pd

FOLDER = {"m1": "M1_Smart_Fusion", "m2": "M2_CorrEncoder", "m3": "M3_RRWaveNet", "m4": "M4_Rehan_proposed"}
COLORS = {"m1": "#eb6834", "m2": "#6250d6", "m3": "#008300", "m4": "#2a78d6"}


def _png(sh, key, out, ref_wave, fs_ref, ref_rr) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .signals import bandpass, zscore
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), dpi=110)
    fs = sh.fs
    n = int(min(30, sh.duration) * fs)
    ax[0].plot(np.arange(n) / fs, sh.ppg_filt[:n], color="#B3263A", lw=0.9)
    pk = sh.beats.peaks[sh.beats.peaks < n]
    ax[0].plot(pk / fs, sh.ppg_filt[pk], "o", mfc="none", mec="#1D2B33", ms=4)
    ax[0].set_title("PPG with detected beats (first 30 s)", loc="left", fontsize=10)
    m = int(min(60, sh.duration) * 30)
    if ref_wave is not None:
        k = int(min(60, ref_wave.size / fs_ref) * fs_ref)
        r = zscore(bandpass(ref_wave, 0.05, 1.0, fs_ref, order=2))
        ax[1].plot(np.arange(k) / fs_ref, r[:k], color="#4A555C", lw=1.8, label="reference")
    if out.waveform is not None:
        ax[1].plot(np.arange(m) / 30.0, out.waveform[:m], color=COLORS[key], lw=1.6, label=FOLDER[key])
        ax[1].set_title("Breathing waveform (first 60 s)", loc="left", fontsize=10)
    else:
        ax[1].text(0.5, 0.5, "this method gives a rate only, no waveform", ha="center", va="center",
                   transform=ax[1].transAxes, color="#5E6B73")
    ax[1].legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")
    if ref_rr is not None:
        ax[2].plot(sh.ends, ref_rr, color="#4A555C", lw=2, label="reference")
    ax[2].plot(sh.ends, out.rr, ".-", color=COLORS[key], lw=1.2, ms=3, label=FOLDER[key])
    ax[2].set_title("Respiratory rate (32 s windows, 3 s steps)", loc="left", fontsize=10)
    ax[2].set_xlabel("time (s)")
    ax[2].set_ylabel("breaths/min")
    ax[2].legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
        a.set_axisbelow(True)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def build_files(rec, sh, outputs: dict, ref_rr=None, stress: pd.DataFrame | None = None,
                comparison: pd.DataFrame | None = None) -> dict[str, bytes]:
    """Return {relative path: file bytes} for one patient."""
    base = f"{rec.source}/{rec.rid}"
    files = {}

    def csv(path, df):
        files[f"{base}/{path}"] = df.to_csv(index=False).encode()

    csv("input/ppg.csv", pd.DataFrame({"time_s": np.arange(sh.ppg.size) / sh.fs, "ppg": sh.ppg}))
    if rec.ref_resp is not None:
        csv("input/reference_respiration.csv",
            pd.DataFrame({"time_s": np.arange(rec.ref_resp.size) / rec.fs_ref, "reference": rec.ref_resp}))
    csv("quality.csv", pd.DataFrame({"window_centre_s": sh.sqi["t"], "sqi": sh.sqi["sqi"],
                                     "acceptable": sh.sqi["ok"], "heart_rate_bpm": sh.sqi["hr"]}))
    for k, o in outputs.items():
        d = FOLDER[k]
        if o.waveform is not None:
            w = {"time_s": np.arange(o.waveform.size) / 30.0, "respiration": o.waveform}
            if k == "m1":
                for name, v in o.rr_parts.get("_waves", {}).items():
                    w[name] = v
            csv(f"{d}/waveform.csv", pd.DataFrame(w))
        rr = {"window_end_s": sh.ends, "rr_bpm": o.rr}
        for name, v in o.rr_parts.items():
            if not name.startswith("_"):
                rr[f"rr_{name}"] = v
        if ref_rr is not None:
            rr["reference_rr_bpm"] = ref_rr
        if k == "m4":
            rr["quality_share_ok"] = sh.sqi_ok_frac
        csv(f"{d}/rr.csv", pd.DataFrame(rr))
        if o.breaths is not None and len(o.breaths.get("start_s", [])):
            b = pd.DataFrame(o.breaths)
            b["duty_cycle"] = b.ti_s / (b.ti_s + b.te_s)
            b["ie_ratio"] = b.ti_s / b.te_s
            csv(f"{d}/breaths.csv", b)
        if o.features:
            csv(f"{d}/features.csv", pd.DataFrame([o.features]))
        files[f"{base}/{d}/plot.png"] = _png(sh, k, o, rec.ref_resp, rec.fs_ref, ref_rr)
    if comparison is not None:
        csv("comparison.csv", comparison)
    if stress is not None:
        csv("stress.csv", stress)
    files[f"{base}/README.txt"] = README.format(source=rec.source, rid=rec.rid,
                                                methods=", ".join(FOLDER[k] for k in outputs)).encode()
    return files


def to_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p, b in files.items():
            z.writestr(p, b)
    return buf.getvalue()


def write_to_disk(files: dict[str, bytes], root: str) -> str:
    for p, b in files.items():
        full = os.path.join(root, *p.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(b)
    return os.path.join(root, *next(iter(files)).split("/")[:2])


README = """BreathScope output - {source} / {rid}
Methods: {methods}

input/ppg.csv                    the PPG that was analysed (time in s)
input/reference_respiration.csv  reference breathing signal, when the dataset has one
quality.csv                      PPG signal quality per 10 s window (template-matching SQI;
                                 acceptable = SQI >= 0.86 and plausible beat intervals)
<method>/waveform.csv            breathing waveform reconstructed from the PPG (30 Hz, z-score,
                                 inspiration upwards). Method 1 also lists RIIV, RIAV, RIFV.
<method>/rr.csv                  respiratory rate every 3 s over 32 s windows (breaths/min);
                                 empty cells = the method gave no estimate for that window
<method>/breaths.csv             every detected breath: start, inspiration time Ti, expiration
                                 time Te, duty cycle Ti/(Ti+Te), I:E ratio Ti/Te
<method>/features.csv            multi-domain breathing features (time, FFT, wavelet, CWT,
                                 autocorrelation) - pipeline of Wagh, ..., Mokashi (BIDMC paper)
<method>/plot.png                overview figure for a quick visual check
comparison.csv                   one row per method
stress.csv                       stress probability per 60 s window (if stress analysis was run)

Generated by BreathScope (M.Tech dissertation project, R. I. Mokashi, GCE Karad).
"""
