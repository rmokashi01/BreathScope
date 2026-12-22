"""
Loading PPG recordings: the bundled benchmark records and files a user uploads.

Supported uploads (the input box of the proposed-model diagram: ".mat, sensor raw data, .csv"):
  * CSV / TXT with one or more numeric columns (choose the PPG column and sampling rate);
    a time column in seconds is detected and used to work out the sampling rate
  * BIDMC  *_Signals.csv  (PhysioNet; PLETH and RESP columns, 125 Hz)
  * Empatica E4 BVP.csv   (wrist sensor raw export: start time, sampling rate, then samples)
  * CapnoBase *_8min.mat  (MATLAB v7.3, needs h5py; also v5 files through SciPy)
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


@dataclass
class Recording:
    source: str                     # 'CapnoBase' | 'BIDMC' | 'WESAD' | 'Upload'
    rid: str                        # record / case / subject id
    ppg: np.ndarray
    fs: float
    ref_resp: np.ndarray | None = None      # reference respiration (inspiration upwards)
    fs_ref: float | None = None
    ref_kind: str = ""                      # 'capnogram (inverted)', 'impedance', 'chest belt'
    ref_rr_fn: object = None                # callable(ends) -> reference RR per window
    meta: dict = field(default_factory=dict)
    expert: dict = field(default_factory=dict)   # expert breath marks etc.
    labels: dict | None = None              # WESAD protocol labels {'t': ..., 'y': ...}
    extra: dict = field(default_factory=dict)    # other channels (EDA, TEMP, ACC)

    @property
    def duration(self) -> float:
        return self.ppg.size / self.fs


def list_records(source: str) -> list[str]:
    d = os.path.join(DATA, source.lower())
    if not os.path.isdir(d):
        return []
    import re
    ids = [f[:-4] for f in os.listdir(d) if f.endswith(".npz")]
    return sorted(ids, key=lambda r: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", r)])


def cohort(source: str) -> pd.DataFrame | None:
    p = os.path.join(DATA, f"cohort_{source.lower()}.csv")
    return pd.read_csv(p, dtype={"case": str}) if os.path.exists(p) else None


def load_record(source: str, rid: str) -> Recording:
    from .rate import ref_rr_from_rr_trace, ref_rr_from_breath_times
    z = np.load(os.path.join(DATA, source.lower(), rid + ".npz"))
    if source == "CapnoBase":
        rr_t, rr = z["rr_ref_t"], z["rr_ref"]
        return Recording(
            "CapnoBase", rid, z["ppg"].astype(float), float(z["fs_ppg"]),
            ref_resp=-z["co2"].astype(float), fs_ref=float(z["fs_co2"]), ref_kind="capnogram (inverted: inspiration up)",
            ref_rr_fn=lambda ends: ref_rr_from_rr_trace(rr_t, rr, ends),
            meta={"Age (years)": float(z["age"]), "Weight (kg)": float(z["weight"]),
                  "Ventilation": str(z["ventilation"]), "Group": str(z["group"]), "Duration": "8 min",
                  "Reference": "capnography, expert-labelled breaths"},
            expert={"ppg_peaks_s": z["ppg_peaks_s"], "ppg_artifacts_s": z["ppg_artifacts_s"],
                    "insp_start_s": z["insp_start_s"], "exp_start_s": z["exp_start_s"],
                    "sf_x": z["sf_x"], "sf_smart": z["sf_smart"]})
    if source == "BIDMC":
        a1, a2 = z["breaths_ann1_s"], z["breaths_ann2_s"]
        return Recording(
            "BIDMC", rid, z["ppg"].astype(float), float(z["fs"]),
            ref_resp=z["resp"].astype(float), fs_ref=float(z["fs"]), ref_kind="impedance pneumography",
            ref_rr_fn=lambda ends: np.nanmean(np.vstack([ref_rr_from_breath_times(a1, ends),
                                                         ref_rr_from_breath_times(a2, ends)]), axis=0),
            meta={"Age (years)": float(z["age"]), "Gender": str(z["gender"]), "Unit": str(z["location"]).upper(),
                  "Duration": "8 min", "Reference": "impedance pneumography, two annotators"},
            expert={"breaths_ann1_s": a1, "breaths_ann2_s": a2})
    if source == "WESAD":
        from .signals import bandpass
        resp = z["resp"].astype(float)
        fs_r = float(z["fs_resp"])
        lab = z["label"].astype(int)
        return Recording(
            "WESAD", rid, z["bvp"].astype(float), float(z["fs_bvp"]),
            ref_resp=resp, fs_ref=fs_r, ref_kind="chest respiration belt (RespiBAN)",
            ref_rr_fn=None,
            meta={"Subject": rid, "Sensor": "Empatica E4 wrist BVP, 64 Hz",
                  "Duration": f"{z['bvp'].size / float(z['fs_bvp']) / 60:.0f} min",
                  "Reference": "chest belt respiration; study protocol labels"},
            labels={"t": np.arange(lab.size) / float(z["fs_label"]), "y": lab},
            extra={k: (z[k].astype(float), float(z[f"fs_{k}"])) for k in ("eda", "temp", "acc") if k in z.files})
    raise ValueError(source)


# ----------------------------------------------------------------------------- uploads

def sniff_upload(name: str, raw: bytes) -> dict:
    """Return {'kind', 'columns' (DataFrame or None), 'fs' guess, 'ppg' if unambiguous}."""
    low = name.lower()
    if low.endswith(".mat"):
        return {"kind": "mat", **_read_mat(raw)}
    text = raw.decode("utf-8", errors="ignore")
    lines = [l for l in text.splitlines() if l.strip()]
    # Empatica E4 export: line 1 = unix start time, line 2 = sampling rate, then one value per line
    if len(lines) > 10 and _is_number(lines[0]) and _is_number(lines[1]) and "," not in lines[2]:
        fs = float(lines[1].split(",")[0])
        if 1 <= fs <= 2000 and float(lines[0].split(",")[0]) > 1e8:
            vals = np.array([float(l.split(",")[0]) for l in lines[2:] if _is_number(l)])
            return {"kind": "e4", "ppg": vals, "fs": fs, "columns": None}
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    if all(_is_number(c) for c in df.columns):          # no header row
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", header=None)
        df.columns = [f"column {i + 1}" for i in range(df.shape[1])]
    num = df.select_dtypes(include=[np.number])
    fs = None
    tcol = next((c for c in num.columns if c.lower().startswith("time") or c.lower() in ("t", "t (s)", "seconds")), None)
    if tcol is not None and num[tcol].size > 3:
        dt = np.median(np.diff(num[tcol].to_numpy(float)))
        if dt > 0:
            fs = round(1.0 / dt, 3)
    guess = next((c for c in num.columns if any(k in c.lower() for k in ("pleth", "ppg", "bvp", "pulse", "ir"))), None)
    if guess is None:
        cand = [c for c in num.columns if c != tcol]
        guess = cand[0] if cand else None
    return {"kind": "table", "columns": num, "fs": fs, "time_col": tcol, "ppg_col": guess}


def _is_number(s: str) -> bool:
    try:
        float(str(s).split(",")[0])
        return True
    except ValueError:
        return False


def _read_mat(raw: bytes) -> dict:
    bio = io.BytesIO(raw)
    try:
        import h5py
        with h5py.File(bio, "r") as f:
            ppg = np.array(f["signal"]["pleth"]["y"]).ravel()
            fs = float(np.array(f["param"]["samplingrate"]["pleth"]).ravel()[0])
            co2 = np.array(f["signal"]["co2"]["y"]).ravel() if "co2" in f["signal"] else None
            return {"ppg": ppg, "fs": fs, "co2": co2, "columns": None}
    except Exception:
        bio.seek(0)
    from scipy.io import loadmat
    m = loadmat(bio, squeeze_me=True, struct_as_record=False)
    sig = m["signal"]
    fs = float(m["param"].samplingrate.pleth)
    return {"ppg": np.asarray(sig.pleth.y, float).ravel(), "fs": fs,
            "co2": np.asarray(sig.co2.y, float).ravel() if hasattr(sig, "co2") else None, "columns": None}
