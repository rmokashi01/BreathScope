"""
Convert the two public respiration benchmarks into the compact .npz files used by
BreathScope (data/capnobase/*.npz, data/bidmc/*.npz) plus one cohort table per dataset.

  CapnoBase IEEE TBME Respiratory Rate Benchmark (Karlen et al., 2013), Borealis
  doi:10.5683/SP2/NLB8IT, 42 cases x 8 min, 300 Hz PPG + capnogram, expert labels.
  -> used for TESTING only, as the dataset owners intend.

  BIDMC PPG and Respiration Dataset v1.0.0 (Pimentel et al., 2017), PhysioNet,
  53 records x 8 min, 125 Hz PPG + impedance pneumography, two annotators' breath marks.
  -> used for TRAINING.

Usage:
  python scripts/prepare_datasets.py --capnobase datasets/capnobase/data --bidmc datasets/bidmc_csv
  (either argument alone prepares just that dataset)

Metadata note: the CSV export of CapnoBase lists age and weight in an inconsistent column
order for some cases (e.g. case 0016 reads "14, 2" while the .mat file holds age 2 y,
weight 14 kg). Age, weight and ventilation mode are therefore read from the .mat files
(h5py), which agree with the cohort table built earlier (cohort_42.csv, July 2026).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from breathscope.signals import resample_to, fill_gaps  # noqa: E402

FS_PPG_CAPNO = 100.0     # CapnoBase PPG stored at 100 Hz (from 300 Hz)
FS_CO2 = 30.0            # capnogram stored at 30 Hz (display + waveform checks)
FS_BIDMC = 125.0         # BIDMC kept at its native rate


def _row(path: str) -> dict:
    rows = list(csv.reader(open(path, newline="")))
    head, vals = rows[0], (rows[1] if len(rows) > 1 else [""] * len(rows[0]))
    out = {}
    for k, s in zip(head, vals):
        s = s.strip()
        try:
            out[k] = np.array([float(t) for t in s.split()]) if s else np.array([])
        except ValueError:
            out[k] = s
    return out


def _pairs(a: np.ndarray, fs: float) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.size < 2:
        return np.zeros((0, 2))
    a = a[: (a.size // 2) * 2]
    return a.reshape(-1, 2) / fs


def _mat_meta(mat_path: str) -> dict:
    """Metadata and the official Smart-Fusion outputs from the .mat file (the CSV export
    of CapnoBase leaves the SFresults columns empty)."""
    try:
        import h5py
    except ImportError:
        return {}
    if not os.path.exists(mat_path):
        return {}
    with h5py.File(mat_path, "r") as f:
        m = f["meta"]
        age = float(np.array(m["subject"]["age"]).ravel()[0])
        weight = float(np.array(m["subject"]["weight"]).ravel()[0])
        vent = "".join(chr(int(c)) for c in np.array(m["treatment"]["ventilation"]).ravel() if int(c) > 0)
        sf = {k: np.array(f["SFresults"][k]["y"]).ravel() for k in ("RIIV", "RIAV", "RIFV", "Fusion", "SmartFusion")}
        sf["x"] = np.array(f["SFresults"]["x"]).ravel()
    return {"age": age, "weight": weight, "ventilation": vent, "sf": sf}


def prepare_capnobase(src: str, out_dir: str) -> list[dict]:
    csv_dir = os.path.join(src, "csv")
    mat_dir = os.path.join(src, "mat")
    os.makedirs(out_dir, exist_ok=True)
    cases = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(csv_dir, "*_signal.csv"))})
    cohort = []
    for c in cases:
        base = os.path.join(csv_dir, f"{c}_8min")
        sig = np.genfromtxt(base + "_signal.csv", delimiter=",", names=True)
        par = _row(base + "_param.csv")
        fs = float(par["samplingrate_pleth"][0])
        fs_co2 = float(par["samplingrate_co2"][0])
        lab = _row(base + "_labels.csv")
        ref = _row(base + "_reference.csv")
        sf = _row(base + "_SFresults.csv")
        meta = _mat_meta(os.path.join(mat_dir, f"{c}_8min.mat"))
        if not meta:
            m = list(csv.reader(open(base + "_meta.csv")))[1]
            print(f"  {c}: .mat metadata not available, CSV meta used (check age/weight order)")
            meta = {"age": float(m[1]), "weight": float(m[2]), "ventilation": m[3]}

        msf = meta.get("sf") or {"x": sf["x"], **{k: np.full(sf["x"].size, np.nan) for k in
                                                  ("RIIV", "RIAV", "RIFV", "Fusion", "SmartFusion")}}
        ppg = resample_to(fill_gaps(sig["pleth_y"]), fs, FS_PPG_CAPNO)
        co2 = resample_to(fill_gaps(sig["co2_y"]), fs_co2, FS_CO2)
        rr_t, rr_y = ref["rr_co2_x"], ref["rr_co2_y"]
        ok = np.isfinite(rr_y) & (rr_y > 0) & (rr_y < 120)
        age = meta["age"]
        # paediatric cohort = the 29 cases from the children's hospital (ids 00xx / 01xx);
        # all of them have age < 18 y except 0032 whose age is missing (weight 26 kg).
        paed = (age < 18) if np.isfinite(age) else c.startswith(("00", "01"))
        np.savez_compressed(
            os.path.join(out_dir, f"{c}.npz"),
            case=c, fs_ppg=FS_PPG_CAPNO, ppg=ppg.astype(np.float32),
            fs_co2=FS_CO2, co2=co2.astype(np.float32),
            ppg_peaks_s=lab["pleth_peak_x"] / fs,
            ppg_artifacts_s=_pairs(lab["pleth_artif_x"], fs),
            co2_artifacts_s=_pairs(lab["co2_artif_x"], fs_co2),
            insp_start_s=lab["co2_startinsp_x"] / fs_co2,
            exp_start_s=lab["co2_startexp_x"] / fs_co2,
            rr_ref_t=rr_t[ok], rr_ref=rr_y[ok],
            sf_x=msf["x"], sf_riiv=msf["RIIV"], sf_riav=msf["RIAV"], sf_rifv=msf["RIFV"],
            sf_fusion=msf["Fusion"], sf_smart=msf["SmartFusion"],
            age=age, weight=meta["weight"], ventilation=meta["ventilation"],
            group="paediatric" if paed else "adult",
        )
        row = {"case": c, "age": age, "weight": meta["weight"], "ventilation": meta["ventilation"],
               "group": "paediatric" if paed else "adult", "duration_s": round(sig.size / fs, 1),
               "rr_ref_median": round(float(np.median(rr_y[ok])), 2),
               "n_expert_beats": int(lab["pleth_peak_x"].size),
               "n_ppg_artifact_segments": int(_pairs(lab["pleth_artif_x"], fs).shape[0])}
        cohort.append(row)
        print("  capnobase", c, row["group"], row["ventilation"], "RR", row["rr_ref_median"])
    return cohort


def prepare_bidmc(src: str, out_dir: str) -> list[dict]:
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    recs = sorted(glob.glob(os.path.join(src, "bidmc_*_Signals.csv")))
    cohort = []
    for p in recs:
        rid = os.path.basename(p).split("_")[1]
        s = pd.read_csv(p)
        s.columns = [c.strip() for c in s.columns]
        b = pd.read_csv(p.replace("_Signals.csv", "_Breaths.csv"))
        n = pd.read_csv(p.replace("_Signals.csv", "_Numerics.csv"))
        n.columns = [c.strip() for c in n.columns]
        fix = open(p.replace("_Signals.csv", "_Fix.txt")).read()
        info = {}
        for line in fix.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
        ppg, resp = s["PLETH"].to_numpy(float), s["RESP"].to_numpy(float)
        nan_ppg, nan_resp = int((~np.isfinite(ppg)).sum()), int((~np.isfinite(resp)).sum())
        a1 = b.iloc[:, 0].dropna().to_numpy(float) / FS_BIDMC
        a2 = b.iloc[:, 1].dropna().to_numpy(float) / FS_BIDMC
        age = float(info.get("Age", "nan").replace("+", "")) if info.get("Age", "NaN") not in ("", "NaN") else np.nan
        np.savez_compressed(
            os.path.join(out_dir, f"bidmc_{rid}.npz"),
            record=f"bidmc_{rid}", fs=FS_BIDMC,
            ppg=fill_gaps(ppg).astype(np.float32), resp=fill_gaps(resp).astype(np.float32),
            breaths_ann1_s=a1, breaths_ann2_s=a2,
            monitor_rr=n["RESP"].to_numpy(float) if "RESP" in n else np.array([]),
            monitor_hr=n["HR"].to_numpy(float) if "HR" in n else np.array([]),
            age=age, gender=info.get("Gender", ""), location=info.get("Location", ""),
        )
        rr1 = 60.0 / np.median(np.diff(a1)) if a1.size > 2 else np.nan
        row = {"record": f"bidmc_{rid}", "age": age, "gender": info.get("Gender", ""),
               "location": info.get("Location", ""), "duration_s": round(len(s) / FS_BIDMC, 1),
               "n_breaths_ann1": int(a1.size), "n_breaths_ann2": int(a2.size),
               "rr_ann1_median": round(float(rr1), 2), "nan_ppg": nan_ppg, "nan_resp": nan_resp}
        cohort.append(row)
        print("  bidmc", rid, row["location"], "RR", row["rr_ann1_median"], "nan", nan_ppg, nan_resp)
    return cohort


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert CapnoBase and/or BIDMC into the compact files in data/.")
    ap.add_argument("--capnobase", default=None, help="CapnoBase TBME benchmark folder (contains csv/ and mat/)")
    ap.add_argument("--bidmc", default=None, help="the bidmc_csv folder of the PhysioNet BIDMC dataset")
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    if not (a.capnobase or a.bidmc):
        ap.error("give --capnobase and/or --bidmc")
    summary_path = os.path.join(a.out, "prepare_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    if a.capnobase:
        c = prepare_capnobase(a.capnobase, os.path.join(a.out, "capnobase"))
        write_csv(c, os.path.join(a.out, "cohort_capnobase.csv"))
        summary["capnobase_cases"] = len(c)
    if a.bidmc:
        b = prepare_bidmc(a.bidmc, os.path.join(a.out, "bidmc"))
        write_csv(b, os.path.join(a.out, "cohort_bidmc.csv"))
        summary["bidmc_records"] = len(b)
    json.dump(summary, open(summary_path, "w"))
    print("done:", summary)
