"""
WESAD experiments (Schmidt et al., 2018): wrist PPG (Empatica E4 BVP, 64 Hz) of 15 people
through the protocol baseline / Trier Social Stress Test / amusement / meditation.

Part A - breathing from a WRIST PPG (third test dataset for the respiration methods):
         RR of every method vs the chest respiration belt, per study condition.
Part B - stress detection, leave-one-subject-out (LOSO): stress vs non-stress
         (baseline + amusement) with different feature sets (ablation), random forest
         and logistic regression.

Input : data/wesad/S*.npz  (made by scripts/prepare_wesad_npz.py from WESAD_compact)
Output: results/wesad_resp_rate.csv, wesad_resp_windows.csv, wesad_stress_features.csv,
        wesad_stress_results.csv, wesad_stress_per_subject.csv, wesad_stress_loso_predictions.csv
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.methods import ModelBank, prepare, run_m1, run_m2, run_m3, run_m4  # noqa: E402
from breathscope.rate import agreement, alternating_extrema, ref_rr_from_breath_times  # noqa: E402
from breathscope.signals import bandpass  # noqa: E402
from breathscope.stress import (feature_table, window_label, FEATURE_SETS, columns_for, make_classifier,  # noqa: E402
                                subject_normalise, LABEL_NAMES)

RES = os.path.join(ROOT, "results")
COND = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}


def belt_breaths(resp: np.ndarray, fs: float) -> np.ndarray:
    x = bandpass(resp, 0.05, 1.0, fs, order=2)
    pk, _ = alternating_extrema(x, fs)
    return pk / fs


def subject_tables(path: str, bank: ModelBank):
    z = np.load(path)
    sid = str(z["subject"])
    bvp, fs = z["bvp"].astype(float), float(z["fs_bvp"])
    lab_y = z["label"].astype(int)
    lab_t = np.arange(lab_y.size) / float(z["fs_label"])
    t0 = time.time()
    sh = prepare(bvp, fs)
    m1 = run_m1(sh)
    outs = {"m1": m1, "m2": run_m2(sh, bank), "m3": run_m3(sh, bank), "m4": run_m4(sh, bank, m1=m1)}
    resp, fs_r = z["resp"].astype(float), float(z["fs_resp"])
    ref_rr = ref_rr_from_breath_times(belt_breaths(resp, fs_r), sh.ends)
    # ---- part A: RR per 32 s window
    rows = []
    for i, e in enumerate(sh.ends):
        r = {"subject": sid, "end_s": e, "ref": ref_rr[i], "label": window_label(lab_t, lab_y, e - 32.0, e),
             "sqi_ok": sh.sqi_ok_frac[i]}
        r.update({f"{k}": o.rr[i] for k, o in outs.items()})
        r["m4_dl"] = outs["m4"].rr_parts.get("CorrEncoder-mod (DL)", np.full(sh.ends.size, np.nan))[i]
        rows.append(r)
    rr_df = pd.DataFrame(rows)
    # ---- part B: 60 s feature windows
    belt_wave = bandpass(resp, 0.05, 1.0, fs_r, order=2)
    extra = {k: (z[k].astype(float), float(z[f"fs_{k}"])) for k in ("eda", "temp", "acc")}
    ft = feature_table(sh, outs, resp_keys=("m1", "m2", "m4"), extra=extra, ref_resp=(belt_wave, fs_r))
    m3 = outs["m3"]
    ft["m3_rate_est"] = [np.nanmean(m3.rr[(sh.ends >= a + 32 - 1e-6) & (sh.ends <= b + 1e-6)])
                         if np.isfinite(m3.rr[(sh.ends >= a + 32 - 1e-6) & (sh.ends <= b + 1e-6)]).any() else np.nan
                         for a, b in zip(ft.t0, ft.t1)]
    ft.insert(0, "subject", sid)
    ft.insert(3, "label", [window_label(lab_t, lab_y, a, b) for a, b in zip(ft.t0, ft.t1)])
    print(f"{sid}: {sh.duration / 60:.0f} min, beats {sh.beats.peaks.size}, quality ok {np.mean(sh.sqi['ok']) * 100:.0f} %, "
          f"{len(ft)} stress windows ({time.time() - t0:.0f} s)", flush=True)
    return rr_df, ft


def loso(df: pd.DataFrame, cols: list[str], kind: str, norm: bool):
    """Leave-one-subject-out. Scored on the labelled windows (baseline, stress, amusement); the
    held-out person's model also scores every other window of that person (meditation and
    transitions) so the app can draw a complete timeline - those windows are never scored."""
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, balanced_accuracy_score
    full = subject_normalise(df, cols) if norm else df.copy()
    lab = full.label.isin([1, 2, 3]).to_numpy()
    d = full[lab].copy()
    y = (d.label == 2).astype(int).to_numpy()
    p = np.zeros(len(d))
    p_all = np.zeros(len(full))
    for s in d.subject.unique():
        te = (d.subject == s).to_numpy()
        clf = make_classifier(kind)
        clf.fit(d.loc[~te, cols].to_numpy(float), y[~te])
        p[te] = clf.predict_proba(d.loc[te, cols].to_numpy(float))[:, 1]
        te_all = (full.subject == s).to_numpy()
        p_all[te_all] = clf.predict_proba(full.loc[te_all, cols].to_numpy(float))[:, 1]
    full = full.assign(p_stress=p_all)
    pred = (p >= 0.5).astype(int)
    per = []
    for s in d.subject.unique():
        m = (d.subject == s).to_numpy()
        per.append({"subject": s, "accuracy": accuracy_score(y[m], pred[m]),
                    "f1_macro": f1_score(y[m], pred[m], average="macro", zero_division=0)})
    res = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
           "f1_macro": f1_score(y, pred, average="macro"), "auc": roc_auc_score(y, p),
           "subject_accuracy_mean": float(np.mean([q["accuracy"] for q in per])),
           "subject_accuracy_min": float(np.min([q["accuracy"] for q in per])), "n_windows": int(len(d))}
    return res, full, pd.DataFrame(per)


def part_a_table(R: pd.DataFrame) -> pd.DataFrame:
    names = {"m1": "M1 Smart Fusion", "m2": "M2 CorrEncoder", "m3": "M3 RRWaveNet", "m4": "M4 proposed",
             "m4_dl": "M4 DL only"}
    rows = []
    for k, nm in names.items():
        row = {"method": nm}
        for lab, cname in [(None, "all")] + list(COND.items()):
            g = R if lab is None else R[R.label == lab]
            a = agreement(g[k].to_numpy(), g["ref"].to_numpy())
            row[f"MAE {cname}"] = a["mae"]
            if lab is None:
                row["coverage all"] = a["coverage"]
                row["bias all"] = a["bias"]
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(RES, "wesad_resp_rate.csv"), index=False)
    print(T.round(2).to_string(index=False))
    return T


def add_m3():
    """Method 3 (trained last) added to the WESAD breathing-rate results."""
    bank = ModelBank()
    R = pd.read_csv(os.path.join(RES, "wesad_resp_windows.csv"))
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "wesad", "S*.npz")), key=lambda p: int(os.path.basename(p)[1:-4])):
        z = np.load(f)
        sid = str(z["subject"])
        t0 = time.time()
        m = (R.subject == sid).to_numpy()
        sh = prepare(z["bvp"].astype(float), float(z["fs_bvp"]), R.loc[m, "end_s"].to_numpy(float))
        R.loc[m, "m3"] = run_m3(sh, bank).rr
        print(sid, f"M3 done ({time.time() - t0:.0f}s)", flush=True)
    R.to_csv(os.path.join(RES, "wesad_resp_windows.csv"), index=False)
    part_a_table(R)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--only-m3":
        return add_m3()
    if len(sys.argv) > 1 and sys.argv[1] == "--loso-only":
        return stress_tables(pd.read_csv(os.path.join(RES, "wesad_stress_features.csv")))
    bank = ModelBank()
    files = sorted(glob.glob(os.path.join(ROOT, "data", "wesad", "S*.npz")),
                   key=lambda p: int(os.path.basename(p)[1:-4]))
    if not files:
        raise SystemExit("no WESAD files in data/wesad - run scripts/prepare_wesad_npz.py first")
    rr_all, ft_all = [], []
    for f in files:
        a, b = subject_tables(f, bank)
        rr_all.append(a)
        ft_all.append(b)
    R = pd.concat(rr_all, ignore_index=True)
    F = pd.concat(ft_all, ignore_index=True)
    os.makedirs(RES, exist_ok=True)
    R.to_csv(os.path.join(RES, "wesad_resp_windows.csv"), index=False)
    F.to_csv(os.path.join(RES, "wesad_stress_features.csv"), index=False)

    # ---- part A table
    part_a_table(R)

    stress_tables(F)


def stress_tables(F: pd.DataFrame):
    # ---- part B: stress LOSO ablation
    out, preds, pers = [], [], []
    for set_name, prefixes in FEATURE_SETS.items():
        cols = columns_for(F, prefixes)
        for kind in ("rf", "lr"):
            for norm in (False, True):
                r, d, per = loso(F, cols, kind, norm)
                r.update({"feature_set": set_name, "classifier": {"rf": "random forest", "lr": "logistic regression"}[kind],
                          "subject_normalised": norm, "n_features": len(cols)})
                out.append(r)
                if kind == "rf" and not norm:
                    preds.append(d[["subject", "t0", "t1", "label", "p_stress"]].assign(feature_set=set_name))
                    pers.append(per.assign(feature_set=set_name))
                print(f"{set_name:45s} {kind} norm={norm!s:5s} acc {r['accuracy']:.3f} F1 {r['f1_macro']:.3f} "
                      f"AUC {r['auc']:.3f}", flush=True)
    res = pd.DataFrame(out)[["feature_set", "classifier", "subject_normalised", "n_features", "accuracy",
                             "balanced_accuracy", "f1_macro", "auc", "subject_accuracy_mean", "subject_accuracy_min",
                             "n_windows"]]
    res.to_csv(os.path.join(RES, "wesad_stress_results.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(RES, "wesad_stress_loso_predictions.csv"), index=False)
    pd.concat(pers).to_csv(os.path.join(RES, "wesad_stress_per_subject.csv"), index=False)


if __name__ == "__main__":
    main()
