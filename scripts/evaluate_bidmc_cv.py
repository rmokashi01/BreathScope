"""
Within-dataset evaluation on BIDMC (5-fold subject-wise cross-validation; every number
comes from a model that did not see the record).

For each record:
  * waveform agreement with the impedance reference (Pearson r in the 32 s windows),
  * respiratory rate on the 32 s / 3 s grid vs the annotators' breath marks,
  * breath timing (duty cycle, I:E) vs the impedance reference.
Methods: RIIV band-pass baseline, Method 1 (Smart Fusion), Method 2 (official CorrEncoder,
OOF), Method 4 (proposed, OOF) with its candidate fusion rules. Method 3 (RRWaveNet) is
trained on all BIDMC records and is therefore NOT evaluated here (it would be in-sample).

The script also FIXES Method 4's fusion rule and quality threshold from these BIDMC
results only (models/m4_config.json), before any test-set evaluation.
"""
from __future__ import annotations

import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.methods import prepare, run_m1, fuse_m4, _postfilter  # noqa: E402
from breathscope.rate import (eval_window_ends, rr_series_from_waveform, agreement, breath_phases_extrema,
                              summarise_phases, pearson, EVAL_WIN_S)  # noqa: E402
from breathscope.resp_classical import modulation_waveforms  # noqa: E402
from breathscope.signals import bandpass, resample_to  # noqa: E402

CV_OUT = os.path.join(ROOT, "work", "cv_outputs")
RES = os.path.join(ROOT, "results")
FS = 30.0


def window_r(est, ref, ends):
    out = []
    n = int(EVAL_WIN_S * FS)
    for e in ends:
        b = int(round(e * FS))
        a = b - n
        if a >= 0 and b <= min(est.size, ref.size):
            out.append(pearson(est[a:b], ref[a:b]))
    return np.asarray(out)


def main():
    folds = json.load(open(os.path.join(ROOT, "models", "bidmc_folds.json")))
    oof2 = np.load(os.path.join(CV_OUT, "m2_official_oof.npz"))
    oof4 = np.load(os.path.join(CV_OUT, "m4_proposed_oof.npz"))
    recs = sorted(folds)
    per_rec, win_rows, raw_r = [], [], {}
    store = {}
    for rid in recs:
        d = np.load(os.path.join(ROOT, "data", "bidmc", rid + ".npz"))
        fs = float(d["fs"])
        sh = prepare(d["ppg"], fs)
        ends = sh.ends
        ref30 = bandpass(resample_to(d["resp"], fs, FS), 0.05, 0.8, FS)[: sh.ch30["n"]]
        from breathscope.rate import ref_rr_from_breath_times
        r1 = ref_rr_from_breath_times(d["breaths_ann1_s"], ends)
        r2 = ref_rr_from_breath_times(d["breaths_ann2_s"], ends)
        ref_rr = np.nanmean(np.vstack([r1, r2]), axis=0)
        m1 = run_m1(sh)
        riiv_wave = _postfilter(sh.ch30["riiv"])
        w2 = _postfilter(oof2[rid])
        w4 = _postfilter(oof4[rid])
        waves = {"RIIV band-pass": riiv_wave, "M1 RIIV": m1.rr_parts["_waves"]["RIIV"],
                 "M1 RIAV": m1.rr_parts["_waves"]["RIAV"], "M1 RIFV": m1.rr_parts["_waves"]["RIFV"],
                 "M2 CorrEncoder": w2, "M4 proposed (DL)": w4}
        for k, w in waves.items():
            raw_r[(rid, k)] = np.nanmedian(window_r(w, ref30, ends))
        rr = {"M1 RIIV": m1.rr_parts["RIIV"], "M1 RIAV": m1.rr_parts["RIAV"], "M1 RIFV": m1.rr_parts["RIFV"],
              "M1 fusion (mean)": m1.rr_parts["Fusion (mean)"], "M1 Smart Fusion": m1.rr,
              "RIIV band-pass": rr_series_from_waveform(riiv_wave, FS, ends),
              "M2 CorrEncoder": rr_series_from_waveform(w2, FS, ends),
              "M4 DL (spectral)": rr_series_from_waveform(w4, FS, ends),
              "M4 DL (peaks)": rr_series_from_waveform(w4, FS, ends, "peaks")}
        store[rid] = {"rr": rr, "ref": ref_rr, "sqi_ok": sh.sqi_ok_frac, "parts": m1.rr_parts, "fold": folds[rid]}
        # breath timing vs the impedance reference
        _, ti_r, te_r = breath_phases_extrema(_postfilter(ref30), FS)
        mr = summarise_phases(ti_r, te_r)
        row = {"record": rid, "fold": folds[rid], "ref_duty": mr.duty_cycle, "ref_ie": mr.ie_ratio,
               "sqi_ok_mean": float(np.nanmean(sh.sqi_ok_frac))}
        for k, w in (("M1", m1.waveform), ("M2", w2), ("M4", w4)):
            _, ti, te = breath_phases_extrema(w, FS)
            m = summarise_phases(ti, te)
            row[f"{k}_duty"], row[f"{k}_ie"] = m.duty_cycle, m.ie_ratio
        per_rec.append(row)
        print(rid, {k: round(raw_r[(rid, k)], 2) for k in waves}, flush=True)

    # ---- waveform agreement. BIDMC impedance has no fixed polarity (the RIIV-impedance
    # correlation is positive in some records and negative in others), so agreement is
    # reported as |r| for every method; signed agreement is assessed on CapnoBase, where the
    # capnogram's polarity is known.
    wave_rows = []
    for k in ["RIIV band-pass", "M1 RIIV", "M1 RIAV", "M1 RIFV", "M2 CorrEncoder", "M4 proposed (DL)"]:
        vals = np.abs(np.asarray([raw_r[(rid, k)] for rid in recs]))
        wave_rows.append({"method": k, "median_abs_r": float(np.nanmedian(vals)), "mean_abs_r": float(np.nanmean(vals)),
                          "sd": float(np.nanstd(vals)), "worst_record_abs_r": float(np.nanmin(vals)),
                          "records_abs_r_over_0.5": int(np.sum(vals > 0.5))})
    signs = {k.split()[-1].lower(): float(np.sign(np.nanmean([raw_r[(q, k)] for q in recs])))
             for k in ["M1 RIIV", "M1 RIAV", "M1 RIFV"]}

    # ---- respiratory rate
    ref_all = np.concatenate([store[r]["ref"] for r in recs])
    rate_rows = []

    def add(name, est_list):
        est = np.concatenate(est_list)
        a = agreement(est, ref_all)
        per = [agreement(e, store[r]["ref"])["mae"] for e, r in zip(est_list, recs)]
        a.update({"method": name, "subject_mae_mean": float(np.nanmean(per)), "subject_mae_sd": float(np.nanstd(per)),
                  "worst_subject_mae": float(np.nanmax(per))})
        rate_rows.append(a)
        return a

    for k in store[recs[0]]["rr"]:
        add(k, [store[r]["rr"][k] for r in recs])

    # ---- candidate fusion rules for Method 4 (decided here, on BIDMC only)
    cands = []
    for rule in ("dl_only", "median4", "agree4", "dl_riiv_mean"):
        for thr in (0.0, 0.5, 0.75):
            cfg = {"fusion": rule, "sqi_min_ok": thr, "agree_sd": 4.0}
            est = [fuse_m4(store[r]["rr"]["M4 DL (spectral)"], store[r]["parts"], store[r]["sqi_ok"], cfg) for r in recs]
            a = agreement(np.concatenate(est), ref_all)
            cands.append({**cfg, **{k: a[k] for k in ("mae", "rmse", "coverage", "within_2bpm")}})
    cand = pd.DataFrame(cands)
    # selection rule (declared before looking at the test set): lowest MAE among the
    # options that keep at least 90 % of the windows
    ok = cand[cand.coverage >= 0.90]
    best = ok.sort_values("mae").iloc[0].to_dict()
    cfg = {"fusion": best["fusion"], "sqi_min_ok": float(best["sqi_min_ok"]), "agree_sd": 4.0,
           "selected_on": "BIDMC 5-fold CV (out-of-fold), lowest window MAE with coverage >= 90 %",
           "selected_at": datetime.datetime.now().isoformat(timespec="seconds")}
    json.dump(cfg, open(os.path.join(ROOT, "models", "m4_config.json"), "w"), indent=1)
    est = [fuse_m4(store[r]["rr"]["M4 DL (spectral)"], store[r]["parts"], store[r]["sqi_ok"], cfg) for r in recs]
    add("M4 proposed (fused)", est)

    os.makedirs(RES, exist_ok=True)
    win = []
    for rid in recs:
        st = store[rid]
        fused = fuse_m4(st["rr"]["M4 DL (spectral)"], st["parts"], st["sqi_ok"], cfg)
        for i in range(st["ref"].size):
            win.append({"record": rid, "ref": st["ref"][i], "sqi_ok": st["sqi_ok"][i],
                        "M1 Smart Fusion": st["rr"]["M1 Smart Fusion"][i], "M2 CorrEncoder": st["rr"]["M2 CorrEncoder"][i],
                        "M4 DL only": st["rr"]["M4 DL (spectral)"][i], "M4 proposed": fused[i]})
    pd.DataFrame(win).to_csv(os.path.join(RES, "bidmc_cv_windows.csv"), index=False)
    pd.DataFrame(wave_rows).to_csv(os.path.join(RES, "bidmc_cv_waveform.csv"), index=False)
    pd.DataFrame(rate_rows).to_csv(os.path.join(RES, "bidmc_cv_rate.csv"), index=False)
    cand.to_csv(os.path.join(RES, "bidmc_cv_m4_fusion_candidates.csv"), index=False)
    pr = pd.DataFrame(per_rec)
    pr.to_csv(os.path.join(RES, "bidmc_cv_per_record.csv"), index=False)
    # breath timing is not scored on BIDMC (unknown impedance polarity); see CapnoBase
    pd.set_option("display.width", 200)
    print(pd.DataFrame(wave_rows).round(3).to_string(index=False))
    print(pd.DataFrame(rate_rows)[["method", "mae", "rmse", "bias", "loa_low", "loa_high", "coverage", "within_2bpm",
                                   "subject_mae_mean"]].round(2).to_string(index=False))
    print(cand.round(3).to_string(index=False))
    print("selected:", cfg)


if __name__ == "__main__":
    main()
