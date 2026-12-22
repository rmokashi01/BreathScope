"""
Cross-dataset TEST on CapnoBase (42 cases x 8 min). Models were trained on BIDMC only;
nothing here is tuned. Reference: capnography (expert-labelled breaths).

Outputs (results/):
  capnobase_rate.csv            RR agreement per method (MAE, RMSE, bias, 95 % LoA, coverage, ...)
  capnobase_rate_subgroups.csv  same, split by age group, ventilation mode and breathing-rate band
  capnobase_rate_clean.csv      sensitivity analysis: windows touching expert-marked PPG artefacts removed
  capnobase_timing.csv          duty cycle and I:E vs the expert inspiration/expiration marks
  capnobase_waveform.csv        waveform agreement with the (inverted) capnogram
  capnobase_windows.csv         every window estimate (for Bland-Altman plots in the app)
  capnobase_per_case.csv        per-case summary
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.methods import ModelBank, prepare, run_m1, run_m2, run_m3, run_m4, _postfilter, _reconstruct  # noqa
from breathscope.rate import (ref_rr_from_rr_trace, rr_series_from_waveform, agreement, breath_phases_extrema,
                              breath_phases_labels, summarise_phases, pearson, EVAL_WIN_S)  # noqa: E402
from breathscope.resp_deep import load_model  # noqa: E402
from breathscope.signals import bandpass, zscore  # noqa: E402

RES = os.path.join(ROOT, "results")
FS = 30.0
FOUR = ["ppg", "riiv", "riav", "rifv"]
ABLATIONS = {  # tag -> (input channels, normalisation, architecture, description); all trained on BIDMC only
    "abl_m2_harm": (["ppg"], "minmax", "official", "official CorrEncoder + polarity-harmonised targets"),
    "abl_ppg_noaug": (["ppg"], "zscore", "rehan", "Rehan CorrEncoder, PPG only, harmonised, no augmentation"),
    "abl_4ch_noaug": (FOUR, "zscore", "rehan", "+ modulation channels (no augmentation)"),
    "abl_ppg_aug": (["ppg"], "zscore", "rehan", "PPG only + augmentation"),
    "abl_4ch_aug_nosmooth": (FOUR, "zscore", "rehan", "4 channels + augmentation, no smoothness term"),
    "abl_noharm": (FOUR, "zscore", "rehan", "full Method 4 network but WITHOUT polarity harmonisation"),
}


def lag_r(est, ref, max_lag_s=4.0):
    """best Pearson r over lags 0..max_lag (reference delayed), and r at zero lag"""
    best = -np.inf
    for L in range(0, int(max_lag_s * FS) + 1, 3):
        r = pearson(est[: est.size - L], ref[L:]) if L else pearson(est, ref)
        best = max(best, r)
    return pearson(est, ref), best


def in_artifact(ends, segs):
    bad = np.zeros(ends.size, bool)
    for a, b in segs:
        bad |= (ends - EVAL_WIN_S < b) & (ends > a)
    return bad


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-m3", action="store_true",
                    help="add Method 3 to existing results (RRWaveNet trains longest) and rebuild the tables")
    ap.add_argument("--skip-m3", action="store_true", help="run everything except Method 3")
    ap.add_argument("--tables-only", action="store_true")
    a = ap.parse_args()
    if a.only_m3:
        return add_m3()
    if a.tables_only:
        return tables()
    bank = ModelBank()
    abl_models = {t: load_model(os.path.join(ROOT, "models"), f"{t}_final", ABLATIONS[t][2])
                  for t in ABLATIONS if os.path.exists(os.path.join(ROOT, "models", f"{t}_final.npz"))}
    cases = sorted(f[:-4] for f in os.listdir(os.path.join(ROOT, "data", "capnobase")) if f.endswith(".npz"))
    wins, per_case, wave_rows = [], [], []
    t_all = time.time()
    for c in cases:
        t0 = time.time()
        d = np.load(os.path.join(ROOT, "data", "capnobase", c + ".npz"))
        ends = d["sf_x"].astype(float)
        sh = prepare(d["ppg"], float(d["fs_ppg"]), ends)
        ref = ref_rr_from_rr_trace(d["rr_ref_t"], d["rr_ref"], ends)
        m1 = run_m1(sh)
        m2 = run_m2(sh, bank)
        m3 = run_m3(sh, bank) if not a.skip_m3 else None
        m4 = run_m4(sh, bank, m1=m1)
        est = {"M1 RIIV": m1.rr_parts["RIIV"], "M1 RIAV": m1.rr_parts["RIAV"], "M1 RIFV": m1.rr_parts["RIFV"],
               "M1 fusion (mean)": m1.rr_parts["Fusion (mean)"], "M1 Smart Fusion": m1.rr,
               "Official Smart Fusion (Karlen)": d["sf_smart"], "Official fusion (Karlen)": d["sf_fusion"],
               "M2 CorrEncoder": m2.rr, "M3 RRWaveNet": m3.rr if m3 is not None else np.full(ends.size, np.nan),
               "M4 DL only": m4.rr_parts["CorrEncoder-mod (DL)"], "M4 proposed": m4.rr}
        waves = {"M1 Smart Fusion": m1.waveform, "M2 CorrEncoder": m2.waveform, "M4 proposed": m4.waveform}
        for tag, model in abl_models.items():
            w = _postfilter(_reconstruct(model, sh, ABLATIONS[tag][0], ABLATIONS[tag][1]))
            est[f"ablation: {tag}"] = rr_series_from_waveform(w, FS, ends)
            waves[f"ablation: {tag}"] = w
        art = in_artifact(ends, d["ppg_artifacts_s"])
        for i, e in enumerate(ends):
            row = {"case": c, "end_s": e, "ref": ref[i], "group": str(d["group"]), "ventilation": str(d["ventilation"]),
                   "ppg_artifact": bool(art[i]), "sqi_ok": sh.sqi_ok_frac[i]}
            row.update({k: v[i] for k, v in est.items()})
            wins.append(row)
        # waveform vs inverted capnogram (inspiration upwards), 0.05-1 Hz
        co2 = zscore(bandpass(-d["co2"].astype(float), 0.05, 1.0, float(d["fs_co2"]), order=2))
        n = min(co2.size, sh.ch30["n"])
        _, ti_x, te_x = breath_phases_labels(d["insp_start_s"], d["exp_start_s"])
        mx = summarise_phases(ti_x, te_x)
        pc = {"case": c, "group": str(d["group"]), "ventilation": str(d["ventilation"]), "age": float(d["age"]),
              "ref_rr_median": float(np.nanmedian(ref)), "expert_duty": mx.duty_cycle, "expert_ie": mx.ie_ratio,
              "sqi_ok_mean": float(np.nanmean(sh.sqi_ok_frac))}
        for k, w in waves.items():
            r0, rl = lag_r(w[:n], co2[:n])
            wave_rows.append({"case": c, "method": k, "r_zero_lag": r0, "r_best_lag_0_4s": rl})
            _, ti, te = breath_phases_extrema(w, FS)
            m = summarise_phases(ti, te)
            pc[f"{k} duty"], pc[f"{k} ie"] = m.duty_cycle, m.ie_ratio
        for k, v in est.items():
            pc[f"{k} mae"] = agreement(v, ref)["mae"]
        per_case.append(pc)
        print(f"{c} {pc['group'][:5]} ref {pc['ref_rr_median']:.1f} | " +  # noqa
              " ".join(f"{k.split()[0]}{'' if not k.startswith('M') else k.split()[1][:4]}:{pc[f'{k} mae']:.1f}"
                       for k in ("M1 Smart Fusion", "M2 CorrEncoder", "M3 RRWaveNet", "M4 proposed")) +
              f"  ({time.time() - t0:.0f}s)", flush=True)

    W = pd.DataFrame(wins)
    os.makedirs(RES, exist_ok=True)
    W.to_csv(os.path.join(RES, "capnobase_windows.csv"), index=False)
    pd.DataFrame(per_case).to_csv(os.path.join(RES, "capnobase_per_case.csv"), index=False)
    pd.DataFrame(wave_rows).to_csv(os.path.join(RES, "capnobase_waveform_per_case.csv"), index=False)
    tables()
    print(f"total {time.time() - t_all:.0f}s")


def add_m3():
    """Method 3 window estimates added to the existing window table."""
    bank = ModelBank()
    W = pd.read_csv(os.path.join(RES, "capnobase_windows.csv"), dtype={"case": str})
    P = pd.read_csv(os.path.join(RES, "capnobase_per_case.csv"), dtype={"case": str})
    W["case"] = W["case"].str.zfill(4)
    P["case"] = P["case"].str.zfill(4)
    for c in sorted(W.case.unique()):
        t0 = time.time()
        d = np.load(os.path.join(ROOT, "data", "capnobase", c + ".npz"))
        ends = d["sf_x"].astype(float)
        sh = prepare(d["ppg"], float(d["fs_ppg"]), ends)
        rr = run_m3(sh, bank).rr
        m = (W.case == c).to_numpy()
        W.loc[m, "M3 RRWaveNet"] = rr
        ref = W.loc[m, "ref"].to_numpy()
        P.loc[P.case == c, "M3 RRWaveNet mae"] = agreement(rr, ref)["mae"]
        print(c, f"M3 MAE {agreement(rr, ref)['mae']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    W.to_csv(os.path.join(RES, "capnobase_windows.csv"), index=False)
    P.to_csv(os.path.join(RES, "capnobase_per_case.csv"), index=False)
    tables()


def tables():
    W = pd.read_csv(os.path.join(RES, "capnobase_windows.csv"), dtype={"case": str})
    P = pd.read_csv(os.path.join(RES, "capnobase_per_case.csv"), dtype={"case": str})
    WR = pd.read_csv(os.path.join(RES, "capnobase_waveform_per_case.csv"), dtype={"case": str})
    methods = [k for k in W.columns if k not in ("case", "end_s", "ref", "group", "ventilation", "ppg_artifact", "sqi_ok")]

    def table(df, extra=None):
        rows = []
        for k in methods:
            a = agreement(df[k].to_numpy(), df["ref"].to_numpy())
            per = [agreement(g[k].to_numpy(), g["ref"].to_numpy())["mae"] for _, g in df.groupby("case")]
            a.update({"method": k, "n_cases": int(df.case.nunique()), "subject_mae_mean": float(np.nanmean(per)),
                      "subject_mae_sd": float(np.nanstd(per)), "worst_subject_mae": float(np.nanmax(per))})
            if extra:
                a.update(extra)
            rows.append(a)
        return pd.DataFrame(rows)

    main_t = table(W)
    main_t.to_csv(os.path.join(RES, "capnobase_rate.csv"), index=False)
    table(W[~W.ppg_artifact]).to_csv(os.path.join(RES, "capnobase_rate_clean.csv"), index=False)
    sub = []
    for col, vals in (("group", ["paediatric", "adult"]), ("ventilation", ["spontaneous", "controlled"])):
        for v in vals:
            sub.append(table(W[W[col] == v], {"subgroup": f"{col}={v}"}))
    med = W.groupby("case").ref.median()
    fast = med[med >= 20].index
    sub.append(table(W[W.case.isin(fast)], {"subgroup": "rate>=20 bpm (case median)"}))
    sub.append(table(W[~W.case.isin(fast)], {"subgroup": "rate<20 bpm (case median)"}))
    pd.concat(sub).to_csv(os.path.join(RES, "capnobase_rate_subgroups.csv"), index=False)

    tim = []
    for k in [c[:-5] for c in P.columns if c.endswith(" duty") and c != "expert_duty"]:
        e = (P[f"{k} duty"] - P["expert_duty"]).abs()
        ie = (P[f"{k} ie"] - P["expert_ie"]).abs()
        tim.append({"method": k, "duty_mae": float(e.mean()), "duty_r": pearson(P[f"{k} duty"], P["expert_duty"]),
                    "ie_mae": float(ie.mean()), "ie_r": pearson(P[f"{k} ie"], P["expert_ie"])})
    tim.append({"method": "best constant (cohort mean of the expert values, oracle)",
                "duty_mae": float((P.expert_duty - P.expert_duty.mean()).abs().mean()), "duty_r": np.nan,
                "ie_mae": float((P.expert_ie - P.expert_ie.mean()).abs().mean()), "ie_r": np.nan})
    pd.DataFrame(tim).to_csv(os.path.join(RES, "capnobase_timing.csv"), index=False)
    WR.groupby("method")[["r_zero_lag", "r_best_lag_0_4s"]].median().reset_index().to_csv(
        os.path.join(RES, "capnobase_waveform.csv"), index=False)
    pd.set_option("display.width", 220)
    print(main_t[["method", "mae", "rmse", "bias", "loa_low", "loa_high", "coverage", "within_2bpm",
                  "subject_mae_mean", "worst_subject_mae"]].round(2).to_string(index=False))
    print(pd.DataFrame(tim).round(3).to_string(index=False))
    print(WR.groupby("method")[["r_zero_lag", "r_best_lag_0_4s"]].median().round(3))


if __name__ == "__main__":
    main()
