"""
Dissertation figures (PNG, 200 dpi) from the CSV results -> results/figures/.
Every number in a figure comes from a results/*.csv file written by the evaluation scripts.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
C = {"m1": "#eb6834", "m2": "#6250d6", "m3": "#008300", "m4": "#2a78d6"}
NAMES = {"M1 Smart Fusion": "m1", "M2 CorrEncoder": "m2", "M3 RRWaveNet": "m3", "M4 proposed": "m4"}
INK, MUTED, RULE, REF, PULSE = "#1D2B33", "#5E6B73", "#DDE4E1", "#4A555C", "#B3263A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.axisbelow": True})


def csv(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig_framework():
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=1.6))
        ax.text(x + 0.14, y + h - 0.2, title, fontsize=10, fontweight="bold", color=INK, va="top")
        ax.text(x + 0.14, y + h - 0.6, body, fontsize=8.3, color=MUTED, va="top", linespacing=1.4)

    box(0.1, 1.0, 2.35, 2.4, "1  Patient PPG data", ".mat, .csv or a wearable's\nraw export\n\nresample and filter\nbeat detection (MSPTD)\nsignal quality (SQI)", PULSE)
    ys = [3.2, 2.35, 1.5, 0.35]
    labels = [("M1  Smart Fusion", "Karlen et al., 2013", "m1"), ("M2  CorrEncoder", "Davies & Mandic, 2023", "m2"),
              ("M3  RRWaveNet", "Osathitporn et al., 2023", "m3"),
              ("M4  Proposed, always on", "modulation-aware CorrEncoder\nwith a quality gate", "m4")]
    ax.text(2.95, 4.15, "2  Method selection", fontsize=10, fontweight="bold", color=INK)
    for y, (t, sub_, k) in zip(ys, labels):
        h = 0.66 if k != "m4" else 0.92
        ax.add_patch(FancyBboxPatch((2.95, y - 0.05), 2.75, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=C[k] if k == "m4" else "white", ec=C[k], lw=1.6))
        ax.text(3.08, y + h - 0.18, t, fontsize=9, fontweight="bold", color="white" if k == "m4" else INK, va="top")
        ax.text(3.08, y + h - 0.44, sub_, fontsize=7.8, color="white" if k == "m4" else MUTED, va="top", linespacing=1.3)
    box(6.25, 1.0, 2.75, 2.4, "3  Files per patient", "Dataset / Patient / Method /\n   waveform.csv\n   rr.csv, breaths.csv\n   features.csv\n   plot.png\ncomparison and recommendation", REF)
    box(9.55, 1.0, 2.35, 2.4, "4  Stress analysis", "60 s windows\nPRV + breathing features\n(+ EDA, TEMP, ACC)\nrandom forest trained on\nWESAD, leave-one-subject-\nout validated: P(stress)", PULSE)
    for x0, x1 in ((2.45, 2.95), (5.7, 6.25), (9.0, 9.55)):
        ax.annotate("", xy=(x1, 2.2), xytext=(x0, 2.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    save(fig, "fig01_framework.png")


def fig_capnobase_bars():
    t = csv("capnobase_rate.csv")
    if t is None:
        return
    t = t[t.method.isin(NAMES)].set_index("method").loc[[m for m in NAMES if m in set(t.method)]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(t))[::-1]
    ax[0].barh(y, t["mae"], color=[C[NAMES[m]] for m in t.index], height=0.55)
    ax[0].errorbar(t["subject_mae_mean"], y, fmt="none")
    for yy, v in zip(y, t["mae"]):
        ax[0].text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax[0].set_yticks(y, t.index)
    ax[0].set_xlabel("mean absolute error (breaths/min)")
    ax[0].set_title("Breathing rate on CapnoBase (unseen test set)")
    ax[1].barh(y, t["coverage"] * 100, color=[C[NAMES[m]] for m in t.index], height=0.55)
    for yy, v in zip(y, t["coverage"] * 100):
        ax[1].text(v + 1, yy, f"{v:.0f} %", va="center", fontsize=9, color=INK)
    ax[1].set_yticks(y, [""] * len(y))
    ax[1].set_xlim(0, 110)
    ax[1].set_xlabel("windows with an answer (%)")
    ax[1].set_title("Coverage")
    fig.tight_layout()
    save(fig, "fig03_capnobase_mae_coverage.png")


def fig_bland_altman():
    W = csv("capnobase_windows.csv")
    if W is None:
        return
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    for ax, (name, k) in zip(axs.ravel(), NAMES.items()):
        if name not in W:
            ax.axis("off")
            continue
        e, r = W[name].to_numpy(float), W["ref"].to_numpy(float)
        ok = np.isfinite(e) & np.isfinite(r)
        m, d = (e[ok] + r[ok]) / 2, e[ok] - r[ok]
        ax.scatter(m, d, s=5, alpha=0.25, color=C[k], linewidths=0)
        b, sd = d.mean(), d.std(ddof=1)
        for yv, ls in ((b, "-"), (b + 1.96 * sd, "--"), (b - 1.96 * sd, "--")):
            ax.axhline(yv, color=INK if ls == "-" else MUTED, ls=ls, lw=1)
        ax.text(0.98, 0.95, f"bias {b:+.2f}\nLoA {b - 1.96 * sd:+.1f} to {b + 1.96 * sd:+.1f}\nn = {ok.sum()}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
        ax.set_title(name)
        ax.set_ylim(-30, 30)
    for ax in axs[1]:
        ax.set_xlabel("mean of method and reference (breaths/min)")
    for ax in axs[:, 0]:
        ax.set_ylabel("method - reference")
    fig.tight_layout()
    save(fig, "fig04_bland_altman_capnobase.png")


def fig_subgroups():
    s = csv("capnobase_rate_subgroups.csv")
    if s is None:
        return
    groups = ["group=paediatric", "group=adult", "ventilation=spontaneous", "ventilation=controlled",
              "rate>=20 bpm (case median)", "rate<20 bpm (case median)"]
    labels = ["children", "adults", "spontaneous", "controlled", "fast (>= 20)", "normal (< 20)"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.2
    x = np.arange(len(groups))
    for i, (name, k) in enumerate(NAMES.items()):
        v = [s[(s.subgroup == g) & (s.method == name)]["mae"].mean() for g in groups]
        ax.bar(x + (i - 1.5) * w, v, width=w * 0.92, color=C[k], label=name)
    ax.set_xticks(x, labels)
    ax.set_ylabel("MAE (breaths/min)")
    ax.set_title("CapnoBase breathing-rate error by subgroup")
    ax.legend(ncol=4, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig05_subgroups.png")


def fig_example():
    from breathscope.io_data import load_record
    from breathscope.methods import analyse, ModelBank
    from breathscope.signals import bandpass, zscore
    rec = load_record("CapnoBase", "0009")
    sh, outs = analyse(rec.ppg, rec.fs, methods=("m1", "m2", "m3", "m4"), bank=ModelBank())
    t0, t1 = 120, 160
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [1, 1.4, 1.3]})
    a, b = int(t0 * sh.fs), int(t1 * sh.fs)
    ax[0].plot(np.arange(a, b) / sh.fs, sh.ppg_filt[a:b], color=PULSE, lw=0.9)
    ax[0].set_title("PPG input (finger, CapnoBase case 0009, 4-year-old)")
    r = zscore(bandpass(rec.ref_resp, 0.05, 1.0, rec.fs_ref, order=2))
    ra, rb = int(t0 * rec.fs_ref), int(t1 * rec.fs_ref)
    ax[1].plot(np.arange(ra, rb) / rec.fs_ref, r[ra:rb], color=REF, lw=2.2, label="capnogram (inverted)")
    for k in ("m1", "m2", "m4"):
        w = outs[k].waveform
        ax[1].plot(np.arange(int(t0 * 30), int(t1 * 30)) / 30, w[int(t0 * 30):int(t1 * 30)], color=C[k],
                   lw=2.2 if k == "m4" else 1.2, label={"m1": "M1 modulations (mean)", "m2": "M2 CorrEncoder", "m4": "M4 proposed"}[k])
    ax[1].legend(ncol=4, fontsize=8, loc="upper left")
    ax[1].set_title("Breathing waveforms (z-score, inspiration up)")
    ref_rr = rec.ref_rr_fn(sh.ends)
    ax[2].plot(sh.ends, ref_rr, color=REF, lw=2.4, label="reference")
    for k, o in outs.items():
        ax[2].plot(sh.ends, o.rr, color=C[k], lw=1.8 if k == "m4" else 1, label={"m1": "M1", "m2": "M2", "m3": "M3", "m4": "M4"}[k])
    ax[2].set_xlabel("time (s)")
    ax[2].set_ylabel("breaths/min")
    ax[2].set_title("Breathing rate over the whole recording (32 s windows, 3 s steps)")
    ax[2].legend(ncol=5, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig02_example_capnobase_0009.png")


def fig_ablation():
    t = csv("capnobase_rate.csv")
    if t is None:
        return
    rows = [("M2 CorrEncoder", "M2: official CorrEncoder (PPG only, MSE)"),
            ("ablation: abl_m2_harm", "M2 + polarity-harmonised targets"),
            ("ablation: abl_ppg_noaug", "Rehan CorrEncoder, PPG only, harmonised"),
            ("ablation: abl_4ch_noaug", "+ modulation channels"),
            ("ablation: abl_ppg_aug", "PPG only + augmentation"),
            ("ablation: abl_4ch_aug_nosmooth", "4 channels + augmentation, no smoothness"),
            ("ablation: abl_noharm", "full M4 network, no harmonisation"),
            ("M4 DL only", "M4 network (4 ch + aug + smoothness + harmonised)"),
            ("M4 proposed", "M4 + quality gate (final method)")]
    rows = [(m, l) for m, l in rows if m in set(t.method)]
    if not rows:
        return
    v = [t[t.method == m]["mae"].iloc[0] for m, _ in rows]
    cov = [t[t.method == m]["coverage"].iloc[0] for m, _ in rows]
    fig, ax = plt.subplots(figsize=(9, 0.5 + 0.45 * len(rows)))
    y = np.arange(len(rows))[::-1]
    cols = [C["m2"] if m.startswith("M2") else (C["m4"] if m.startswith("M4") else "#86b6ef") for m, _ in rows]
    ax.barh(y, v, color=cols, height=0.6)
    for yy, vv, cc in zip(y, v, cov):
        ax.text(vv + 0.05, yy, f"{vv:.2f}" + (f"  ({cc * 100:.0f} % answered)" if cc < 0.995 else ""),
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [l for _, l in rows])
    ax.set_xlabel("CapnoBase breathing-rate MAE (breaths/min)")
    ax.set_title("What each part of Method 4 contributes (ablation)")
    fig.tight_layout()
    save(fig, "fig06_ablation.png")


def fig_wesad():
    t = csv("wesad_resp_rate.csv")
    if t is not None:
        conds = [c for c in ("MAE baseline", "MAE stress", "MAE amusement", "MAE meditation") if c in t]
        fig, ax = plt.subplots(figsize=(9, 3.2))
        x = np.arange(len(conds))
        for i, (name, k) in enumerate(NAMES.items()):
            row = t[t.method == name]
            if len(row):
                ax.bar(x + (i - 1.5) * 0.2, row[conds].iloc[0].to_numpy(float), width=0.18, color=C[k], label=name)
        ax.set_xticks(x, [c.replace("MAE ", "") for c in conds])
        ax.set_ylabel("MAE (breaths/min)")
        ax.set_title("Breathing rate from a wrist PPG (WESAD) vs chest belt")
        ax.legend(ncol=4, fontsize=8.5)
        fig.tight_layout()
        save(fig, "fig07_wesad_rr_by_condition.png")
    s = csv("wesad_stress_results.csv")
    if s is not None:
        s = s[(s.classifier == "random forest") & (~s.subject_normalised)]
        fig, ax = plt.subplots(figsize=(9, 0.6 + 0.42 * len(s)))
        y = np.arange(len(s))[::-1]
        cols = [C["m4"] if "M4" in f else ("#86b6ef" if "PRV" in f else MUTED) for f in s.feature_set]
        ax.barh(y, s.f1_macro, color=cols, height=0.6)
        for yy, f1, acc in zip(y, s.f1_macro, s.accuracy):
            ax.text(f1 + 0.005, yy, f"F1 {f1:.3f}  acc {acc:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y, s.feature_set)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("macro F1, stress vs non-stress (leave-one-subject-out)")
        ax.set_title("Stress detection on WESAD - which features help")
        fig.tight_layout()
        save(fig, "fig08_stress_feature_sets.png")


def fig_rate_prior():
    """Per-case median estimate vs reference: learned models drift towards the breathing rates
    they were trained on (BIDMC, about 12-25 breaths/min)."""
    W = csv("capnobase_windows.csv")
    B = csv("bidmc_cv_windows.csv")
    if W is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    g = W.groupby("case")
    ref = g.ref.median()
    lim = [0, 50]
    ax[0].plot(lim, lim, color=RULE, lw=1.2, zorder=0)
    for name, k in NAMES.items():
        if name in W and W[name].notna().any():
            ax[0].scatter(ref, g[name].median(), s=28, color=C[k], label=name, alpha=0.9, edgecolor="white", linewidth=0.8)
    ax[0].set_xlim(lim)
    ax[0].set_ylim(lim)
    ax[0].set_xlabel("reference breathing rate, case median (breaths/min)")
    ax[0].set_ylabel("estimated, case median")
    ax[0].set_title("CapnoBase: estimate vs reference per patient")
    ax[0].legend(fontsize=8, loc="upper left")
    if B is not None:
        bins = np.arange(0, 51, 2)
        ax[1].hist(B.ref.dropna(), bins=bins, color="#86b6ef", edgecolor="white", density=True, label="BIDMC (training)")
        ax[1].hist(W.ref.dropna(), bins=bins, histtype="step", color=INK, lw=1.6, density=True, label="CapnoBase (test)")
        ax[1].set_xlabel("reference breathing rate (breaths/min)")
        ax[1].set_ylabel("share of windows")
        ax[1].set_title("Breathing rates seen in training vs test")
        ax[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig09_rate_prior.png")


if __name__ == "__main__":
    fig_rate_prior()
    fig_framework()
    fig_example()
    fig_capnobase_bars()
    fig_bland_altman()
    fig_subgroups()
    fig_ablation()
    fig_wesad()
