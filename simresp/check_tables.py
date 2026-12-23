"""
Recompute the main numbers of the paper from results/window_rates.csv (one row per window of 32 s).

    python check_tables.py

Needs only NumPy and pandas. Compare the output with Table 3, Section 3.4 and Section 3.5 of the paper.
"""
import os

import numpy as np
import pandas as pd

T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "window_rates.csv"))
T["constant"] = 17.98                                     # median rate of the BIDMC patients
T["simresp_answered"] = T.simresp.where(T.simresp_confidence >= 0.6)
METHODS = ["smart_fusion", "modulation_median", "constant", "correncoder", "rrwavenet", "simresp", "simresp_answered"]

print("TABLE 3: mean absolute error (breaths/min), share of windows answered, slope over persons")
print("(the constant on BIDMC is cross-validated in the paper, so 2.30 there can differ in the last digit)\n")
for name, g in T.groupby("data_set", sort=False):
    g = g[g.reference.notna()]
    print(f"{name}: {g.record.nunique()} persons, {len(g)} windows")
    for m in METHODS:
        ok = g[m].notna()
        if not ok.any():
            print(f"   {m:18s} not repeated by us")
            continue
        per = g[ok].groupby("record")[["reference", m]].median()
        slope = 0.0 if m == "constant" else np.polyfit(per.reference, per[m], 1)[0]
        print(f"   {m:18s} {np.abs(g[m] - g.reference)[ok].mean():5.2f}   {100 * ok.mean():4.0f} %   slope {slope:5.2f}")

print("\nSECTION 3.2: slow breathing in CapnoBase (reference up to 12.5 breaths/min)")
g = T[(T.data_set == "CapnoBase") & (T.reference <= 12.5)]
for m in ("correncoder", "simresp"):
    x = g[m] / g.reference
    print(f"   {m:18s} reported at twice the rate: {100 * (np.abs(x / 2 - 1) <= .05).mean():3.0f} %   correct: {100 * (np.abs(x - 1) <= .05).mean():3.0f} %")

print("\nSECTION 3.5: MIMIC PERform, error by breathing rate")
g = T[T.data_set == "MIMIC PERform"]
for lab, k in (("slow, up to 12.5", g.reference <= 12.5), ("12.5 to 25", (g.reference > 12.5) & (g.reference <= 25)), ("fast, above 25", g.reference > 25)):
    e = {m: np.abs(g[m] - g.reference)[k & g[m].notna()].mean() for m in ("constant", "correncoder", "simresp", "simresp_answered")}
    print(f"   {lab:18s} {k.sum():4d} windows   " + "   ".join(f"{m} {v:.2f}" for m, v in e.items()))

print("\nDoes low confidence go with large errors? (Spearman rank correlation)")
for name, g in T.groupby("data_set", sort=False):
    g = g[g.reference.notna()]
    r = {m: -np.abs(g[m] - g.reference).rank().corr(g[m + "_confidence"].rank()) for m in ("simresp", "correncoder")}
    print(f"   {name:14s} SimResp {r['simresp']:.2f}   CorrEncoder {r['correncoder']:.2f}")
