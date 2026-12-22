"""
Data-driven method recommendation ("based on the CSV numeric data, the model recommends which
method to use" - proposed-model notes, 29-08-2026).

From the window-level validation results of the test datasets (CapnoBase, and WESAD when
available) it tabulates, for every condition the app can observe on a new recording,
how each method performed:
  quality   : 'good' when >= 50 % of the 10 s SQI windows inside the 32 s window pass, else 'poor'
  rate_band : 'fast' when Method 4's network estimates >= 20 breaths/min, else 'normal'
              (the estimate, not the reference, because that is what is known at run time)
Method 4 appears twice: with its quality gate (m4) and with the gate switched off (m4open).
score = MAE + 2 x (share of windows without an answer); the lowest score is recommended.
Output: results/recommender_table.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
COLS = {"m1": "M1 Smart Fusion", "m2": "M2 CorrEncoder", "m3": "M3 RRWaveNet", "m4": "M4 proposed",
        "m4open": "M4 DL only"}          # m4open = Method 4 with its quality gate switched off


def frames():
    out = []
    p = os.path.join(RES, "capnobase_windows.csv")
    if os.path.exists(p):
        w = pd.read_csv(p)
        out.append(pd.DataFrame({"dataset": "CapnoBase", "ref": w.ref, "sqi_ok": w.sqi_ok,
                                 **{k: w[c] for k, c in COLS.items()}}))
    p = os.path.join(RES, "wesad_resp_windows.csv")
    if os.path.exists(p):
        w = pd.read_csv(p)
        out.append(pd.DataFrame({"dataset": "WESAD", "ref": w.ref, "sqi_ok": w.sqi_ok,
                                 **{k: w["m4_dl" if k == "m4open" else k] for k in COLS}}))
    return pd.concat(out, ignore_index=True) if out else None


def main():
    W = frames()
    if W is None:
        raise SystemExit("no window-level results yet")
    W = W[np.isfinite(W.ref)]
    W["quality"] = np.where(W.sqi_ok.fillna(0) >= 0.5, "good", "poor")
    W["rate_band"] = np.where(W.m4open >= 20, "fast", "normal")      # Method 4's own estimate, known at run time
    rows = []
    for (q, b), g in W.groupby(["quality", "rate_band"]):
        for k in COLS:
            ok = np.isfinite(g[k])
            mae = float(np.abs(g.loc[ok, k] - g.loc[ok, "ref"]).mean()) if ok.any() else np.nan
            cov = float(ok.mean())
            rows.append({"quality": q, "rate_band": b, "method": k, "mae": mae, "coverage": cov,
                         "n_windows": int(len(g)), "datasets": "+".join(sorted(g.dataset.unique())),
                         "score": mae + 2 * (1 - cov) if np.isfinite(mae) else np.inf})
    T = pd.DataFrame(rows).sort_values(["quality", "rate_band", "score"])
    T.to_csv(os.path.join(RES, "recommender_table.csv"), index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
