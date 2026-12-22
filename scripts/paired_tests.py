"""
Paired statistics quoted in the README, computed from the tables in results/:

  * two-sided Wilcoxon signed-rank tests on the breathing-rate error of each CapnoBase case
    (results/capnobase_per_case.csv) and on the stress accuracy of each WESAD participant
    (results/wesad_stress_per_subject.csv, random forest, no subject normalisation);
  * how well a single breathing feature separates stress from non-stress on WESAD
    (direction-free ROC AUC = max(AUC, 1 - AUC); results/wesad_stress_features.csv).

The tests are exploratory: there is no correction for multiple comparisons.

  python scripts/paired_tests.py        ->  results/paired_tests.json
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def paired(a, b) -> dict:
    """Wilcoxon signed-rank test of a against b (lower is better for errors)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    st = wilcoxon(a[ok], b[ok])
    return {"n": int(ok.sum()), "median_a": float(np.median(a[ok])), "median_b": float(np.median(b[ok])),
            "a_lower": int(np.sum(a[ok] < b[ok])), "W": float(st.statistic), "p": float(st.pvalue)}


def main() -> dict:
    out = {}
    cb = pd.read_csv(os.path.join(RES, "capnobase_per_case.csv"), dtype={"case": str})
    out["capnobase_rate_error"] = {
        "M4 vs M3": paired(cb["M4 proposed mae"], cb["M3 RRWaveNet mae"]),
        "M4 vs M2": paired(cb["M4 proposed mae"], cb["M2 CorrEncoder mae"]),
        "M2 vs M3": paired(cb["M2 CorrEncoder mae"], cb["M3 RRWaveNet mae"]),
        "M1 Smart Fusion vs M4": paired(cb["M1 Smart Fusion mae"], cb["M4 proposed mae"]),
    }

    st = pd.read_csv(os.path.join(RES, "wesad_stress_per_subject.csv"))
    acc = st.pivot(index="subject", columns="feature_set", values="accuracy")
    prv = acc["PRV only"]
    # for accuracy, higher is better: test the gain over PRV alone
    out["wesad_stress_accuracy_vs_prv_only"] = {
        "PRV + M4 breathing": paired(-acc["PRV + breathing (M4 proposed)"], -prv),
        "PRV + chest-belt breathing": paired(-acc["PRV + chest-belt breathing (oracle)"], -prv),
        "PRV + M4 breathing + EDA + TEMP + ACC": paired(-acc["PRV + M4 breathing + EDA + TEMP + ACC"], -prv),
    }
    for v in out["wesad_stress_accuracy_vs_prv_only"].values():
        v["median_a"], v["median_b"] = -v["median_a"], -v["median_b"]
        v["a_higher"] = v.pop("a_lower")

    ft = pd.read_csv(os.path.join(RES, "wesad_stress_features.csv"))
    lab = ft[ft.label.isin([1, 2, 3])]                 # baseline, stress, amusement
    y = (lab.label == 2).astype(int)
    auc = {}
    for feat in ("rate", "interval_sd"):
        auc[feat] = {}
        for src in ("belt", "m1", "m2", "m4"):
            v = lab[f"{src}_{feat}"]
            ok = v.notna()
            a = roc_auc_score(y[ok], v[ok])
            auc[feat][src] = {"auc": round(float(max(a, 1 - a)), 4), "higher_in_stress": bool(a >= 0.5)}
    out["stress_single_feature_auc"] = auc

    with open(os.path.join(RES, "paired_tests.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    o = main()
    for group, tests in o.items():
        print(group)
        for name, t in tests.items():
            print(f"  {name:40s} {json.dumps(t)}")
