"""Stress detection on WESAD with breathing features from the simulation-trained network (same windows, features,
classifier and leave-one-subject-out scheme as scripts/train_stress.py)."""

import sys
from common import *
import pandas as pd
from scripts.train_stress import loso
from breathscope.stress import resp_features, columns_for
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)
tag = sys.argv[1]
D = build_test_cache()
RW = pickle.load(open(OUT + "/final_windows.pkl", "rb"))[tag]["wesad"]
RW = {x["id"]: x["wave"] for x in RW}
F = pd.read_csv(ROOT + "/results/wesad_stress_features.csv")
q = {r["id"]: r for r in D["wesad"]}
rows = []
W = {}
for s, g in F.groupby("subject", sort=False):
    r = q[s]
    w = RW[s].astype(float)
    W[s] = w
    rr = spectral_rates(w, r["ends"])
    for i, a, b in zip(g.index, g.t0, g.t1):
        d = resp_features(w, 30.0, a, b, r["ends"], rr, prefix="s")
        d["i"] = i
        rows.append(d)
S = pd.DataFrame(rows).set_index("i")
F = F.join(S)
F.to_csv(OUT + f"/wesad_features_{tag}.csv", index=False)
sets = {
    "PRV": ["prv_"],
    "PRV + CorrEncoder breathing": ["prv_", "m2_"],
    "PRV + real+scaling breathing": ["prv_", "m4_"],
    "PRV + SimResp breathing": ["prv_", "s_"],
    "PRV + belt breathing": ["prv_", "belt_"],
    "SimResp breathing only": ["s_"],
    "belt breathing only": ["belt_"],
}
res, per = [], {}
for k, pf in sets.items():
    c = columns_for(F, pf)
    r, full, p = loso(F, c, "rf", False)
    per[k] = p.set_index("subject").accuracy
    res.append(dict(features=k, n=len(c), acc=r["accuracy"], f1=r["f1_macro"], auc=r["auc"], lo=np.nan))
    print(
        k,
        len(c),
        {a: round(r[a], 3) for a in ("accuracy", "f1_macro", "auc")},
        "p vs PRV",
        (
            "-"
            if k == "PRV"
            else round(wilcoxon(per[k], per["PRV"]).pvalue, 3) if (per[k] - per["PRV"]).abs().sum() > 0 else 1
        ),
        flush=True,
    )
pd.DataFrame(res).to_csv(OUT + f"/stress_{tag}.csv", index=False)
pd.DataFrame(per).to_csv(OUT + f"/stress_per_subject_{tag}.csv")
L = F[F.label.isin([1, 2, 3])]
y = (L.label == 2).astype(int)
for c in ("belt_interval_sd", "s_interval_sd", "m4_interval_sd", "belt_rate", "s_rate_est"):
    if c in L:
        v = L[c]
        o = v.notna()
        a = roc_auc_score(y[o], v[o])
        print(
            c,
            "single-feature AUC",
            round(max(a, 1 - a), 2),
            "r with belt",
            (
                round(
                    np.corrcoef(
                        L.loc[o, c].fillna(0),
                        L.loc[o, c.replace("s_", "belt_").replace("m4_", "belt_").replace("rate_est", "rate")].fillna(
                            0
                        ),
                    )[0, 1],
                    2,
                )
                if not c.startswith("belt")
                else ""
            ),
        )
