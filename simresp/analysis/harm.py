"""Harmonic locking on CapnoBase: which multiple of the true rate does every window report?"""

from conf import *
import pandas as pd

D = build_test_cache()
R = pickle.load(open(OUT + "/final_windows.pkl", "rb"))
c = pd.read_csv(ROOT + "/results/capnobase_windows.csv")
c["case"] = c.case.astype(str).str.zfill(4)
r = np.concatenate([q["ref"] for q in D["capno"]])
ids = np.concatenate([[q["id"]] * len(q["ref"]) for q in D["capno"]])
assert (ids == c.case.values).all()
E = {
    "Smart Fusion": c["Official Smart Fusion (Karlen)"].values,
    "CorrEncoder": None,
    "RRWaveNet": c["M3 RRWaveNet"].values,
    "Real+scaling": None,
    "S_full_3ch_s0": None,
    "S_full_3ch_s1": None,
    "S_full_3ch_s2": None,
}
rows = []
for k, e in E.items():
    if e is None:
        e = np.concatenate([x["est"] for x in R[k]["capno"]])
    for lab, m in (
        ("all", np.isfinite(r)),
        ("slow (<=12)", r <= 12.5),
        ("12.5-25", (r > 12.5) & (r <= 25)),
        ("fast (>25)", r > 25),
    ):
        ok = m & np.isfinite(e)
        q = e[ok] / r[ok]
        tight = lambda a: np.mean(np.abs(q / a - 1) <= 0.05)
        rows.append(
            dict(
                method=k,
                band=lab,
                n=int(ok.sum()),
                correct=tight(1),
                double=tight(2),
                triple=tight(3),
                half=tight(0.5),
                mae=np.abs(e[ok] - r[ok]).mean(),
            )
        )
T = pd.DataFrame(rows)
T.to_csv(OUT + "/harmonic_classes.csv", index=False)
print(T.round(3).to_string(index=False))
