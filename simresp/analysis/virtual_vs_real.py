"""Does the virtual-patient test predict what a method reports for real patients? For every CapnoBase case the report expected from the
virtual patients (ratio of reported to true rate at the nearest tested rate) is compared with the median report for the real recording.
"""

from conf import *
import pandas as pd

D = build_test_cache()
R = pickle.load(open(OUT + "/final_windows.pkl", "rb"))
C = pd.read_csv(ROOT + "/results/capnobase_windows.csv")
C["case"] = C.case.astype(str).str.zfill(4)
MD = pickle.load(open(OUT + "/median_rates.pkl", "rb"))
ref = np.array([np.nanmedian(q["ref"]) for q in D["capno"]])
rows = []


def actual(n):
    if n in ("CorrEncoder", "SimResp"):
        return np.array([np.nanmedian(x["est"]) for x in R[n]["capno"]])
    if n == "RRWaveNet":
        return C.groupby("case")["M3 RRWaveNet"].median().reindex([q["id"] for q in D["capno"]]).values
    if n == "Smart Fusion":
        return np.array([np.nanmedian(q["m1"]) for q in D["capno"]])
    p = f"{OUT}/runs/{n}.pkl"
    E = pickle.load(open(p, "rb"))["est"] if os.path.exists(p) else {}
    return np.array([np.nanmedian(np.asarray(e)) for e in E["capno"]]) if "capno" in E else None


for shape in ("sine", "short", "long"):
    T = pd.read_csv(f"{OUT}/virtual_{shape}.csv").groupby("rate").median().drop(columns="k")
    r = T.index.values
    near = np.array([np.abs(r - x).argmin() for x in ref])
    for n in T.columns:
        act = actual(n)
        if act is None:
            continue
        pred = T[n].values[near] / r[near] * ref if n != "RRWaveNet" else T[n].values[near]
        ok = np.isfinite(pred) & np.isfinite(act)
        e = np.abs(pred - act)[ok]
        q = act / ref
        pq = pred / ref
        rows.append(
            dict(
                shape=shape,
                net=n,
                n=int(ok.sum()),
                within2=int((e <= 2).sum()),
                true_within2=int((np.abs(ref - act)[ok] <= 2).sum()),
                median_diff=float(np.median(e)),
                slow_dbl_pred=float(np.mean(np.abs(pq[ref <= 12.5] / 2 - 1) <= 0.1)),
                slow_dbl_act=float(np.mean(np.abs(q[ref <= 12.5] / 2 - 1) <= 0.1)),
            )
        )
Q = pd.DataFrame(rows)
Q.to_csv(OUT + "/virtual_vs_real.csv", index=False)
print(Q.round(2).to_string(index=False))
