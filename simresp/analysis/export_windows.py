"""One table with every window of every recording: reference rate and the rate reported by every method."""

from conf import *
import pandas as pd

D = build_test_cache()
R = pickle.load(open(OUT + "/final_windows.pkl", "rb"))
MD = pickle.load(open(OUT + "/median_rates.pkl", "rb"))
C = pd.read_csv(ROOT + "/results/capnobase_windows.csv")
W = pd.read_csv(ROOT + "/results/wesad_resp_windows.csv")
J = lambda s, ds, f="est": np.concatenate([x[f] for x in s[ds]])
out = []
for ds, name in (("bidmc", "BIDMC"), ("capno", "CapnoBase"), ("wesad", "WESAD")):
    T = pd.DataFrame(
        dict(
            data_set=name,
            record=np.concatenate([[q["id"]] * len(q["ref"]) for q in D[ds]]),
            window_end_s=np.concatenate([q["ends"] for q in D[ds]]),
            reference=np.concatenate([q["ref"] for q in D[ds]]),
            smart_fusion=np.concatenate([q["sf"] if ds == "capno" else q["m1"] for q in D[ds]]),
            modulation_median=J(MD, ds),
            correncoder=J(R["CorrEncoder CV" if ds == "bidmc" else "CorrEncoder"], ds),
        )
    )
    T["rrwavenet"] = np.nan if ds == "bidmc" else C["M3 RRWaveNet"].values if ds == "capno" else W["m3"].values
    T["simresp"] = J(R["SimResp"], ds)
    T["simresp_confidence"] = J(R["SimResp"], ds, "conf")
    T["correncoder_confidence"] = J(R["CorrEncoder CV" if ds == "bidmc" else "CorrEncoder"], ds, "conf")
    out.append(T)
# MIMIC PERform adults: one reading per recording of 32 s; "record" is the patient number of the data set
MD_ = pickle.load(open(os.path.join(CACHE, "mimic_aj.pkl"), "rb"))
MR = pickle.load(open(OUT + "/mimic_aj_windows.pkl", "rb"))
c = lambda k, f="est": np.concatenate([x[f] for x in MR[k]])
out.insert(
    2,
    pd.DataFrame(
        dict(
            data_set="MIMIC PERform",
            record=np.concatenate([[q["id"]] * len(q["ref"]) for q in MD_]),
            window_end_s=np.concatenate([q["ends"] for q in MD_]),
            reference=np.concatenate([q["ref"] for q in MD_]),
            smart_fusion=np.concatenate([q["m1"] for q in MD_]),
            modulation_median=c("med"),
            correncoder=c("CorrEncoder"),
            rrwavenet=c("RRWaveNet"),
            simresp=c("SimResp"),
            simresp_confidence=c("SimResp", "conf"),
            correncoder_confidence=c("CorrEncoder", "conf"),
        )
    ),
)
T = pd.concat(out)
T.to_csv(OUT + "/window_rates.csv", index=False, float_format="%.6f")
print(
    T.groupby("data_set")
    .apply(
        lambda g: pd.Series(
            {
                c: np.nanmean(np.abs(g[c] - g.reference)[np.isfinite(g[c])]) if g[c].notna().any() else np.nan
                for c in ("smart_fusion", "modulation_median", "correncoder", "rrwavenet", "simresp")
            }
        ),
        include_groups=False,
    )
    .round(2)
)
print(len(T))
