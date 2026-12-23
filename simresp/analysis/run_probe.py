"""Apply the two probes to the four stored methods (M1-M4)."""

from probe import *
import pandas as pd

torch.set_num_threads(1)
folds = json.load(open(ROOT + "/models/bidmc_folds.json"))
M = {
    "M2": (load_torch("m2_official_final", "official"), [0], "minmax"),
    "M4": (load_torch("m4_proposed_final", "rehan"), [0, 1, 2, 3], "zscore"),
}
F = {
    "M2": [load_torch(f"m2_official_fold{k}", "official") for k in range(5)],
    "M4": [load_torch(f"m4_proposed_fold{k}", "rehan") for k in range(5)],
}
m3 = load_torch("m3_rrwavenet_bidmc", "rrwavenet")
D = build_test_cache()
refmed = {ds: {r["id"]: np.nanmedian(r["ref"]) for r in D[ds]} for ds in ("bidmc", "capno")}
rows = []
for ds in ("capno", "bidmc"):
    for r in stim_real(ds):
        row = dict(
            ds=ds,
            id=r["id"],
            s=r["s"],
            ref=refmed[ds][r["id"]] * r["s"],
            hr=r["hr"],
            M1=np.nanmedian(r["m1"]) if np.isfinite(r["m1"]).any() else np.nan,
            M1f=np.nanmedian(r["m1f"]),
        )
        for k, (m, ci, nm) in M.items():
            mm = m if ds == "capno" else F[k][folds[r["id"]]]
            row[k] = np.nanmedian(spectral_rates(reconstruct(mm, r["ch"], ci, nm), r["ends"]))
        if ds == "capno":
            row["M3"] = np.nanmedian(rates_m3(m3, r["ppg50"], r["ends"]))
        rows.append(row)
P1 = pd.DataFrame(rows)
P1.to_csv(OUT + "/probe_playback.csv", index=False)
rows = []
for r in stim_synth():
    row = dict(
        hr=r["hr"],
        rr=r["rr"],
        k=r["k"],
        M1=np.nanmedian(r["m1"]) if np.isfinite(r["m1"]).any() else np.nan,
        M3=np.nanmedian(rates_m3(m3, r["ppg50"], r["ends"])),
    )
    for k, (m, ci, nm) in M.items():
        row[k] = np.nanmedian(spectral_rates(reconstruct(m, r["ch"], ci, nm), r["ends"]))
    rows.append(row)
P2 = pd.DataFrame(rows)
P2.to_csv(OUT + "/probe_synthetic.csv", index=False)
print("synthetic, HR 80: median estimate per true rate")
print(P2[P2.hr == 80].groupby("rr")[["M1", "M2", "M3", "M4"]].median().round(1).T.to_string())
print("synthetic, RR 15: median estimate per pulse rate")
print(P2[P2.rr == 15].groupby("hr")[["M1", "M2", "M3", "M4"]].median().round(1).T.to_string())
print("playback: median tracking slope (log-log, within recording)")
for ds in ("capno", "bidmc"):
    for k in ("M1", "M1f", "M2", "M3", "M4"):
        if k == "M3" and ds == "bidmc":
            continue
        sl = []
        for i, g in P1[P1.ds == ds].groupby("id"):
            g = g[np.isfinite(g[k])]
            if len(g) >= 4:
                sl.append(np.polyfit(np.log(g.s), np.log(g[k]), 1)[0])
        print(ds, k, "n", len(sl), "median", round(np.median(sl), 2), "IQR", np.round(np.percentile(sl, [25, 75]), 2))
