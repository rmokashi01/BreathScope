"""Learned rate response and playback slopes for all waveform networks used in the paper."""

from gain import *
import pandas as pd

torch.set_num_threads(1)
MD = OUT + "/models"
folds = json.load(open(ROOT + "/models/bidmc_folds.json"))
N = {
    "CorrEncoder": ("m2_official_final", "official", [0], "minmax", None),
    "Real+scaling": ("m4_proposed_final", "rehan", [0, 1, 2, 3], "zscore", None),
}
for t, ci in (("m4_ts1.0_s0", [0, 1, 2, 3]), ("m4_ts1.0_s1", [0, 1, 2, 3]), ("m4_ts1.0_s2", [0, 1, 2, 3])):
    N[t] = (t, "rehan", ci, "zscore", MD)
for r_ in ("real3_ts1.0", "real3_ts1.6"):
    for s in range(3):
        N[f"{r_}_s{s}"] = (f"{r_}_s{s}", "rehan", [1, 2, 3], "zscore", MD)
for v in ("full", "narrow", "sine"):
    for s in range(5):
        N[f"S_{v}_3ch_s{s}"] = (f"S_{v}_3ch_s{s}", "rehan", [1, 2, 3], "zscore", MD)
G = {"rr": GR}
for k, (t, kind, ci, nm, md) in N.items():
    if not weight_file(t, md):
        continue
    g = gain(load_torch(t, kind, in_ch=len(ci), mdir=md), ci, nm)
    G[k] = g / g.max()
T = pd.DataFrame(G)
T.to_csv(OUT + "/gain_all.csv", index=False)
print("rate at the peak of the response and half-height band")
for k in T.columns[1:]:
    g = T[k].values
    b = GR[g >= 0.5]
    print(
        f"{k:16s} peak {GR[g.argmax()]:.0f}  band {b.min():.0f}-{b.max():.0f}  G(10)/G(20) {g[GR==10][0]/g[GR==20][0]:.2f}"
    )
P = OUT + "/playback_all.csv"
old = pd.read_csv(P) if os.path.exists(P) else None
rows = {}
for k in [f"S_full_3ch_s{s}" for s in range(3)] + ["S_narrow_3ch_s0", "real3_ts1.0_s0", "real3_ts1.6_s0"]:
    t, kind, ci, nm, md = N[k]
    if not weight_file(t, md):
        continue
    if old is not None and k in old:
        rows[k] = old[k].values
        continue
    m = load_torch(t, kind, in_ch=len(ci), mdir=md)
    rows[k] = [
        np.nanmedian(spectral_rates(reconstruct(m, r["ch"], ci, nm), r["ends"]))
        for ds in ("bidmc", "capno")
        for r in stim_real(ds)
    ]
    print("playback", k, flush=True)
B0 = [(ds, r["id"], r["s"]) for ds in ("bidmc", "capno") for r in stim_real(ds)]
A = pd.DataFrame(dict(ds=[b[0] for b in B0], id=[b[1] for b in B0], s=[b[2] for b in B0], **rows))
A.to_csv(P, index=False)
for ds in ("bidmc", "capno"):
    for k in A.columns[3:]:
        sl = [np.polyfit(np.log(g.s), np.log(g[k]), 1)[0] for _, g in A[A.ds == ds].groupby("id")]
        print(ds, k, "playback slope median", round(np.median(sl), 2), "IQR", np.round(np.percentile(sl, [25, 75]), 2))
