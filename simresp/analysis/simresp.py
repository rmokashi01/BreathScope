"""SimResp = average of the standardised outputs of the five networks trained on the wide simulated population.
Adds the method to final_windows.pkl, sets its confidence threshold on held-out simulated recordings, runs the playback test.
"""

from probe import *
from conf import *
from simvar import make
import pandas as pd

torch.set_num_threads(1)
TAGS = [f"S_full_3ch_s{s}" for s in range(5)]
NETS = [load_torch(t, "rehan", in_ch=3, mdir=OUT + "/models") for t in TAGS]


def wave(ch):
    return np.mean([zscore(reconstruct(m, ch, [1, 2, 3], "zscore")) for m in NETS], 0)


if __name__ == "__main__":
    D = build_test_cache()
    P = OUT + "/final_windows.pkl"
    R = pickle.load(open(P, "rb"))
    t = time.time()
    R["SimResp"] = {}
    for ds in ("bidmc", "capno", "wesad"):
        rows = []
        for q in D[ds]:
            w = wave(q["ch"])
            e, c = rate_conf(w, q["ends"])
            rows.append(dict(id=q["id"], est=e, conf=c, wave=w.astype(np.float32)))
        R["SimResp"][ds] = rows
        s = summary([x["est"] for x in rows], D[ds])
        print(ds, "MAE", round(s["mae"], 2), "slope", round(s["slope"], 2), f"{time.time()-t:.0f}s", flush=True)
    R2 = pickle.load(open(P, "rb"))
    R2["SimResp"] = R["SimResp"]
    pickle.dump(R2, open(P, "wb"))
    S, _ = make("full", 120, 9901)
    ends = np.arange(32, 240.1, 3.0)
    r = np.concatenate(
        [ref_rr_from_breath_times(alternating_extrema(v[4].astype(float), FS)[0] / FS, ends) for v in S.values()]
    )
    E = [rate_conf(wave(v[:4]), ends) for v in S.values()]
    e = np.concatenate([x[0] for x in E])
    c = np.concatenate([x[1] for x in E])
    ok = np.isfinite(r) & np.isfinite(e)
    T = {
        f"{q:.1f}": [float(np.mean(c[ok] >= q)), float(np.abs(e - r)[ok & (c >= q)].mean())]
        for q in np.arange(0, 1, 0.1)
    }
    json.dump(T, open(OUT + "/threshold_simresp.json", "w"), indent=1)
    print("held-out simulated", {k: np.round(v, 2).tolist() for k, v in T.items()}, flush=True)
    A = pd.read_csv(OUT + "/playback_all.csv")
    A["SimResp"] = [
        np.nanmedian(spectral_rates(wave(q["ch"]), q["ends"])) for ds in ("bidmc", "capno") for q in stim_real(ds)
    ]
    A.to_csv(OUT + "/playback_all.csv", index=False)
    print("playback done", f"{time.time()-t:.0f}s", flush=True)
