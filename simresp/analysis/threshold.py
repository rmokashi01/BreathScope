"""Confidence threshold: chosen on 120 held-out simulated recordings (new random seed), never on real data."""

from conf import *
from simvar import make

torch.set_num_threads(1)
S, _ = make("full", 120, 9901)
ends = np.arange(32, 240.1, 3.0)
r = np.concatenate(
    [ref_rr_from_breath_times(alternating_extrema(v[4].astype(float), FS)[0] / FS, ends) for v in S.values()]
)
out = {}
for s in range(5):
    t = f"S_full_3ch_s{s}"
    if not weight_file(t, OUT + "/models"):
        continue
    m = load_torch(t, "rehan", in_ch=3, mdir=OUT + "/models")
    E = [rate_conf(reconstruct(m, v[:4], [1, 2, 3], "zscore"), ends) for v in S.values()]
    e = np.concatenate([x[0] for x in E])
    c = np.concatenate([x[1] for x in E])
    ok = np.isfinite(r) & np.isfinite(e)
    out[t] = {
        f"{q:.1f}": [float(np.mean(c[ok] >= q)), float(np.abs(e - r)[ok & (c >= q)].mean())]
        for q in np.arange(0, 1, 0.1)
    }
json.dump(out, open(OUT + "/threshold.json", "w"), indent=1)
for q in ("0.0", "0.5", "0.6", "0.7", "0.8"):
    print(
        "threshold",
        q,
        "coverage",
        np.round([v[q][0] for v in out.values()], 2),
        "MAE",
        np.round([v[q][1] for v in out.values()], 2),
        "mean MAE",
        round(np.mean([v[q][1] for v in out.values()]), 2),
    )
