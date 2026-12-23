"""Window-level estimates and confidences of every network on every data set it has not seen.
Output: results/final_windows.pkl  {method: {data set: [per recording dict(est, conf, wave?)]}}"""

import sys
from conf import *
from common import _postfilter

torch.set_num_threads(int(os.environ.get("TH", "1")))
D = build_test_cache()
P = OUT + "/final_windows.pkl"
R = pickle.load(open(P, "rb")) if os.path.exists(P) else {}
folds = json.load(open(ROOT + "/models/bidmc_folds.json"))
MD = OUT + "/models"


def add(name, models, ci, nm, sets, cv=None):
    """models: network, or list of five fold networks when cv is a dict {record: fold}"""
    if name in R and all(s in R[name] for s in sets):
        return
    R.setdefault(name, {})
    t = time.time()
    for ds in sets:
        rows = []
        for q in D[ds]:
            m = models[cv[q["id"]]] if (cv and ds == cv.get("_ds")) else models
            w = reconstruct(m, q["ch"], ci, nm)
            e, c = rate_conf(w, q["ends"])
            rows.append(dict(id=q["id"], est=e, conf=c, wave=w.astype(np.float32) if ds != "wesad" else None))
        R[name][ds] = rows
        s = summary([x["est"] for x in rows], D[ds])
        print(f"{name:22s} {ds:6s} MAE {s['mae']:.2f} slope {s['slope']:.2f} ({time.time()-t:.0f}s)", flush=True)
    pickle.dump(R, open(P, "wb"))


cvb = {**folds, "_ds": "bidmc"}
add("CorrEncoder", load_torch("m2_official_final", "official"), [0], "minmax", ["capno", "wesad"])
add("CorrEncoder CV", [load_torch(f"m2_official_fold{k}", "official") for k in range(5)], [0], "minmax", ["bidmc"], cvb)
add("Real+scaling", load_torch("m4_proposed_final", "rehan"), [0, 1, 2, 3], "zscore", ["capno", "wesad"])
add(
    "Real+scaling CV",
    [load_torch(f"m4_proposed_fold{k}", "rehan") for k in range(5)],
    [0, 1, 2, 3],
    "zscore",
    ["bidmc"],
    cvb,
)
for s in range(5):
    for kind, ci in (("3ch", [1, 2, 3]), ("4ch", [0, 1, 2, 3])):
        for v in ("full", "narrow", "sine", "locked"):
            t = f"S_{v}_{kind}_s{s}"
            if weight_file(t, MD):
                add(t, load_torch(t, "rehan", in_ch=len(ci), mdir=MD), ci, "zscore", ["bidmc", "capno", "wesad"])
