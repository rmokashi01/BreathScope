"""Sign of each respiratory modulation (RIIV, RIAV, RIFV) relative to the polarity-harmonised
BIDMC breathing reference (training data only). Used to draw Method 1's modulation waveforms
with the same orientation as the deep models' output. Writes models/m1_signs.json."""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.join(ROOT, "work", "cache", "bidmc_30hz.npz"))
r = {k: float(np.corrcoef(z[k][1], z[k][4])[0, 1]) for k in z.files}
maj = 1.0 if sum(np.sign(list(r.values()))) >= 0 else -1.0
signs, stats = {}, {}
for ch, name in ((1, "riiv"), (2, "riav"), (3, "rifv")):
    vals = []
    for k in z.files:
        t = z[k][4] * (-1.0 if (np.sign(r[k]) != maj and abs(r[k]) >= 0.05) else 1.0)
        vals.append(np.corrcoef(z[k][ch], t)[0, 1])
    vals = np.asarray(vals)
    signs[name] = float(np.sign(vals.mean()))
    stats[name] = {"mean_r": float(vals.mean()), "share_same_sign": float(np.mean(np.sign(vals) == np.sign(vals.mean())))}
json.dump({"signs": signs, "stats": stats}, open(os.path.join(ROOT, "models", "m1_signs.json"), "w"), indent=1)
print(signs, stats)
