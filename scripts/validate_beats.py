"""Validate the PPG beat detector against the expert beat labels of CapnoBase
(42 cases x 8 min). Tolerance 150 ms, as in Charlton et al. (2022/2025) beat-detector
benchmarks. Segments the experts marked as PPG artefact are excluded from scoring.
Writes results/beats_capnobase.csv and prints sensitivity / PPV / F1."""
import glob, os, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from breathscope.beats import detect_beats, match_beats

def in_segments(t, seg):
    m = np.zeros(t.size, bool)
    for a, b in seg: m |= (t >= a) & (t <= b)
    return m

rows = []; t0 = time.time()
for f in sorted(glob.glob(os.path.join(ROOT, "data/capnobase/*.npz"))):
    d = np.load(f)
    bt = detect_beats(d["ppg"], float(d["fs_ppg"]))
    det = bt.t_peaks; ref = d["ppg_peaks_s"]; art = d["ppg_artifacts_s"]
    det_c = det[~in_segments(det, art)]; ref_c = ref[~in_segments(ref, art)]
    tp, fp, fn = match_beats(det_c, ref_c, 0.15)
    rows.append({"case": str(d["case"]), "n_ref": ref_c.size, "n_det": det_c.size, "tp": tp, "fp": fp, "fn": fn,
                 "sens": tp / max(1, tp + fn), "ppv": tp / max(1, tp + fp)})
df = pd.DataFrame(rows)
TP, FP, FN = df.tp.sum(), df.fp.sum(), df.fn.sum()
se, ppv = TP / (TP + FN), TP / (TP + FP)
print(df.sort_values("sens").head(8).to_string(index=False))
print(f"pooled: Se {se*100:.2f}%  PPV {ppv*100:.2f}%  F1 {2*se*ppv/(se+ppv)*100:.2f}%  | median per-case F1 "
      f"{np.median(2*df.sens*df.ppv/(df.sens+df.ppv))*100:.2f}%  ({time.time()-t0:.1f}s)")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
df.to_csv(os.path.join(ROOT, "results/beats_capnobase.csv"), index=False)
