"""
Copy the subjects of WESAD_compact (made by scripts/prepare_wesad.py from WESAD.zip)
into data/wesad/, keeping what the app and the experiments use:
  bvp 64 Hz, acc 32 Hz (3 axes), eda 4 Hz, temp 4 Hz, chest respiration (resampled to 25 Hz),
  protocol labels 4 Hz.

  python scripts/prepare_wesad_npz.py datasets/WESAD_compact
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.signals import resample_to  # noqa: E402


def main(src: str):
    out = os.path.join(ROOT, "data", "wesad")
    os.makedirs(out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src, "S*.npz"))):
        z = np.load(f)
        sid = str(z["subject"])
        resp = resample_to(z["resp"].astype(float), float(z["fs_resp"]), 25.0).astype(np.float32)
        np.savez_compressed(os.path.join(out, f"{sid}.npz"), subject=sid,
                            bvp=z["bvp"].astype(np.float32), fs_bvp=float(z["fs_bvp"]),
                            acc=z["acc"].astype(np.int8) if np.abs(z["acc"]).max() < 128 else z["acc"].astype(np.float32),
                            fs_acc=float(z["fs_acc"]), eda=z["eda"].astype(np.float32), fs_eda=float(z["fs_eda"]),
                            temp=z["temp"].astype(np.float32), fs_temp=float(z["fs_temp"]),
                            resp=resp, fs_resp=25.0, label=z["label"].astype(np.int8), fs_label=float(z["fs_label"]))
        print(sid, f"{z['bvp'].size / float(z['fs_bvp']) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "datasets", "WESAD_compact"))
