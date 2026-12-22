"""
Make a compact copy of the WESAD dataset (Schmidt et al., 2018) for BreathScope.

It reads WESAD.zip directly (no need to unzip 2 GB), keeps only the signals the project uses,
and writes one small .npz file per subject (about 6-10 MB each) into WESAD_compact.

Kept per subject:
  wrist (Empatica E4):  BVP/PPG 64 Hz, ACC 32 Hz, EDA 4 Hz, TEMP 4 Hz
  chest (RespiBAN):     RESP (respiration belt) and ECG, down-sampled from 700 Hz
  label:                study condition (1 baseline, 2 stress, 3 amusement, 4 meditation, 0/5-7 other), 4 Hz

Usage (from the repository folder):
    python scripts/prepare_wesad.py                      # reads datasets/WESAD.zip
    python scripts/prepare_wesad.py <path to WESAD.zip> <output folder>
Then copy what the app uses into data/wesad:
    python scripts/prepare_wesad_npz.py datasets/WESAD_compact

Needs Python 3 with numpy.
"""
import os
import re
import sys
import time
import pickle
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "datasets", "WESAD.zip")
OUT = os.path.join(ROOT, "datasets", "WESAD_compact")


def block_mean(x, k):
    """down-sample by an integer factor k using block averaging (a simple anti-alias filter)"""
    x = np.asarray(x, dtype=np.float64)
    n = (len(x) // k) * k
    if x.ndim == 1:
        return x[:n].reshape(-1, k).mean(axis=1)
    return x[:n].reshape(-1, k, x.shape[1]).mean(axis=1)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    out = sys.argv[2] if len(sys.argv) > 2 else OUT
    if not os.path.isfile(src):
        print("WESAD.zip not found at:", src)
        print('Give the path explicitly:  python scripts/prepare_wesad.py "<path to WESAD.zip>"')
        sys.exit(1)
    os.makedirs(out, exist_ok=True)
    t_all = time.time()
    with zipfile.ZipFile(src) as zf:
        names = zf.namelist()
        pkls = sorted([n for n in names if re.search(r"(^|/)S\d+/S\d+\.pkl$", n)],
                      key=lambda n: int(re.search(r"S(\d+)\.pkl$", n).group(1)))
        if not pkls:
            print("No S*/S*.pkl files found inside the zip. First entries are:", names[:10])
            sys.exit(1)
        print(f"Found {len(pkls)} subjects in {src}")
        for name in pkls:
            sid = re.search(r"(S\d+)\.pkl$", name).group(1)
            dst = os.path.join(out, sid + ".npz")
            if os.path.exists(dst):
                print(f"  {sid}: already done, skipping")
                continue
            t0 = time.time()
            with zf.open(name) as f:
                d = pickle.load(f, encoding="latin1")
            wr, ch = d["signal"]["wrist"], d["signal"]["chest"]
            label = np.asarray(d["label"]).astype(np.int8)
            np.savez_compressed(
                dst,
                subject=sid,
                bvp=np.asarray(wr["BVP"], np.float32).ravel(), fs_bvp=64,
                acc=np.asarray(wr["ACC"], np.float32), fs_acc=32,
                eda=np.asarray(wr["EDA"], np.float32).ravel(), fs_eda=4,
                temp=np.asarray(wr["TEMP"], np.float32).ravel(), fs_temp=4,
                resp=block_mean(np.asarray(ch["Resp"]).ravel(), 7).astype(np.float32), fs_resp=100,
                ecg=block_mean(np.asarray(ch["ECG"]).ravel(), 4).astype(np.float32), fs_ecg=175,
                label=label[::175], fs_label=4,
            )
            # small text files that describe the subject and the questionnaires
            base = name.rsplit("/", 1)[0]
            for extra in (f"{base}/{sid}_readme.txt", f"{base}/{sid}_quest.csv"):
                if extra in names:
                    with open(os.path.join(out, os.path.basename(extra)), "wb") as g:
                        g.write(zf.read(extra))
            del d
            mb = os.path.getsize(dst) / 1e6
            print(f"  {sid}: saved {mb:.1f} MB in {time.time() - t0:.0f} s")
    print(f"Done in {time.time() - t_all:.0f} s. Output folder: {out}")


if __name__ == "__main__":
    main()
