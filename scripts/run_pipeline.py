"""
Batch version of the app: run the selected methods on many recordings and write the
per-patient folder structure (box 2 of the proposed-model diagram) for each of them.

  python scripts/run_pipeline.py --dataset CapnoBase --methods m1,m2,m4
  python scripts/run_pipeline.py --dataset BIDMC --records bidmc_01,bidmc_02
  python scripts/run_pipeline.py --folder "D:\\my_ppg_csvs" --fs 100 --column PPG

Method 4 always runs. Output: outputs/<Dataset>/<Patient>/...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.export import FOLDER, build_files, write_to_disk  # noqa: E402
from breathscope.io_data import Recording, list_records, load_record  # noqa: E402
from breathscope.methods import ModelBank, analyse  # noqa: E402
from breathscope.rate import agreement  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["CapnoBase", "BIDMC", "WESAD"])
    ap.add_argument("--records", default="")
    ap.add_argument("--folder", help="folder of CSV files, one PPG recording each")
    ap.add_argument("--fs", type=float, default=None, help="sampling rate of the CSV files (Hz)")
    ap.add_argument("--column", default=None, help="name of the PPG column in the CSV files")
    ap.add_argument("--methods", default="m1,m2,m4")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    a = ap.parse_args()
    methods = tuple(sorted(set(a.methods.split(",")) | {"m4"}))
    bank = ModelBank()
    jobs = []
    if a.dataset:
        ids = a.records.split(",") if a.records else list_records(a.dataset)
        jobs = [("dataset", a.dataset, r) for r in ids]
    elif a.folder:
        jobs = [("csv", p, os.path.splitext(os.path.basename(p))[0]) for p in sorted(glob.glob(os.path.join(a.folder, "*.csv")))]
    else:
        ap.error("give --dataset or --folder")
    folds = json.load(open(os.path.join(ROOT, "models", "bidmc_folds.json")))
    summary = []
    for kind, src, rid in jobs:
        t0 = time.time()
        if kind == "dataset":
            rec = load_record(src, rid)
        else:
            df = pd.read_csv(src)
            col = a.column or df.select_dtypes("number").columns[-1]
            if not a.fs:
                ap.error("--fs is needed for CSV folders")
            rec = Recording("Upload", rid, df[col].to_numpy(float), a.fs)
        variant = ("fold", folds[rid]) if rec.source == "BIDMC" else "final"
        sh, outs = analyse(rec.ppg, rec.fs, methods=methods, bank=bank, variant=variant)
        ref = rec.ref_rr_fn(sh.ends) if rec.ref_rr_fn else None
        comp = pd.DataFrame([{"method": FOLDER[k], "mean_rr_bpm": float(np.nanmean(o.rr)) if np.isfinite(o.rr).any() else np.nan,
                              "coverage": float(np.mean(np.isfinite(o.rr))),
                              **({"mae_vs_reference": agreement(o.rr, ref)["mae"]} if ref is not None else {})}
                             for k, o in outs.items()])
        where = write_to_disk(build_files(rec, sh, outs, ref, None, comp), a.out)
        row = {"source": rec.source, "record": rid, "folder": where, "seconds": round(time.time() - t0, 1)}
        if ref is not None:
            row.update({f"MAE {FOLDER[k]}": agreement(o.rr, ref)["mae"] for k, o in outs.items()})
        summary.append(row)
        print(rid, "->", where, f"({row['seconds']} s)", flush=True)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "run_summary.csv"), index=False)


if __name__ == "__main__":
    main()
