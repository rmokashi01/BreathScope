"""
Method 3 - RRWaveNet (Osathitporn et al., 2023, IEEE Internet of Things Journal).
Training follows the official repository (IoBT-VISTEC/RRWaveNet, models/base.py and
models/rrwavenet.py): 16 s windows at 50 Hz, MSE loss on the window RR, AdaBelief
(lr 1e-3, rectified), batch 100, EarlyStopping(patience 10) and
ReduceLROnPlateau(factor 0.25, patience 4) on the validation loss.
Training data: all 53 BIDMC records, 20 % of the records held out for the validation
loss (subject-wise). The final weights are exported for the NumPy engine.

Run:  python scripts/train_rrwavenet.py  [--threads 1] [--max-epochs 100]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from torch_models import RRWaveNet, export_state  # noqa: E402

CACHE = os.path.join(ROOT, "work", "cache")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=69420)          # seed of the official script
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    d = np.load(os.path.join(CACHE, "bidmc_rrw16.npz"))
    X, y, g = d["X"], d["y"], d["g"]
    subj = np.unique(g)
    val_subj = rng.choice(subj, size=int(round(0.2 * subj.size)), replace=False)
    tr, va = ~np.isin(g, val_subj), np.isin(g, val_subj)
    Xt, yt = torch.from_numpy(X[tr][:, None, :]), torch.from_numpy(y[tr][:, None])
    Xv, yv = torch.from_numpy(X[va][:, None, :]), torch.from_numpy(y[va][:, None])
    print(f"train windows {tr.sum()}, val windows {va.sum()}, val records {sorted(val_subj.tolist())}", flush=True)

    from adabelief_pytorch import AdaBelief
    model = RRWaveNet()
    opt = AdaBelief(model.parameters(), lr=1e-3, eps=1e-16, rectify=True, weight_decouple=False,
                    print_change_log=False)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.25, patience=4, threshold=1e-4,
                                                       threshold_mode="abs")
    best, wait, hist, start = np.inf, 0, [], 0
    ckpt = os.path.join(CACHE, "rrwavenet_ckpt.pt")
    if os.path.exists(ckpt):                       # resume after an interruption
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        best, wait, hist, start = c["best"], c["wait"], c["hist"], c["epoch"]
        torch.set_rng_state(c["rng"])
        print(f"resumed at epoch {start}", flush=True)
    t0 = time.time() - (hist[-1]["time_s"] if hist else 0)
    for ep in range(start, a.max_epochs):
        if wait >= 10:
            break
        model.train()
        perm = torch.randperm(Xt.shape[0])
        tl = 0.0
        for i in range(0, Xt.shape[0], 100):
            idx = perm[i:i + 100]
            opt.zero_grad()
            loss = torch.mean((model(Xt[idx]) - yt[idx]) ** 2)
            loss.backward()
            opt.step()
            tl += loss.item() * idx.numel()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xv[i:i + 500]) for i in range(0, Xv.shape[0], 500)])
            vl = torch.mean((pv - yv) ** 2).item()
            vmae = torch.mean(torch.abs(pv - yv)).item()
        sched.step(vl)
        hist.append({"epoch": ep + 1, "train_mse": tl / Xt.shape[0], "val_mse": vl, "val_mae": vmae,
                     "lr": opt.param_groups[0]["lr"], "time_s": round(time.time() - t0)})
        print(json.dumps(hist[-1]), flush=True)
        if vl < best:
            best, wait = vl, 0
        else:
            wait += 1                           # Keras EarlyStopping(patience=10), last weights kept
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "wait": wait, "hist": hist, "epoch": ep + 1, "rng": torch.get_rng_state()}, ckpt)
        if wait >= 10:
            break
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "models", "m3_rrwavenet_bidmc.npz"),
                        **{k: v.astype(np.float32) for k, v in export_state(model).items()})
    json.dump({"history": hist, "val_records": sorted(int(v) for v in val_subj), "n_train": int(tr.sum()),
               "n_val": int(va.sum())}, open(os.path.join(ROOT, "models", "m3_rrwavenet_bidmc_train.json"), "w"), indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
