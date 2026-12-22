"""
Train the CorrEncoder family on BIDMC (training dataset).

  Method 2 (official CorrEncoder, Davies & Mandic 2023):
      python scripts/train_correncoder.py --method m2 --tag m2_official
  Method 4 backbone (Rehan's CorrEncoder, modulation-aware, smoothness loss, augmentation):
      python scripts/train_correncoder.py --method m4 --inputs ppg,riiv,riav,rifv --loss corrsmooth \
             --aug full --tag m4_proposed

Protocol
  * 5-fold subject-wise cross-validation on the 53 BIDMC records (same folds for every
    model, models/bidmc_folds.json); out-of-fold waveforms are saved for evaluation and
    for showing BIDMC records in the app with a model that never saw them;
  * then one final model on all 53 records, which is the model applied to CapnoBase and
    WESAD (never used for training or tuning).
  * Method 4 keeps the epoch with the best Pearson r on an inner validation split (15 % of
    the training records); Method 2 follows the official script (80 epochs, no early stop).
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
sys.path.insert(0, ROOT)
from torch_models import OfficialCorrEncoder, RehanCorrEncoder, corr_smooth_loss, pearson_r, export_state  # noqa
from breathscope.signals import stitch_windows  # noqa: E402

CACHE = os.path.join(ROOT, "work", "cache")
CH = {"ppg": 0, "riiv": 1, "riav": 2, "rifv": 3}
WIN = 288


def folds_for(records, k=5, seed=0):
    path = os.path.join(ROOT, "models", "bidmc_folds.json")
    if os.path.exists(path):
        return json.load(open(path))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sorted(records)).tolist()
    folds = {r: int(i % k) for i, r in enumerate(perm)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(folds, open(path, "w"), indent=1)
    return folds


def norm(x, mode):
    if mode == "minmax":
        lo, hi = x.min(-1, keepdims=True), x.max(-1, keepdims=True)
        return (x - lo) / (hi - lo + 1e-8)
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)


class Sampler:
    """Draws training windows; optional augmentation (noise, baseline wander, modulation
    channel drop-out and physiology-consistent time-scaling of input and target)."""

    def __init__(self, data, recs, ch_idx, hop, aug, rng, norm_mode):
        self.data, self.recs, self.ch, self.hop, self.aug, self.rng, self.nm = data, recs, ch_idx, hop, aug, rng, norm_mode
        self.index = [(r, s) for r in recs for s in range(0, data[r].shape[1] - WIN * 2, hop)]
        # leave room for time-stretch crops up to 1.6 x WIN

    def epoch(self):
        return self.rng.permutation(len(self.index))

    def batch(self, ids):
        X, Y = [], []
        for i in ids:
            r, s = self.index[i]
            a = self.data[r]
            if self.aug in ("full", "timescale"):
                scale = float(np.exp(self.rng.uniform(np.log(0.6), np.log(1.6))))
            else:
                scale = 1.0
            L = int(round(WIN * scale))
            seg = a[:, s:s + L]
            if L != WIN:
                xp = np.linspace(0, L - 1, WIN)
                seg = np.stack([np.interp(xp, np.arange(L), c) for c in seg])
            x = seg[self.ch].astype(np.float64)
            y = seg[4:5].astype(np.float64)
            x, y = norm(x, self.nm), norm(y, self.nm)
            if self.aug in ("full", "noise"):
                x = x + self.rng.normal(0, self.rng.uniform(0.0, 0.3), x.shape)
                t = np.arange(WIN) / 30.0
                x[0] = x[0] + self.rng.uniform(0, 0.5) * np.sin(2 * np.pi * self.rng.uniform(0.02, 0.1) * t + self.rng.uniform(0, 6.28))
                if x.shape[0] > 1:
                    for c in range(1, x.shape[0]):
                        if self.rng.random() < 0.15:
                            x[c] = 0.0
                x = norm(x, self.nm) if self.nm == "zscore" else x
            X.append(x)
            Y.append(y)
        return torch.from_numpy(np.asarray(X, np.float32)), torch.from_numpy(np.asarray(Y, np.float32))


def predict_record(model, a, ch_idx, norm_mode, hop=30, bs=256):
    n = a.shape[1]
    starts = list(range(0, n - WIN + 1, hop))
    if starts[-1] != n - WIN:
        starts.append(n - WIN)
    starts = np.asarray(starts)
    idx = starts[:, None] + np.arange(WIN)[None, :]
    X = norm(a[ch_idx][:, idx].transpose(1, 0, 2).astype(np.float64), norm_mode).astype(np.float32)
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()[:, 0]
    return stitch_windows(out, starts, n), out, starts


def window_r(model, data, recs, ch_idx, norm_mode):
    rs = []
    for r in recs:
        _, out, starts = predict_record(model, data[r], ch_idx, norm_mode, hop=WIN)
        tgt = data[r][4][starts[:, None] + np.arange(WIN)[None, :]]
        o = out - out.mean(1, keepdims=True)
        t = tgt - tgt.mean(1, keepdims=True)
        rs.append(np.mean((o * t).sum(1) / (np.sqrt((o ** 2).sum(1) * (t ** 2).sum(1)) + 1e-8)))
    return float(np.mean(rs))


def train_one(args, data, train_recs, seed, log_prefix=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ch_idx = [CH[c] for c in args.inputs.split(",")]
    nm = "minmax" if args.method == "m2" else "zscore"
    if args.method == "m2":
        model = OfficialCorrEncoder(dropout=0.5)
        inner_val = []
        fit_recs = list(train_recs)
    else:
        model = RehanCorrEncoder(in_ch=len(ch_idx), dropout=args.dropout)
        tr = rng.permutation(sorted(train_recs)).tolist()
        n_val = max(2, int(round(0.15 * len(tr))))
        inner_val, fit_recs = tr[:n_val], tr[n_val:]
    sampler = Sampler(data, fit_recs, ch_idx, args.hop, args.aug if args.method == "m4" else "none", rng, nm)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_r, best_state, hist = -np.inf, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        order = sampler.epoch()
        tl, nb = 0.0, 0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            X, Y = sampler.batch(order[i:i + args.batch])
            opt.zero_grad()
            out = model(X)
            if args.loss == "mse":
                loss = torch.mean((out - Y) ** 2)
            elif args.loss == "corr":
                loss = corr_smooth_loss(out, Y, delta=0.0)
            else:
                loss = corr_smooth_loss(out, Y, delta=args.delta)
            loss.backward()
            opt.step()
            tl += loss.item()
            nb += 1
        rec = {"epoch": ep + 1, "train_loss": tl / max(1, nb), "time_s": round(time.time() - t0)}
        if inner_val:
            rec["val_r"] = window_r(model, data, inner_val, ch_idx, nm)
            if rec["val_r"] > best_r:
                best_r = rec["val_r"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        print(log_prefix + json.dumps(rec), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, ch_idx, nm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["m2", "m4"], required=True)
    ap.add_argument("--inputs", default="ppg")
    ap.add_argument("--loss", default=None, choices=[None, "mse", "corr", "corrsmooth"])
    ap.add_argument("--aug", default="none", choices=["none", "noise", "timescale", "full"])
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--hop", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cv", type=int, default=5, help="0 = skip cross-validation")
    ap.add_argument("--final", type=int, default=1)
    ap.add_argument("--seed", type=int, default=55)
    ap.add_argument("--harmonise", type=int, default=0, help="1 = align target polarity across records (Method 4)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.method == "m2":        # official settings
        args.loss = args.loss or "mse"
        args.epochs = args.epochs or 80
        args.batch = args.batch or 30
        args.wd = 0.0 if args.wd is None else args.wd
        args.inputs = "ppg"
    else:
        args.loss = args.loss or "corrsmooth"
        args.epochs = args.epochs or 30
        args.batch = args.batch or 64
        args.wd = 1e-4 if args.wd is None else args.wd
    torch.set_num_threads(args.threads)

    z = np.load(os.path.join(CACHE, "bidmc_30hz.npz"))
    data = {k: z[k].astype(np.float32) for k in z.files}
    flipped = []
    if args.harmonise:
        # BIDMC impedance channels have no fixed polarity relative to the PPG: the zero-lag
        # correlation between the RIIV channel and the impedance target is positive in some
        # records and negative in others. Flip the target of the minority-sign records so every
        # record follows the majority convention of the training set (training data only).
        r = {k: float(np.corrcoef(v[1], v[4])[0, 1]) for k, v in data.items()}
        majority = 1.0 if sum(np.sign(list(r.values()))) >= 0 else -1.0
        for k, v in data.items():
            if np.sign(r[k]) != majority and abs(r[k]) >= 0.05:
                v[4] = -v[4]
                flipped.append(k)
        print(f"polarity harmonisation: flipped {len(flipped)} of {len(data)} records", flush=True)
    recs = sorted(data)
    folds = folds_for(recs)
    out_dir = os.path.join(ROOT, "models")
    res_dir = os.path.join(ROOT, "work", "cv_outputs")
    os.makedirs(res_dir, exist_ok=True)
    meta = {"args": vars(args), "folds": {}, "flipped_targets": flipped}

    # resumable: a fold whose weights, out-of-fold waveforms and history already exist is skipped
    if args.cv:
        oof = {}
        for k in range(args.cv):
            test = [r for r in recs if folds[r] == k]
            train = [r for r in recs if folds[r] != k]
            wpath = os.path.join(out_dir, f"{args.tag}_fold{k}.npz")
            opath = os.path.join(res_dir, f"{args.tag}_fold{k}_oof.npz")
            hpath = os.path.join(res_dir, f"{args.tag}_fold{k}_hist.json")
            if os.path.exists(wpath) and os.path.exists(opath) and os.path.exists(hpath):
                z = np.load(opath)
                oof.update({r: z[r] for r in z.files})
                meta["folds"][k] = {"test": test, "history": json.load(open(hpath))}
                print(f"[fold {k}] already done, skipped", flush=True)
                continue
            model, hist, ch_idx, nm = train_one(args, data, train, args.seed + k, log_prefix=f"[fold {k}] ")
            fold_oof = {r: predict_record(model, data[r], ch_idx, nm)[0].astype(np.float32) for r in test}
            oof.update(fold_oof)
            np.savez_compressed(wpath, **{kk: v.astype(np.float32) for kk, v in export_state(model).items()})
            np.savez_compressed(opath, **fold_oof)
            json.dump(hist, open(hpath, "w"))
            meta["folds"][k] = {"test": test, "history": hist}
        np.savez_compressed(os.path.join(res_dir, f"{args.tag}_oof.npz"), **oof)
    if args.final:
        fpath = os.path.join(out_dir, f"{args.tag}_final.npz")
        hpath = os.path.join(res_dir, f"{args.tag}_final_hist.json")
        if os.path.exists(fpath) and os.path.exists(hpath):
            meta["final_history"] = json.load(open(hpath))
            print("[final] already done, skipped", flush=True)
        else:
            model, hist, ch_idx, nm = train_one(args, data, recs, args.seed + 100, log_prefix="[final] ")
            np.savez_compressed(fpath, **{kk: v.astype(np.float32) for kk, v in export_state(model).items()})
            json.dump(hist, open(hpath, "w"))
            meta["final_history"] = hist
    cfg = {"inputs": args.inputs.split(","), "norm": "minmax" if args.method == "m2" else "zscore",
           "arch": "official" if args.method == "m2" else "rehan"}
    if args.method == "m4":
        cfg.update({"channels": 8, "kernels": [150, 75, 50], "strides": [2, 2, 2]})
    meta["config"] = cfg
    json.dump(meta, open(os.path.join(out_dir, f"{args.tag}.json"), "w"), indent=1)
    print("done", args.tag, flush=True)


if __name__ == "__main__":
    main()
