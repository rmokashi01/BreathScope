"""
Train the five networks of SimResp on simulated PPG (needs PyTorch; about 5 minutes per network on a laptop CPU).

    python train_simresp.py                    five networks -> weights/simresp_0.npz ... simresp_4.npz
    python train_simresp.py --recordings 40 --epochs 2 --networks 1 --out test_weights      quick trial

Every network gets its own population of 480 virtual patients (4 min each). 15 % of them are held out, and the
epoch with the highest correlation on these held-out recordings is kept. No real recording is used anywhere.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simresp                                                                      # noqa: E402  (finds BreathScope)
from breathscope.inputs import channels_30hz                                        # noqa: E402
from breathscope.signals import bandpass, resample_to                               # noqa: E402
from simulator import simulate                                                      # noqa: E402
sys.path.insert(0, os.path.join(next(p for p in sys.path if os.path.isdir(os.path.join(p, "breathscope"))), "scripts"))
from torch_models import RehanCorrEncoder, corr_smooth_loss, export_state           # noqa: E402

FS, WIN = 30.0, 288
norm = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)


def population(n, seed):
    """n virtual patients -> array (n, 4, samples): RIIV, RIAV, RIFV and the target waveform."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        x, v, _ = simulate(rng)
        ch = channels_30hz(x, 125.0)
        target = bandpass(resample_to(v, 125.0, FS)[:ch["n"]], 0.05, 0.8, FS)
        out.append(np.stack([ch["riiv"], ch["riav"], ch["rifv"], target]))
    return np.asarray(out, np.float32)


def correlation(model, data):
    model.eval()
    starts = np.arange(0, data.shape[2] - WIN + 1, WIN)
    seg = data[:, :, starts[:, None] + np.arange(WIN)].transpose(0, 2, 1, 3).reshape(-1, 4, WIN).astype(float)
    with torch.no_grad():
        y = np.concatenate([model(torch.from_numpy(norm(s[:, :3]).astype(np.float32))).numpy()[:, 0] for s in np.array_split(seg, max(1, len(seg) // 512))])
    return float(np.mean(np.mean(norm(y) * norm(seg[:, 3]), axis=1)))


def train(data, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    n_val = max(2, int(round(0.15 * len(data))))
    val, fit = data[order[:n_val]], data[order[n_val:]]
    model = RehanCorrEncoder(in_ch=3, dropout=0.1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    index = np.array([(i, s) for i in range(len(fit)) for s in range(0, fit.shape[2] - 300, 180)])
    best, state = -1.0, None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for ids in np.array_split(rng.permutation(len(index)), max(1, len(index) // 64)):
            seg = np.stack([fit[i][:, s:s + WIN] for i, s in index[ids]]).astype(float)
            x, y = norm(seg[:, :3]), norm(seg[:, 3:])
            x = x + rng.normal(size=x.shape) * rng.uniform(0, 0.3, (len(x), 1, 1))              # noise
            x[rng.random(x.shape[:2]) < 0.15] = 0.0                                             # a missing channel
            opt.zero_grad()
            loss = corr_smooth_loss(model(torch.from_numpy(norm(x).astype(np.float32))), torch.from_numpy(y.astype(np.float32)), delta=0.1)
            loss.backward()
            opt.step()
        r = correlation(model, val)
        print(f"  epoch {ep + 1:2d}  correlation on held-out virtual patients {r:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if r > best:
            best, state = r, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", type=int, default=5)
    ap.add_argument("--recordings", type=int, default=480)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "weights_new"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for k in range(a.networks):
        print(f"network {k}: simulating {a.recordings} virtual patients ...", flush=True)
        net = train(population(a.recordings, 11 + k), 500 + k, a.epochs)
        np.savez_compressed(os.path.join(a.out, f"simresp_{k}.npz"), **{n: v.astype(np.float32) for n, v in export_state(net).items()})
    print("saved in", a.out)
