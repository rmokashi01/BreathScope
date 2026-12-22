"""
NumPy inference for the trained networks (weights exported from PyTorch to .npz).

  OfficialCorrEncoderNP   Method 2  (Davies & Mandic, 2023 - official architecture)
  RehanCorrEncoderNP      Method 4  backbone (modulation-aware CorrEncoder)
  RRWaveNetNP             Method 3  (Osathitporn et al., 2023 - official architecture)
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .nn_numpy import conv1d, conv_transpose1d, batchnorm, relu, sigmoid, same_pad, linear

WIN = 288


class OfficialCorrEncoderNP:
    def __init__(self, w: dict):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in w.items()}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        w = self.w
        x = relu(conv1d(x, w["layer1.0.weight"], w["layer1.0.bias"], 1, 20))
        x = relu(conv1d(x, w["layer2.0.weight"], w["layer2.0.bias"], 1, 20))
        x = sigmoid(conv1d(x, w["layer3.0.weight"], w["layer3.0.bias"], 1, 10))
        x = sigmoid(conv_transpose1d(x, w["layer4.0.weight"], w["layer4.0.bias"], 1, 10))
        x = relu(conv_transpose1d(x, w["layer5.0.weight"], w["layer5.0.bias"], 1, 20))
        return conv_transpose1d(x, w["layer6.0.weight"], w["layer6.0.bias"], 1, 20)


def _layers(w: dict, prefix: str) -> list[tuple[str, str | None]]:
    """(conv prefix, following batch-norm prefix or None) in module order."""
    idx = sorted({int(m.group(1)) for k in w for m in [re.match(rf"{prefix}\.(\d+)\.", k)] if m})
    convs = [i for i in idx if f"{prefix}.{i}.weight" in w and w[f"{prefix}.{i}.weight"].ndim == 3]
    out = []
    for c in convs:
        bn = next((i for i in idx if i > c and f"{prefix}.{i}.running_mean" in w), None)
        nxt_conv = next((i for i in convs if i > c), None)
        if bn is not None and (nxt_conv is None or bn < nxt_conv):
            out.append((f"{prefix}.{c}", f"{prefix}.{bn}"))
        else:
            out.append((f"{prefix}.{c}", None))
    return out


class RehanCorrEncoderNP:
    def __init__(self, w: dict, kernels=(150, 75, 50), strides=(2, 2, 2), win_len: int = WIN):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in w.items()}
        self.kernels, self.strides = list(kernels), list(strides)
        lengths, l = [win_len], win_len
        for k, s in zip(kernels, strides):
            l = (l + 2 * (k // 2) - k) // s + 1
            lengths.append(l)
        n = len(kernels)
        self.out_pad = []
        for i, (k, s) in enumerate(zip(reversed(kernels), reversed(strides))):
            l_in, l_t = lengths[n - i], lengths[n - i - 1]
            self.out_pad.append(l_t - ((l_in - 1) * s - 2 * (k // 2) + k))
        self.enc = _layers(self.w, "encoder")
        self.dec = _layers(self.w, "decoder")

    def _bn(self, x, p):
        w = self.w
        return batchnorm(x, w[p + ".running_mean"], w[p + ".running_var"], w[p + ".weight"], w[p + ".bias"])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        w = self.w
        for (cp, bp), k, s in zip(self.enc, self.kernels, self.strides):
            x = conv1d(x, w[cp + ".weight"], w[cp + ".bias"], s, k // 2)
            x = relu(self._bn(x, bp) if bp else x)
        for i, ((cp, bp), k, s) in enumerate(zip(self.dec, reversed(self.kernels), reversed(self.strides))):
            x = conv_transpose1d(x, w[cp + ".weight"], w[cp + ".bias"], s, k // 2, self.out_pad[i])
            if i < len(self.dec) - 1:
                x = relu(self._bn(x, bp) if bp else x)
        return x


class RRWaveNetNP:
    def __init__(self, w: dict):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in w.items()}
        self.n_blocks = len({k.split(".")[1] for k in self.w if k.startswith("blocks.")})

    def _bn(self, x, p):
        w = self.w
        return batchnorm(x, w[p + ".running_mean"], w[p + ".running_var"], w[p + ".weight"], w[p + ".bias"], eps=1e-3)

    def _same(self, x, p, stride=1):
        wt = self.w[p + ".conv.weight"]
        l, r = same_pad(x.shape[-1], wt.shape[-1], stride)
        return conv1d(x, wt, self.w[p + ".conv.bias"], stride, l, r)

    @staticmethod
    def _pool(x):
        L = x.shape[-1]
        out = (L + 1) // 2
        tot = max((out - 1) * 2 + 3 - L, 0)
        x = np.pad(x, ((0, 0), (0, 0), (tot // 2, tot - tot // 2)), constant_values=-np.inf)
        from numpy.lib.stride_tricks import sliding_window_view
        return sliding_window_view(x, 3, axis=2)[:, :, ::2, :].max(axis=3)

    def __call__(self, x: np.ndarray, batch: int = 64) -> np.ndarray:
        outs = []
        for i in range(0, x.shape[0], batch):
            outs.append(self._forward(x[i:i + batch]))
        return np.concatenate(outs) if outs else np.empty((0, 1), np.float32)

    def _forward(self, x):
        br = []
        for i in range(3):
            y = self._same(x, f"branch_conv.{i}", 5)
            br.append(self._pool(relu(self._bn(y, f"branch_bn.{i}"))))
        x = np.concatenate(br, axis=1)
        for j in range(self.n_blocks):
            y = relu(self._bn(self._same(x, f"blocks.{j}.0"), f"blocks.{j}.1"))
            y = self._bn(self._same(y, f"blocks.{j}.2"), f"blocks.{j}.3")
            x = np.concatenate([x, y], axis=1)
        h = relu(x.mean(-1))
        h = relu(linear(h, self.w["fc1.weight"], self.w["fc1.bias"]))
        h = np.tanh(linear(h, self.w["fc2.weight"], self.w["fc2.bias"]))
        return linear(h, self.w["fc3.weight"], self.w["fc3.bias"])


def load_npz(path: str) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def load_model(models_dir: str, tag: str, kind: str):
    """kind: 'official' | 'rehan' | 'rrwavenet'."""
    w = load_npz(os.path.join(models_dir, tag + ".npz"))
    if kind == "official":
        return OfficialCorrEncoderNP(w)
    if kind == "rrwavenet":
        return RRWaveNetNP(w)
    cfg_path = os.path.join(models_dir, tag.rsplit("_", 1)[0] + ".json")
    cfg = json.load(open(cfg_path))["config"] if os.path.exists(cfg_path) else {}
    return RehanCorrEncoderNP(w, cfg.get("kernels", (150, 75, 50)), cfg.get("strides", (2, 2, 2)))
