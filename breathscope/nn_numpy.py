"""
Tiny NumPy inference engine for the trained networks, so the demo app runs without
PyTorch or TensorFlow. Every layer is checked against PyTorch in tests/test_numpy_parity.py
(max absolute difference < 1e-4).

Layouts follow PyTorch: activations (batch, channels, length); Conv1d weight
(out, in, k); ConvTranspose1d weight (in, out, k).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray | None, stride: int = 1,
           pad_left: int = 0, pad_right: int | None = None) -> np.ndarray:
    pad_right = pad_left if pad_right is None else pad_right
    if pad_left or pad_right:
        x = np.pad(x, ((0, 0), (0, 0), (pad_left, pad_right)))
    cout, cin, k = w.shape
    win = sliding_window_view(x, k, axis=2)[:, :, ::stride, :]          # (B, Cin, Lout, K)
    bsz, _, lout, _ = win.shape
    cols = win.transpose(0, 2, 1, 3).reshape(bsz * lout, cin * k)        # (B*Lout, Cin*K)
    y = cols @ w.reshape(cout, cin * k).T                                # (B*Lout, Cout)
    if b is not None:
        y = y + b
    return y.reshape(bsz, lout, cout).transpose(0, 2, 1)


def conv_transpose1d(x: np.ndarray, w: np.ndarray, b: np.ndarray | None, stride: int = 1,
                     padding: int = 0, output_padding: int = 0) -> np.ndarray:
    """Transposed convolution as a dilated-input convolution with the flipped kernel."""
    bsz, cin, lin = x.shape
    _, cout, k = w.shape
    if stride > 1:
        up = np.zeros((bsz, cin, (lin - 1) * stride + 1), dtype=x.dtype)
        up[:, :, ::stride] = x
    else:
        up = x
    wf = np.flip(w, axis=2).transpose(1, 0, 2)                         # (Cout, Cin, K)
    p = k - 1 - padding
    if p < 0:                                                            # crop instead of pad
        y = conv1d(up, wf, b, 1, 0, 0)
        y = y[:, :, -p: y.shape[2] + p]
        if output_padding:
            raise NotImplementedError("output_padding with padding >= k")
        return y
    return conv1d(up, wf, b, 1, p, p + output_padding)


def batchnorm(x: np.ndarray, mean: np.ndarray, var: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
              eps: float = 1e-5) -> np.ndarray:
    s = gamma / np.sqrt(var + eps)
    return x * s[None, :, None] + (beta - mean * s)[None, :, None]


def relu(x):
    return np.maximum(x, 0)


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def maxpool1d(x: np.ndarray, k: int = 3, stride: int = 2, pad: int = 1) -> np.ndarray:
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad)), constant_values=-np.inf)
    return sliding_window_view(x, k, axis=2)[:, :, ::stride, :].max(axis=3)


def same_pad(length: int, k: int, stride: int) -> tuple[int, int]:
    """TensorFlow 'same' padding (extra sample goes to the right)."""
    out = (length + stride - 1) // stride
    total = max((out - 1) * stride + k - length, 0)
    return total // 2, total - total // 2


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w.T + b
