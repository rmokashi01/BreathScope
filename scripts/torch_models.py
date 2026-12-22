"""
PyTorch definitions used for TRAINING only (the app runs the trained weights with
breathscope/nn_numpy.py, no PyTorch needed).

  OfficialCorrEncoder  Method 2. Layer-by-layer copy of the model in the official
                       repository harryjdavies/correncoder_ppg_respiration
                       (correncoder_capnobase_training.py): kernels 150/75/50, 8 maps,
                       stride 1, padding 20/20/10, ReLU-ReLU-Sigmoid encoder,
                       Sigmoid-ReLU-linear decoder, dropout 0.5, MSE loss, Adam 1e-3,
                       batch 30, 80 epochs.
  RehanCorrEncoder     Method 4 backbone. The re-implementation from the July 2026
                       code (stride 2, batch norm, padding k//2, solved output padding),
                       extended to several input channels.
  RRWaveNet            Method 3. Port of the official Keras model
                       (IoBT-VISTEC/RRWaveNet, models/rrwavenet.py): three multiscale
                       stride-5 convolutions (k = 16, 32, 64), eight dense-residual
                       blocks (64, 64, 128, 128, 256, 256, 512, 512), global average
                       pooling, 128-64-1 head, MSE loss, AdaBelief optimiser.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OfficialCorrEncoder(nn.Module):
    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv1d(1, 8, 150, padding=20), nn.ReLU(), nn.Dropout(dropout))
        self.layer2 = nn.Sequential(nn.Conv1d(8, 8, 75, padding=20), nn.ReLU(), nn.Dropout(dropout))
        self.layer3 = nn.Sequential(nn.Conv1d(8, 8, 50, padding=10), nn.Sigmoid(), nn.Dropout(dropout))
        self.layer4 = nn.Sequential(nn.ConvTranspose1d(8, 8, 50, padding=10), nn.Sigmoid())
        self.layer5 = nn.Sequential(nn.ConvTranspose1d(8, 8, 75, padding=20), nn.ReLU())
        self.layer6 = nn.Sequential(nn.ConvTranspose1d(8, 1, 150, padding=20))

    def forward(self, x):
        for l in (self.layer1, self.layer2, self.layer3, self.layer4, self.layer5, self.layer6):
            x = l(x)
        return x


def _out_len(l_in, k, s, p):
    return (l_in + 2 * p - k) // s + 1


class RehanCorrEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, win_len: int = 288, channels: int = 8,
                 kernels=(150, 75, 50), strides=(2, 2, 2), dropout: float = 0.0):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, win_len=win_len, channels=channels, kernels=list(kernels),
                        strides=list(strides), dropout=dropout)
        enc, lengths, l, c_in = [], [win_len], win_len, in_ch
        for k, s in zip(kernels, strides):
            p = k // 2
            enc += [nn.Conv1d(c_in, channels, k, stride=s, padding=p), nn.BatchNorm1d(channels), nn.ReLU()]
            if dropout > 0:
                enc.append(nn.Dropout(dropout))
            l = _out_len(l, k, s, p)
            lengths.append(l)
            c_in = channels
        self.encoder = nn.Sequential(*enc)
        dec, self.out_pad = [], []
        n = len(kernels)
        for i, (k, s) in enumerate(zip(reversed(kernels), reversed(strides))):
            l_in, l_t, p = lengths[n - i], lengths[n - i - 1], k // 2
            op = l_t - ((l_in - 1) * s - 2 * p + k)
            assert 0 <= op < s, "bad output padding"
            self.out_pad.append(op)
            out_ch = channels if i < n - 1 else 1
            dec.append(nn.ConvTranspose1d(channels, out_ch, k, stride=s, padding=p, output_padding=op))
            if i < n - 1:
                dec += [nn.BatchNorm1d(out_ch), nn.ReLU()]
                if dropout > 0:
                    dec.append(nn.Dropout(dropout))
        self.decoder = nn.Sequential(*dec)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class _SameConv(nn.Module):
    """Keras Conv1D(padding='same') including its asymmetric padding rule."""

    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.k, self.stride = k, stride
        self.conv = nn.Conv1d(cin, cout, k, stride=stride)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")     # HeNormal
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        L = x.shape[-1]
        out = (L + self.stride - 1) // self.stride
        tot = max((out - 1) * self.stride + self.k - L, 0)
        return self.conv(F.pad(x, (tot // 2, tot - tot // 2)))


def _bn(c):
    return nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)        # Keras defaults


class RRWaveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch_conv = nn.ModuleList([_SameConv(1, 1, k, 5) for k in (16, 32, 64)])
        self.branch_bn = nn.ModuleList([_bn(1) for _ in range(3)])
        self.blocks = nn.ModuleList()
        c = 3
        for n in (64, 64, 128, 128, 256, 256, 512, 512):
            self.blocks.append(nn.ModuleList([_SameConv(c, n, 3), _bn(n), _SameConv(n, n, 3), _bn(n)]))
            c += n
        self.fc1, self.fc2, self.fc3 = nn.Linear(c, 128), nn.Linear(128, 64), nn.Linear(64, 1)
        for fc in (self.fc1, self.fc2, self.fc3):                             # glorot_uniform
            nn.init.xavier_uniform_(fc.weight)
            nn.init.zeros_(fc.bias)

    @staticmethod
    def _pool_same(x):
        L = x.shape[-1]
        out = (L + 1) // 2
        tot = max((out - 1) * 2 + 3 - L, 0)
        x = F.pad(x, (tot // 2, tot - tot // 2), value=float("-inf"))
        return F.max_pool1d(x, 3, 2)

    def forward(self, x):
        br = [self._pool_same(F.relu(bn(conv(x)))) for conv, bn in zip(self.branch_conv, self.branch_bn)]
        x = torch.cat(br, 1)
        for c1, b1, c2, b2 in self.blocks:
            y = b2(c2(F.relu(b1(c1(x)))))
            x = torch.cat([x, y], 1)          # Keras: Concatenate()([y_in, x_out])
        x = F.relu(x.mean(-1))
        x = F.relu(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


def pearson_r(pred, target, eps=1e-8):
    pc = pred - pred.mean(-1, keepdim=True)
    tc = target - target.mean(-1, keepdim=True)
    return (pc * tc).sum(-1) / (torch.sqrt((pc ** 2).sum(-1) * (tc ** 2).sum(-1)) + eps)


def corr_smooth_loss(pred, target, delta: float = 0.1):
    """1 - Pearson r, plus delta x mean squared second difference of the z-scored output
    (the smoothness penalty planned in the July 2026 implementation plan)."""
    pred, target = pred.squeeze(1), target.squeeze(1)
    r = pearson_r(pred, target)
    loss = 1.0 - r
    if delta > 0:
        pz = (pred - pred.mean(-1, keepdim=True)) / (pred.std(-1, keepdim=True) + 1e-6)
        d2 = pz[..., 2:] - 2 * pz[..., 1:-1] + pz[..., :-2]
        loss = loss + delta * (d2 ** 2).mean(-1)
    return loss.mean()


def export_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
