"""FFT versions of Conv1d / ConvTranspose1d that reuse the parameters of the original modules.
They compute the same operation (test_fast() below checks them against PyTorch) and only make the
training sweeps faster on a CPU."""

from paths import ROOT
import sys, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, ROOT + "/scripts")
from torch_models import OfficialCorrEncoder, RehanCorrEncoder


def _good(n):
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def fconv(x, w, b, s, p):
    n = x.shape[-1] + 2 * p
    k = w.shape[-1]
    N = _good(n)
    X = torch.fft.rfft(F.pad(x, (p, p)), N)
    W = torch.fft.rfft(w, N).conj()
    y = torch.fft.irfft((X.unsqueeze(1) * W.unsqueeze(0)).sum(2), N)[..., : n - k + 1]
    return y[..., ::s] + b.view(1, -1, 1)


def fconvt(x, w, b, s, p, op):
    L, k = x.shape[-1], w.shape[-1]
    if s > 1:
        up = x.new_zeros(x.shape[0], x.shape[1], (L - 1) * s + 1)
        up[..., ::s] = x
    else:
        up = x
    n = (L - 1) * s + k + op
    N = _good(n)
    X = torch.fft.rfft(up, N)
    W = torch.fft.rfft(w, N)  # w: in, out, k
    y = torch.fft.irfft((X.unsqueeze(2) * W.unsqueeze(0)).sum(1), N)
    out = (L - 1) * s - 2 * p + k + op
    return y[..., p : p + out] + b.view(1, -1, 1)


class Fast(nn.Module):
    """wraps a model; forward with FFT convolutions, same parameters"""

    def __init__(self, base):
        super().__init__()
        self.base = base
        if isinstance(base, RehanCorrEncoder):
            self.seqs = [base.encoder, base.decoder]
        else:
            self.seqs = [getattr(base, f"layer{i}") for i in range(1, 7)]

    def forward(self, x):
        for seq in self.seqs:
            for m in seq:
                if isinstance(m, nn.Conv1d):
                    x = fconv(x, m.weight, m.bias, m.stride[0], m.padding[0])
                elif isinstance(m, nn.ConvTranspose1d):
                    x = fconvt(x, m.weight, m.bias, m.stride[0], m.padding[0], m.output_padding[0])
                else:
                    x = m(x)
        return x


def test_fast():
    import time

    torch.set_num_threads(1)
    torch.manual_seed(0)
    for base, x in (
        (RehanCorrEncoder(4, dropout=0.0), torch.randn(64, 4, 288)),
        (OfficialCorrEncoder(0.0), torch.rand(30, 1, 288)),
    ):
        f = Fast(base)
        base.train()
        a = base(x)
        b = f(x)
        print(type(base).__name__, "max |diff|", float((a - b).abs().max()), "out range", float(a.abs().max()))
        base.zero_grad()
        (base(x) ** 2).sum().backward()
        g1 = [p.grad.clone() for p in base.parameters()]
        base.zero_grad()
        (f(x) ** 2).sum().backward()
        g2 = [p.grad.clone() for p in base.parameters()]
        print("   max rel grad diff", max(float((u - v).abs().max() / (u.abs().max() + 1e-9)) for u, v in zip(g1, g2)))
        for name, mm in (("orig", base), ("fast", f)):
            opt = torch.optim.Adam(base.parameters(), 1e-5)
            t = time.time()
            for _ in range(20):
                opt.zero_grad()
                (mm(x) ** 2).mean().backward()
                opt.step()
            print("   ", name, round((time.time() - t) * 50, 1), "ms/step")


if __name__ == "__main__":
    test_fast()
