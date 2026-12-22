"""Check that the NumPy inference engine reproduces PyTorch outputs for all three
network architectures (random weights, eval mode).

Needs PyTorch (pip install -r requirements-training.txt); skipped when it is not installed.
Run:  python -m pytest tests/test_numpy_parity.py   (or: python tests/test_numpy_parity.py)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _randomise_bn(model, torch):
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.3, 0.3)


def _check(torch, export_state, tm, nm_cls, x, **kw):
    tm.eval()
    _randomise_bn(tm, torch)
    with torch.no_grad():
        yt = tm(torch.from_numpy(x)).numpy()
    yn = nm_cls(export_state(tm), **kw)(x)
    d = np.abs(yt - yn).max()
    print(f"{type(tm).__name__:22s} out {yt.shape}  max|diff| = {d:.2e}")
    assert d < 1e-3 * max(1.0, np.abs(yt).max()), d


def test_numpy_matches_pytorch():
    try:
        import torch
    except ImportError:
        import pytest
        pytest.skip("PyTorch is not installed (only needed for training)")
    from torch_models import OfficialCorrEncoder, RehanCorrEncoder, RRWaveNet, export_state
    from breathscope.resp_deep import OfficialCorrEncoderNP, RehanCorrEncoderNP, RRWaveNetNP

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    _check(torch, export_state, OfficialCorrEncoder(), OfficialCorrEncoderNP,
           rng.random((3, 1, 288)).astype(np.float32))
    _check(torch, export_state, RehanCorrEncoder(in_ch=4, dropout=0.1), RehanCorrEncoderNP,
           rng.standard_normal((3, 4, 288)).astype(np.float32))
    _check(torch, export_state, RehanCorrEncoder(in_ch=1), RehanCorrEncoderNP,
           rng.standard_normal((3, 1, 288)).astype(np.float32))
    _check(torch, export_state, RRWaveNet(), RRWaveNetNP,
           rng.standard_normal((2, 1, 800)).astype(np.float32))


if __name__ == "__main__":
    test_numpy_matches_pytorch()
    print("all parity checks passed")
