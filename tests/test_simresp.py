"""Tests of SimResp (folder simresp/): the simulator, the five supplied networks and the stored results.
Run:  python -m pytest tests/test_simresp.py   (or: python tests/test_simresp.py)"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "simresp"))
from simresp import SimResp, THRESHOLD  # noqa: E402
from simulator import breathing, simulate  # noqa: E402
from virtual_patients import correncoder, virtual_patient  # noqa: E402


def test_simulated_breathing_has_the_requested_rate():
    fs, minutes = 50.0, 4.0
    for rate in (6.0, 15.0, 40.0):
        found = []
        for seed in range(5):
            v, _ = breathing(np.random.default_rng(seed), 60 * minutes, fs, rate)
            found.append(find_peaks(v, height=0.3)[0].size / minutes)
        assert abs(np.mean(found) / rate - 1) < 0.1, (rate, found)


def test_simulated_recording():
    x, v, info = simulate(np.random.default_rng(0), dur=60.0)
    assert x.shape == v.shape == (7500,) and np.isfinite(x).all()
    assert 4 <= info["breathing_rate"] <= 45 and 45 <= info["pulse_rate"] <= 160
    assert info["pulse_rate"] >= 2.5 * info["breathing_rate"]


def test_simresp_finds_the_rate_of_virtual_patients():
    model = SimResp()
    assert len(model.nets) == 5
    for rate in (6, 9, 18, 30, 40):
        out = model(*virtual_patient(rate))
        assert abs(np.median(out["rate"]) - rate) < 1, (rate, np.median(out["rate"]))
        assert out["rate"].size == out["confidence"].size == out["t_end"].size
        assert np.array_equal(out["answered"], out["confidence"] >= THRESHOLD)


def test_network_trained_on_bidmc_doubles_slow_breathing():
    method = correncoder()
    assert abs(method(*virtual_patient(18)) - 18) < 1
    assert abs(method(*virtual_patient(9)) - 18) < 1


def test_stored_results():
    t = pd.read_csv(os.path.join(ROOT, "simresp", "results", "window_rates.csv"))
    t = t[t.reference.notna()]
    t["answered"] = t.simresp.where(t.simresp_confidence >= THRESHOLD)
    mae = {(d, m): (g[m] - g.reference).abs().mean() for d, g in t.groupby("data_set")
           for m in ("correncoder", "simresp", "answered")}
    expected = {"BIDMC": (1.56, 2.47, 1.38), "CapnoBase": (6.91, 2.81, 1.53),
                "MIMIC PERform": (3.56, 4.50, 2.37), "WESAD": (4.35, 6.83, 4.69)}
    for d, values in expected.items():
        assert np.allclose([mae[d, m] for m in ("correncoder", "simresp", "answered")], values, atol=0.0051), d


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
