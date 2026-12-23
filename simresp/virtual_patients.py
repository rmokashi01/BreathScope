"""
Virtual patients: which breathing rate does a method report when the true rate is known exactly?

    python virtual_patients.py                 table for CorrEncoder (trained on BIDMC) and SimResp
    python virtual_patients.py --patients 10   ten patients per rate, as in the paper (slower)

A virtual patient is one simulated PPG recording with a pulse of 100 beats/min, fixed modulation depths, coloured
noise and realistic breaths: inspiration 25 %, expiration 40 % and pause 35 % of every breath. Only the breathing
rate changes. To test your own method, write a function  method(ppg, fs) -> reported rate (breaths/min)  and pass it
to table().
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

import simresp                                                                   # finds the BreathScope package
from simulator import pink
from breathscope.methods import prepare, run_m1                                  # noqa: E402
from breathscope.inputs import channels_30hz, stack_windows, window_starts       # noqa: E402
from breathscope.resp_deep import OfficialCorrEncoderNP, load_npz                # noqa: E402
from breathscope.signals import bandpass, stitch_windows                         # noqa: E402

warnings.filterwarnings("ignore", message="All-NaN slice")                        # Smart Fusion may leave every window of a patient unanswered
RATES = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44]


def breath(phase, inspiration=0.25, expiration=0.40):
    """One breath as a function of its phase (0-1); the rest of the cycle is a pause."""
    x = np.where(phase < inspiration, 0.5 * (1 - np.cos(np.pi * phase / inspiration)), 0.0)
    down = (phase >= inspiration) & (phase < inspiration + expiration)
    return np.where(down, 0.5 * (1 + np.cos(np.pi * (phase - inspiration) / expiration)), x)


def virtual_patient(rate, seed=0, pulse=100, seconds=80.0, fs=125.0, baseline=0.12, amplitude=0.10, frequency=0.05, noise=0.08):
    rng = np.random.default_rng(int(1000 * seed + 10 * rate))
    t = np.arange(int(seconds * fs)) / fs
    r = breath((rate / 60 * t + rng.uniform()) % 1.0)
    r = (r - r.mean()) / r.std() / np.sqrt(2)
    p = (np.cumsum(pulse / 60 * (1 + frequency * r)) / fs + rng.uniform()) % 1.0
    beat = np.exp(-0.5 * ((p - 0.22) / 0.085) ** 2) + 0.35 * np.exp(-0.5 * ((p - 0.52) / 0.11) ** 2)
    return beat * (1 - amplitude * r) - baseline * r + noise * pink(rng, t.size), fs


def table(methods, patients=3, rates=RATES):
    """methods: {name: function(ppg, fs) -> rate}. Prints the median reported rate; * marks an error above 1 breath/min."""
    print("true rate   " + "   ".join(f"{n:>14s}" for n in methods))
    out = {n: [] for n in methods}
    for rate in rates:
        cells = []
        for name, method in methods.items():
            v = float(np.median([method(*virtual_patient(rate, k)) for k in range(patients)]))
            out[name].append(v)
            cells.append(f"{v:13.1f}{'*' if abs(v - rate) > 1 else ' '}")
        print(f"{rate:9d}   " + "   ".join(cells), flush=True)
    return np.asarray(rates, float), {k: np.asarray(v) for k, v in out.items()}


def correncoder():
    """The published CorrEncoder trained on BIDMC, from the models folder of BreathScope."""
    root = next(p for p in sys.path if os.path.isdir(os.path.join(p, "breathscope")))
    net = OfficialCorrEncoderNP(load_npz(os.path.join(root, "models", "m2_official_final.npz")))

    def method(ppg, fs):
        ch = channels_30hz(ppg, fs)
        starts = window_starts(ch["n"], 288, 30)
        y = np.asarray(net(stack_windows(ch, ["ppg"], starts, 288, "minmax")))[:, 0]
        wave = bandpass(stitch_windows(y, starts, ch["n"]), 0.05, 1.0, 30.0, order=2)
        return np.nanmedian(simresp.rate_and_confidence(wave, np.arange(32.0, wave.size / 30.0 + 1e-9, 3.0))[0])
    return method


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--patients", type=int, default=2)
    a = a.parse_args()
    model = simresp.SimResp()
    table({"Smart Fusion": lambda x, fs: np.nanmedian(run_m1(prepare(x, fs)).rr),
           "CorrEncoder": correncoder(),
           "SimResp": lambda x, fs: np.nanmedian(model(x, fs)["rate"])}, a.patients)
