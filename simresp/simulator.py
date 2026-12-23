"""
Simulated PPG for training a respiration network (the "virtual patients" of the paper).

Idea: a network copies the breathing rates of the people it was trained on. Therefore every
virtual patient gets a breathing rate and a pulse rate that are drawn INDEPENDENTLY of each
other from wide ranges (Table 2 of the paper).

    v, rate = breathing(rng, duration_s, fs)     breath-by-breath respiratory waveform (0 = empty lungs)
    x, v, info = simulate(rng)                   one simulated PPG recording and its breathing

Run this file directly to see one example:   python simulator.py
"""
from __future__ import annotations

import numpy as np

RATE = (4.0, 45.0)            # breathing rate, breaths/min (log-uniform)
PULSE = (45.0, 160.0)         # pulse rate, beats/min (uniform), at least 2.5 x the breathing rate
BASELINE = (0.02, 0.30)       # RIIV depth, share of the pulse height (log-uniform)
AMPLITUDE = (0.02, 0.25)      # RIAV depth (log-uniform)
FREQUENCY = (0.003, 0.12)     # RIFV depth (log-uniform)


def breathing(rng, dur, fs, rate=None):
    """Breaths made of an inspiration, an expiration and an optional pause."""
    rate = np.exp(rng.uniform(*np.log(RATE))) if rate is None else rate
    variation = rng.uniform(0, 0.20)                                  # breath-to-breath variation
    share_insp = rng.uniform(0.20, 0.50)                              # inspiration / whole breath
    pause = rng.uniform(0, 0.50) if rng.random() < 0.5 else 0.0       # share of the expiration
    drift = rng.uniform(-0.25, 0.25)                                  # slow change over the recording
    n = int(dur * fs)
    v = np.zeros(n)
    t, e = -rng.uniform(0, 60 / rate), 0.0
    while t < dur:
        e = 0.5 * e + rng.normal(0, variation * np.sqrt(0.75))
        length = np.clip(60 / rate * np.exp(e + drift * (t / dur - 0.5)), 1.0, 20.0)
        d = np.clip(share_insp * np.exp(rng.normal(0, 0.08)), 0.15, 0.60)
        t_in = d * length
        t_ex = (length - t_in) * (1 - pause)
        depth = np.exp(rng.normal(0, 0.1))
        i0, i1, i2 = (int(round((t + q) * fs)) for q in (0, t_in, t_in + t_ex))
        k = np.arange(max(i0, 0), min(i1, n))
        v[k] = depth * 0.5 * (1 - np.cos(np.pi * (k - i0) / max(i1 - i0, 1)))      # breathing in
        k = np.arange(max(i1, 0), min(i2, n))
        v[k] = depth * 0.5 * (1 + np.cos(np.pi * (k - i1) / max(i2 - i1, 1)))      # breathing out
        t += length
    return v, rate


def pink(rng, n):
    """Coloured (1/f) noise with unit standard deviation."""
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft((rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.sqrt(f), n)
    return x / x.std()


def simulate(rng, dur=240.0, fs=125.0):
    """One virtual patient: PPG x(t), breathing v(t) and the drawn parameters."""
    n = int(dur * fs)
    v, rate = breathing(rng, dur, fs)
    pulse = rng.uniform(*PULSE)
    while pulse < 2.5 * rate:
        pulse = rng.uniform(*PULSE)
    u = (v - v.mean()) / v.std()
    draw = lambda r: np.exp(rng.uniform(*np.log(r)))
    b, a, c = draw(BASELINE), draw(AMPLITUDE), draw(FREQUENCY)
    sign_a = rng.choice([-1, 1])                                       # both directions occur in patients
    sign_f = rng.choice([-1, 1], p=[0.7, 0.3])                         # pulse usually speeds up when breathing in
    delay = [int(rng.uniform(lo, hi) * fs) for lo, hi in ((-0.3, 0.8), (-1, 1), (-1, 1))]
    slow_share = rng.uniform(0, 1, 3)

    def slow_wave():                                                   # Mayer-type wave, 1.8-7.2 per min
        f = rng.uniform(0.03, 0.12) * (1 + 0.2 * pink(rng, n))
        return np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 6.28))

    freq = pulse / 60 * np.clip(1 - sign_f * c * np.roll(u, delay[2]) + c * slow_share[2] * slow_wave()
                                + 0.03 * rng.uniform(0, 1) * pink(rng, n), 0.5, 1.7)
    phase = (np.cumsum(freq) / fs + rng.uniform()) % 1.0
    m1, s1, m2, s2, h2 = (rng.uniform(*r) for r in ((.15, .28), (.06, .11), (.42, .62), (.07, .14), (.05, .60)))
    beat = np.exp(-0.5 * ((phase - m1) / s1) ** 2) + h2 * np.exp(-0.5 * ((phase - m2) / s2) ** 2)
    height = np.clip(1 + sign_a * a * np.roll(u, delay[1]) + a * slow_share[1] * slow_wave()
                     + 0.05 * rng.uniform(0, 1) * pink(rng, n), 0.1, 3)
    x = (beat * height - b * np.roll(u, delay[0]) + b * slow_share[0] * slow_wave()
         + rng.uniform(0, 0.15) * pink(rng, n) + rng.uniform(0, 0.04) * rng.normal(size=n))
    for _ in range(rng.poisson(0.5 * dur / 60)):                        # short artefacts
        s, w = rng.integers(0, n - int(4 * fs)), int(rng.uniform(0.5, 4) * fs)
        x[s:s + w] += rng.uniform(0.3, 2) * np.hanning(w) * pink(rng, w)
    return x, v, dict(breathing_rate=rate, pulse_rate=pulse, baseline=b, amplitude=a, frequency=c)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    x, v, info = simulate(np.random.default_rng(1))
    t = np.arange(x.size) / 125.0
    fig, ax = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
    ax[0].plot(t, v); ax[0].set_ylabel("breathing")
    ax[1].plot(t, x, lw=0.7); ax[1].set_ylabel("simulated PPG"); ax[1].set_xlabel("time (s)"); ax[1].set_xlim(0, 60)
    fig.suptitle(", ".join(f"{k} = {q:.2f}" for k, q in info.items()), fontsize=9)
    plt.show()
