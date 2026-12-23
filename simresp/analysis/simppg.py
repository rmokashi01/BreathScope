"""Simulated PPG with breathing rate, pulse rate, breath shape and modulation depths drawn independently.
Ranges were set from physiology before any network was trained on the simulator:
breathing 4-45 breaths/min, pulse 45-160 beats/min, inspiratory fraction 0.2-0.5, optional end-expiratory pause,
baseline / amplitude / frequency modulation of random depth, slow (Mayer-type) waves, noise and short artefacts."""

from common import *


def breathing(rng, dur, fs, rr=None):
    rr = np.exp(rng.uniform(np.log(4), np.log(45))) if rr is None else rr
    cv = rng.uniform(0, 0.2)
    duty = rng.uniform(0.2, 0.5)
    pause = rng.uniform(0, 0.5) if rng.random() < 0.5 else 0.0
    drift = rng.uniform(-0.25, 0.25)
    n = int(dur * fs)
    v = np.zeros(n)
    t = -rng.uniform(0, 60 / rr)
    e = 0.0
    while t < dur:
        e = 0.5 * e + rng.normal(0, cv * np.sqrt(0.75))
        T = np.clip(60 / rr * np.exp(e + drift * (t / dur - 0.5)), 60 / 60, 60 / 3)
        d = np.clip(duty * np.exp(rng.normal(0, 0.08)), 0.15, 0.6)
        ti = d * T
        te = (T - ti) * (1 - pause)
        a = np.exp(rng.normal(0, 0.1))
        i0, i1, i2 = [int(round((t + q) * fs)) for q in (0, ti, ti + te)]
        k = np.arange(max(i0, 0), min(i1, n))
        v[k] = a * 0.5 * (1 - np.cos(np.pi * (k - i0) / max(i1 - i0, 1)))
        k = np.arange(max(i1, 0), min(i2, n))
        v[k] = a * 0.5 * (1 + np.cos(np.pi * (k - i1) / max(i2 - i1, 1)))
        t += T
    return v, rr


def pink(rng, n):
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft((rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.sqrt(f), n)
    return x / x.std()


def lag(x, L):
    return np.roll(x, L)


def simulate(rng, dur=240.0, fs=125.0):
    n = int(dur * fs)
    t = np.arange(n) / fs
    v, rr = breathing(rng, dur, fs)
    hr = rng.uniform(45, 160)
    while hr < 2.5 * rr:
        hr = rng.uniform(45, 160)
    r = (v - v.mean()) / v.std()
    LU = lambda a, b: np.exp(rng.uniform(np.log(a), np.log(b)))
    bw, am, fm = LU(0.02, 0.3), LU(0.02, 0.25), LU(0.003, 0.12)
    sa, sf = rng.choice([-1, 1]), rng.choice(
        [-1, 1], p=[0.7, 0.3]
    )  # sign of amplitude / interval change at inspiration
    lf = lambda: np.sin(
        2 * np.pi * np.cumsum(rng.uniform(0.03, 0.12) * (1 + 0.2 * pink(rng, n))) / fs + rng.uniform(0, 6.28)
    ) * np.sqrt(2)
    L = [int(rng.uniform(-0.3, 0.8) * fs), int(rng.uniform(-1, 1) * fs), int(rng.uniform(-1, 1) * fs)]
    k = rng.uniform(0, 1, 3)
    f = (
        hr
        / 60
        * np.clip(1 - sf * fm * lag(r, L[2]) + fm * k[2] * lf() + 0.03 * rng.uniform(0, 1) * pink(rng, n), 0.5, 1.7)
    )
    p = (np.cumsum(f) / fs + rng.uniform()) % 1.0
    c1, w1, c2, w2, a2 = (
        rng.uniform(0.15, 0.28),
        rng.uniform(0.06, 0.11),
        rng.uniform(0.42, 0.62),
        rng.uniform(0.07, 0.14),
        rng.uniform(0.05, 0.6),
    )
    beat = np.exp(-0.5 * ((p - c1) / w1) ** 2) + a2 * np.exp(-0.5 * ((p - c2) / w2) ** 2)
    env = np.clip(1 + sa * am * lag(r, L[1]) + am * k[1] * lf() + 0.05 * rng.uniform(0, 1) * pink(rng, n), 0.1, 3)
    x = (
        beat * env
        - bw * lag(r, L[0])
        + bw * k[0] * lf()
        + rng.uniform(0, 0.15) * pink(rng, n)
        + rng.uniform(0, 0.04) * rng.normal(size=n)
    )
    for _ in range(rng.poisson(0.5 * dur / 60)):  # short artefacts
        a = rng.integers(0, n - int(4 * fs))
        w = int(rng.uniform(0.5, 4) * fs)
        x[a : a + w] += rng.uniform(0.3, 2) * np.hanning(w) * pink(rng, w)
    return x, v, dict(rr=rr, hr=hr, bw=bw, am=am, fm=fm)


def sim_set(n=240, seed=2026):
    p = os.path.join(CACHE, f"sim_{n}_{seed}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    rng = np.random.default_rng(seed)
    out, meta = {}, []
    for i in range(n):
        x, v, m = simulate(rng)
        ch = channels_30hz(x, 125.0)
        tgt = bandpass(resample_to(v, 125.0, FS)[: ch["n"]], 0.05, 0.8, FS)
        out[f"sim_{i:04d}"] = np.stack([ch[c] for c in CHN] + [tgt]).astype(np.float32)
        meta.append(m)
    pickle.dump((out, meta), open(p, "wb"), protocol=4)
    return out, meta


if __name__ == "__main__":
    t = time.time()
    o, m = sim_set()
    print(len(o), next(iter(o.values())).shape, round(time.time() - t), "s")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(6, 5, figsize=(22, 12))
    for j, k in enumerate(list(o)[:5]):
        for i in range(5):
            ax[i, j].plot(np.arange(900) / 30, o[k][i, 1500:2400], lw=0.8)
        ax[0, j].set_title(", ".join(f"{a}={b:.2f}" for a, b in m[j].items()), fontsize=8)
        z = np.load(os.path.join(CACHE, "bidmc_30hz.npz"))
        q = z[z.files[j * 9]]
        ax[5, j].plot(np.arange(900) / 30, q[0, 1500:2400], lw=0.8)
        ax[5, j].set_title("real BIDMC PPG", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT + "/example_simulated_ppg.png", dpi=60)
