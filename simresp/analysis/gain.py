"""Learned rate response of a waveform network: amplitude of its output at the breathing frequency when the only thing
that changes in the input is the breathing rate (pulse 80 beats/min; same modulation depth at every rate)."""

from probe import *


def modulated(rr, hr=80, dur=96.0, fs=125.0, bw=0.1, am=0.1, fm=0.05, shape="sine", noise=0.0, seed=0, second=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    p0 = rng.uniform(0, 2 * np.pi)
    w = 2 * np.pi * rr / 60
    if shape == "sine":
        r = np.sin(w * t + p0) + second * np.sin(2 * w * t + 2 * p0 + 0.6)
    else:  # short inspiration, passive expiration, end-expiratory pause
        q = ((w * t + p0) / (2 * np.pi)) % 1.0
        ti, te = 0.25, 0.40
        r = np.where(
            q < ti,
            0.5 * (1 - np.cos(np.pi * q / ti)),
            np.where(q < ti + te, 0.5 * (1 + np.cos(np.pi * (q - ti) / te)), 0.0),
        )
        r = (r - r.mean()) / r.std() / np.sqrt(2)
    f = hr / 60 * (1 + fm * r)
    p = (np.cumsum(f) / fs + rng.uniform()) % 1.0
    beat = np.exp(-0.5 * ((p - 0.22) / 0.085) ** 2) + 0.35 * np.exp(-0.5 * ((p - 0.52) / 0.11) ** 2)
    x = beat * (1 - am * r) - bw * r
    if noise:
        from simppg import pink

        x = x + noise * pink(rng, t.size)
    return x, fs


GR = np.arange(4, 46, 1.0)
HR_PROBE, N_PHASE = 100, 4  # pulse 100/min keeps every tested rate below half the pulse rate; 4 random phases


def stim_gain():
    p = os.path.join(CACHE, "gain_hr100.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))

    def one(rr, k):
        c = channels_30hz(*modulated(rr, hr=HR_PROBE, seed=int(rr) + 1000 * k))
        return np.stack([c[x] for x in CHN]).astype(np.float32)

    out = [(rr, one(rr, k)) for rr in GR for k in range(N_PHASE)]
    pickle.dump(out, open(p, "wb"))
    return out


def gain(model, ci, nm):
    g = []
    for rr, ch in stim_gain():
        n = ch.shape[1]
        st = window_starts(n, WIN, 15)
        st = st[(st > 150) & (st < n - WIN - 150)]
        X = norm(ch[ci][:, st[:, None] + np.arange(WIN)[None]].transpose(1, 0, 2).astype(np.float64), nm).astype(
            np.float32
        )
        Y = infer(model, X)
        t = (st[:, None] + np.arange(WIN)[None]) / FS
        e = np.exp(-2j * np.pi * rr / 60 * t)  # projection on the known frequency, coherent across windows
        Y = Y - Y.mean(1, keepdims=True)
        g.append(2 * np.abs(np.mean(Y * e)))
    return np.array(g).reshape(len(GR), N_PHASE).mean(1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"rr": GR}
    R["M2"] = gain(load_torch("m2_official_final", "official"), [0], "minmax")
    R["M4"] = gain(load_torch("m4_proposed_final", "rehan"), [0, 1, 2, 3], "zscore")
    for f in sorted(glob.glob(OUT + "/models/m4_ts1.0_s0.npz")):
        R["M4 no time scaling"] = gain(load_torch("m4_ts1.0_s0", "rehan", mdir=OUT + "/models"), [0, 1, 2, 3], "zscore")
    import pandas as pd

    T = pd.DataFrame(R)
    for c in T.columns[1:]:
        T[c] /= T[c].max()
    T.to_csv(OUT + "/gain_stored.csv", index=False)
    print(
        T[T.rr.isin([4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 33, 36, 40, 45])]
        .round(2)
        .T.to_string()
    )
