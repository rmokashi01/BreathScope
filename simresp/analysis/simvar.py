"""Simulator variants for the controlled experiments: only one property of the simulated population is changed."""

from simppg import *
import simppg


def make(kind, n, seed):
    p = os.path.join(CACHE, f"simv_{kind}_{n}_{seed}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    rng = np.random.default_rng(seed)
    out, meta = {}, []
    breathing0 = simppg.breathing

    def breathing(rng, dur, fs, rr=None):
        if kind == "narrow":  # breathing rates distributed like the BIDMC patients (mean 17.7, SD 3.1)
            rr = rng.normal(17.7, 3.1)
            while not 6 <= rr <= 28:
                rr = rng.normal(17.7, 3.1)
        v, rr = breathing0(rng, dur, fs, rr)
        if kind == "sine":  # same rates, but purely sinusoidal breaths
            t = np.arange(int(dur * fs)) / fs
            cv = rng.uniform(0, 0.1)
            w = 1 + cv * np.sin(2 * np.pi * rng.uniform(0.005, 0.02) * t + rng.uniform(0, 6.28))
            v = 0.5 * (1 + np.sin(2 * np.pi * np.cumsum(rr / 60 * w) / fs + rng.uniform(0, 6.28)))
        return v, rr

    simppg.breathing = breathing
    uni = None
    for i in range(n):
        if kind == "locked":  # pulse rate tied to breathing rate (quotient 4.5 +/- 0.4)

            class R:  # generator proxy: first uniform(45,160) call returns the tied value
                def __init__(s, g):
                    s.g = g
                    s.rr = None

                def __getattr__(s, a):
                    return getattr(s.g, a)

                def uniform(s, a=0.0, b=1.0, size=None):
                    if a == 45 and b == 160 and size is None:
                        return float(s.rr * np.clip(s.g.normal(4.5, 0.4), 3.4, 5.6))
                    return s.g.uniform(a, b, size)

            g = R(rng)
            rr = float(np.exp(rng.uniform(np.log(10), np.log(35))))
            g.rr = rr
            simppg.breathing = lambda q, dur, fs, _r=None, rr=rr: breathing0(rng, dur, fs, rr)
            x, v, m = simulate(g)
        else:
            x, v, m = simulate(rng)
        ch = channels_30hz(x, 125.0)
        tgt = bandpass(resample_to(v, 125.0, FS)[: ch["n"]], 0.05, 0.8, FS)
        out[f"sim_{i:04d}"] = np.stack([ch[c] for c in CHN] + [tgt]).astype(np.float32)
        m["ppg50"] = None
        meta.append(m)
    simppg.breathing = breathing0
    pickle.dump((out, meta), open(p, "wb"), protocol=4)
    return out, meta


if __name__ == "__main__":
    for k in ("full", "narrow", "sine", "locked"):
        o, m = make(k, 480, 11)
        rr = np.array([q["rr"] for q in m])
        hr = np.array([q["hr"] for q in m])
        print(
            k,
            len(o),
            "RR median",
            round(np.median(rr), 1),
            "5-95%",
            np.percentile(rr, [5, 95]).round(1),
            "HR",
            np.percentile(hr, [5, 50, 95]).round(0),
            "corr",
            round(np.corrcoef(rr, hr)[0, 1], 2),
            "HR/RR",
            np.percentile(hr / rr, [5, 50, 95]).round(1),
        )
