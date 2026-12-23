"""Virtual-patient test: which rate does a method report when a simulated patient breathes at a known rate?
Pulse 100/min, fixed modulation depths, coloured noise, ten patients (noise, phase) per rate. Three breath shapes:
sine; short pause (inspiration 25 %, expiration 40 %, pause 35 % of the breath); long pause (25 %, 25 %, 50 %)."""

from gain import *
from simppg import pink
import pandas as pd

RATES = np.array(
    [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44], float
)
NP = 10
SHAPE = {"sine": None, "short": (0.25, 0.40), "long": (0.25, 0.25)}


def breath(q, shape):
    if SHAPE[shape] is None:
        return np.sin(2 * np.pi * q)
    ti, te = SHAPE[shape]
    return np.where(
        q < ti,
        0.5 * (1 - np.cos(np.pi * q / ti)),
        np.where(q < ti + te, 0.5 * (1 + np.cos(np.pi * (q - ti) / te)), 0.0),
    )


def patient(rate, k, shape, hr=100, dur=80.0, fs=125.0, bw=0.12, am=0.10, fm=0.05, noise=0.08):
    rng = np.random.default_rng(int(1000 * k + 10 * rate))
    t = np.arange(int(dur * fs)) / fs
    r = breath((rate / 60 * t + rng.uniform()) % 1.0, shape)
    r = (r - r.mean()) / r.std() / np.sqrt(2)
    p = (np.cumsum(hr / 60 * (1 + fm * r)) / fs + rng.uniform()) % 1.0
    beat = np.exp(-0.5 * ((p - 0.22) / 0.085) ** 2) + 0.35 * np.exp(-0.5 * ((p - 0.52) / 0.11) ** 2)
    return beat * (1 - am * r) - bw * r + noise * pink(rng, t.size), fs


def stim(shape):
    p = os.path.join(CACHE, f"virtual_{shape}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    out = []
    for r in RATES:
        for k in range(NP):
            x, fs = patient(r, k, shape)
            sh = prepare(x, fs)
            m1 = run_m1(sh)
            out.append(
                dict(
                    rate=r,
                    k=k,
                    ch=np.stack([sh.ch30[c] for c in CHN]).astype(np.float32),
                    ends=sh.ends,
                    m1=m1.rr,
                    ppg50=ppg_50hz(x, fs).astype(np.float32),
                )
            )
    pickle.dump(out, open(p, "wb"), protocol=4)
    return out


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    MD = OUT + "/models"
    x = np.linspace(0, 1, 2000, endpoint=False)
    J = {"CorrEncoder": ("m2_official_final", "official", [0], "minmax", None)}
    for v_ in ("real3_ts1.0", "real3_ts1.6", "S_narrow_3ch", "S_sine_3ch", "S_full_3ch", "rev_real3"):
        for q in range(5):
            J[f"{v_}_s{q}"] = (f"{v_}_s{q}", "rehan", [1, 2, 3], "zscore", MD)
    for v_ in ("S_full_m2", "rev_m2"):
        for q in range(3):
            J[f"{v_}_s{q}"] = (f"{v_}_s{q}", "official", [0], "minmax", MD)
    for shape in SHAPE:
        A = np.abs(np.fft.rfft(breath(x, shape) - breath(x, shape).mean()))
        print(f"\n== {shape}: second harmonic / fundamental {A[2] / A[1]:.2f}", flush=True)
        S = stim(shape)
        P = f"{OUT}/virtual_{shape}.csv"
        T = (
            pd.read_csv(P)
            if os.path.exists(P)
            else pd.DataFrame(dict(rate=[s["rate"] for s in S], k=[s["k"] for s in S]))
        )
        med = lambda f: [np.nanmedian(f(s)) for s in S]
        if "Smart Fusion" not in T:
            T["Smart Fusion"] = med(lambda s: s["m1"])
        for n, (t, kind, ci, nm, md) in J.items():
            if n in T or not weight_file(t, md):
                continue
            m = load_torch(t, kind, in_ch=len(ci), mdir=md)
            T[n] = med(lambda s: spectral_rates(reconstruct(m, s["ch"], ci, nm), s["ends"]))
            T.to_csv(P, index=False)
        if "SimResp" not in T:
            from simresp import wave

            T["SimResp"] = med(lambda s: spectral_rates(wave(s["ch"]), s["ends"]))
            T.to_csv(P, index=False)
        if "RRWaveNet" not in T:
            m3 = load_torch("m3_rrwavenet_bidmc", "rrwavenet")
            T["RRWaveNet"] = med(lambda s: rates_m3(m3, s["ppg50"], s["ends"][::4]))
            T.to_csv(P, index=False)
        M = T.groupby("rate").median().drop(columns="k")
        for n in M.columns:
            ok = np.abs(M[n].values - RATES) <= 1
            i = np.flatnonzero(ok)
            print(
                f"{n:16s} correct at {ok.sum():2d} of {len(ok)} rates, {RATES[i[0]] if len(i) else np.nan:.0f}-{RATES[i[-1]] if len(i) else np.nan:.0f}  | "
                + " ".join(f"{v:.0f}" for v in M[n].values)
            )
