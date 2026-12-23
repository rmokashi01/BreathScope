"""Rate-tracking probes (no labels are needed for either of them).
P1 playback probe : a real recording is played faster or slower (sampling-rate change), so its true breathing
                    rate is multiplied by a known factor s. Tracking slope = slope of log(estimate) on log(s)
                    inside each recording: 1 = the output follows the signal, 0 = the output stays at a preferred rate.
P2 synthetic probe: pulse train with baseline, amplitude and frequency modulation in which the breathing rate and the
                    pulse rate are set independently."""

from common import *

SPEEDS = [0.5, 0.63, 0.8, 1.0, 1.25, 1.6, 2.0]


def synth(hr, rr, dur=120.0, fs=125.0, bw=0.10, am=0.10, fm=0.05, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    ph0 = rng.uniform(0, 2 * np.pi)
    resp = np.sin(2 * np.pi * rr / 60 * t + ph0)
    f = hr / 60 * (1 + fm * resp)
    ph = np.cumsum(f) / fs + rng.uniform()
    p = ph % 1.0
    beat = np.exp(-0.5 * ((p - 0.22) / 0.085) ** 2) + 0.35 * np.exp(-0.5 * ((p - 0.52) / 0.11) ** 2)
    return beat * (1 + am * resp) + bw * resp + noise * rng.normal(size=t.size), fs


def rates_m3(model, p50, ends):
    w = 800
    e16 = np.arange(16, p50.size / 50 + 1e-9, 3.0)
    ix = (np.round(e16 * 50).astype(int) - w)[:, None] + np.arange(w)[None]
    X = p50[ix].astype(np.float64)
    X = ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)).astype(np.float32)[:, None]
    model.eval()
    with torch.no_grad():
        pr = torch.cat([model(torch.from_numpy(X[i : i + 100])) for i in range(0, len(X), 100)]).numpy()[:, 0]
    out = np.full(len(ends), np.nan)
    for i, e in enumerate(ends):
        m = (e16 >= e - 16 - 1e-6) & (e16 <= e + 1e-6)
        if m.any():
            out[i] = np.clip(pr[m].mean(), *RR_BAND)
    return out


def stim_real(ds, speeds=SPEEDS):
    """prepared inputs of the played-back recordings"""
    p = os.path.join(CACHE, f"probe_{ds}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    out = []
    for f in sorted(glob.glob(ROOT + ("/data/bidmc/*.npz" if ds == "bidmc" else "/data/capnobase/*.npz"))):
        d = np.load(f)
        fs = float(d["fs"] if ds == "bidmc" else d["fs_ppg"])
        rid = str(d["record"] if ds == "bidmc" else d["case"])
        for s in speeds:
            sh = prepare(d["ppg"], fs * s)
            m1 = run_m1(sh)
            out.append(
                dict(
                    id=rid,
                    s=s,
                    ch=np.stack([sh.ch30[c] for c in CHN]).astype(np.float32),
                    ends=sh.ends,
                    sqi=sh.sqi_ok_frac,
                    hr=60.0 / np.median(np.diff(sh.beats.peaks / sh.fs)) if sh.beats.peaks.size > 3 else np.nan,
                    m1=m1.rr,
                    m1f=m1.rr_parts["Fusion (mean)"],
                    ppg50=ppg_50hz(d["ppg"], fs * s).astype(np.float32),
                )
            )
    pickle.dump(out, open(p, "wb"), protocol=4)
    return out


RRS = [5, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 40, 45]
HRS = [50, 60, 70, 80, 90, 100, 110, 120, 130, 140]


def stim_synth(nrep=6):
    p = os.path.join(CACHE, "probe_synth.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    out = []
    conds = [(80, r) for r in RRS] + [(h, 15) for h in HRS]
    for hr, rr in conds:
        for k in range(nrep):
            x, fs = synth(hr, rr, seed=1000 * k + 7 * hr + rr)
            sh = prepare(x, fs)
            m1 = run_m1(sh)
            out.append(
                dict(
                    hr=hr,
                    rr=rr,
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
    torch.set_num_threads(1)
    t = time.time()
    S = stim_synth()
    print("synthetic stimuli", len(S), round(time.time() - t), "s")
    for ds in ("capno", "bidmc"):
        R = stim_real(ds)
        print(ds, len(R), round(time.time() - t), "s", flush=True)
