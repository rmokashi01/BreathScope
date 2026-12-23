"""Shared code of the journal analyses: test caches, fast inference, window rates."""

from paths import BASE, ROOT, WEIGHTS
import os, sys, json, glob, pickle, time
import numpy as np, torch
from scipy.signal import detrend

OUT = BASE + "/results"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from breathscope.methods import prepare, _postfilter, run_m1
from breathscope.rate import (
    ref_rr_from_rr_trace,
    ref_rr_from_breath_times,
    eval_window_ends,
    alternating_extrema,
    RR_BAND,
)
from breathscope.signals import bandpass, resample_to, zscore, stitch_windows
from breathscope.inputs import channels_30hz, ppg_50hz, window_starts
from torch_models import OfficialCorrEncoder, RehanCorrEncoder, RRWaveNet, corr_smooth_loss, export_state
from fastconv import Fast

FS, WIN = 30.0, 288
CHN = ["ppg", "riiv", "riav", "rifv"]
CACHE = os.path.join(ROOT, "work", "cache")
os.makedirs(CACHE, exist_ok=True)


def norm(x, mode):
    if mode == "minmax":
        lo, hi = x.min(-1, keepdims=True), x.max(-1, keepdims=True)
        return (x - lo) / (hi - lo + 1e-8)
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)


def spectral_rates(sig, ends, fs=FS, win_s=32.0, band=RR_BAND, nfft=8192):
    """same estimator as breathscope.rate.rr_series_from_waveform, vectorised"""
    n = int(round(win_s * fs))
    out = np.full(len(ends), np.nan)
    b = np.round(np.asarray(ends) * fs).astype(int)
    a = b - n
    ok = (a >= 0) & (b <= sig.size)
    if not ok.any():
        return out
    X = sig[a[ok][:, None] + np.arange(n)[None]]
    X = detrend(X, axis=1) * np.hanning(n)[None]
    f = np.fft.rfftfreq(nfft, 1 / fs) * 60
    m = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    res = np.empty(len(X))
    for i in range(0, len(X), 512):
        P = np.abs(np.fft.rfft(X[i : i + 512], nfft, axis=1)[:, m]) ** 2
        res[i : i + 512] = f[m][P.argmax(1)]
    out[ok] = res
    return out


def belt_breaths(resp, fs):
    x = bandpass(resp, 0.05, 1.0, fs, order=2)
    pk, _ = alternating_extrema(x, fs)
    return pk / fs


def build_test_cache():
    p = os.path.join(CACHE, "test_cache.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    D = {"bidmc": [], "capno": [], "wesad": []}
    for f in sorted(glob.glob(ROOT + "/data/bidmc/*.npz")):
        d = np.load(f)
        fs = float(d["fs"])
        sh = prepare(d["ppg"], fs)
        m1 = run_m1(sh)
        r1 = ref_rr_from_breath_times(d["breaths_ann1_s"], sh.ends)
        r2 = ref_rr_from_breath_times(d["breaths_ann2_s"], sh.ends)
        tgt = bandpass(resample_to(d["resp"], fs, FS), 0.05, 0.8, FS)[: sh.ch30["n"]]
        D["bidmc"].append(
            pack(str(d["record"]), sh, np.nanmean(np.vstack([r1, r2]), 0), m1, tgt=tgt, ppg50=ppg_50hz(d["ppg"], fs))
        )
    for f in sorted(glob.glob(ROOT + "/data/capnobase/*.npz")):
        d = np.load(f)
        ends = d["sf_x"].astype(float)
        sh = prepare(d["ppg"], float(d["fs_ppg"]), ends)
        m1 = run_m1(sh)
        ref = ref_rr_from_rr_trace(d["rr_ref_t"], d["rr_ref"], ends)
        co2 = d["co2"].astype(float)
        fc = float(d["fs_co2"])
        n = sh.ch30["n"]
        c30 = resample_to(co2, fc, FS) if fc != FS else co2
        c30 = np.pad(c30, (0, max(0, n - c30.size)), mode="edge")[:n]
        tgt = bandpass(-c30, 0.05, 0.8, FS)
        r = pack(str(d["case"]), sh, ref, m1, tgt=tgt, ppg50=ppg_50hz(d["ppg"], float(d["fs_ppg"])))
        r.update(sf=d["sf_smart"].astype(float), group=str(d["group"]), vent=str(d["ventilation"]), age=float(d["age"]))
        D["capno"].append(r)
    for f in sorted(glob.glob(ROOT + "/data/wesad/S*.npz"), key=lambda p: int(os.path.basename(p)[1:-4])):
        z = np.load(f)
        sh = prepare(z["bvp"].astype(float), float(z["fs_bvp"]))
        m1 = run_m1(sh)
        ref = ref_rr_from_breath_times(belt_breaths(z["resp"].astype(float), float(z["fs_resp"])), sh.ends)
        r = pack(str(z["subject"]), sh, ref, m1, ppg50=ppg_50hz(z["bvp"].astype(float), float(z["fs_bvp"])))
        D["wesad"].append(r)
    pickle.dump(D, open(p, "wb"), protocol=4)
    return D


def pack(rid, sh, ref, m1, tgt=None, ppg50=None):
    pk = sh.beats.peaks / sh.fs if sh.beats.peaks.dtype.kind in "iu" else sh.beats.peaks
    hr = np.full(sh.ends.size, np.nan)
    for i, e in enumerate(sh.ends):
        q = pk[(pk > e - 32) & (pk <= e)]
        if q.size > 3:
            hr[i] = 60.0 / np.median(np.diff(q))
    return dict(
        id=rid,
        ch=np.stack([sh.ch30[c] for c in CHN]).astype(np.float32),
        ends=sh.ends,
        ref=ref,
        sqi=sh.sqi_ok_frac,
        hr=hr,
        m1=m1.rr,
        parts={k: m1.rr_parts[k] for k in ("RIIV", "RIAV", "RIFV", "Fusion (mean)")},
        tgt=None if tgt is None else tgt.astype(np.float32),
        ppg50=None if ppg50 is None else ppg50.astype(np.float32),
    )


def infer(model, X, bs=512):
    model.eval()
    f = Fast(model)
    f.eval()
    with torch.no_grad():
        return torch.cat([f(torch.from_numpy(X[i : i + bs])) for i in range(0, len(X), bs)]).numpy()[:, 0]


def reconstruct(model, ch, ch_idx, nm, hop=30, post=True):
    n = ch.shape[1]
    starts = window_starts(n, WIN, hop)
    X = norm(ch[ch_idx][:, starts[:, None] + np.arange(WIN)[None]].transpose(1, 0, 2).astype(np.float64), nm).astype(
        np.float32
    )
    w = stitch_windows(infer(model, X), starts, n)
    return _postfilter(w) if post else w


def weight_file(tag, mdir=None):
    """file with the weights of a network, or None if it has not been trained; the five networks of SimResp are supplied"""
    p = os.path.join(mdir or os.path.join(ROOT, "models"), tag + ".npz")
    if not os.path.exists(p) and tag.startswith("S_full_3ch_s"):
        p = os.path.join(WEIGHTS, f"simresp_{tag[-1]}.npz")
    return p if os.path.exists(p) else None


def load_torch(tag, kind, in_ch=4, mdir=None):
    p = weight_file(tag, mdir)
    if p is None:
        raise FileNotFoundError(f"network {tag} is not trained yet (runner.py)")
    z = np.load(p)
    m = (
        OfficialCorrEncoder(0.5)
        if kind == "official"
        else (RRWaveNet() if kind == "rrwavenet" else RehanCorrEncoder(in_ch, dropout=0.1))
    )
    sd = m.state_dict()
    m.load_state_dict({k: (torch.from_numpy(z[k]) if k in z.files else sd[k]) for k in sd})
    m.eval()
    return m


def evaluate(model, recs, ch_idx, nm):
    return [spectral_rates(reconstruct(model, r["ch"], ch_idx, nm), r["ends"]) for r in recs]


def summary(est, recs, key="ref"):
    e = np.concatenate(est)
    r = np.concatenate([q[key] for q in recs])
    ok = np.isfinite(e) & np.isfinite(r)
    per = [np.nanmean(np.abs(a - q[key])) if np.isfinite(a - q[key]).any() else np.nan for a, q in zip(est, recs)]
    me = np.array(
        [
            np.nanmedian(np.where(np.isfinite(q[key]), a, np.nan)) if np.isfinite(a).any() else np.nan
            for a, q in zip(est, recs)
        ]
    )
    mr = np.array([np.nanmedian(q[key]) for q in recs])
    k = np.isfinite(me) & np.isfinite(mr)
    return dict(
        mae=float(np.abs(e[ok] - r[ok]).mean()),
        subj_mae=float(np.nanmean(per)),
        slope=float(np.polyfit(mr[k], me[k], 1)[0]),
        r=float(np.corrcoef(mr[k], me[k])[0, 1]),
        bias=float((e[ok] - r[ok]).mean()),
        per=per,
    )


if __name__ == "__main__":
    t = time.time()
    torch.set_num_threads(2)
    D = build_test_cache()
    print("cache", {k: len(v) for k, v in D.items()}, round(time.time() - t), "s")
    for tag, kind, ci, nm in (
        ("m2_official_final", "official", [0], "minmax"),
        ("m4_proposed_final", "rehan", [0, 1, 2, 3], "zscore"),
    ):
        t = time.time()
        m = load_torch(tag, kind)
        for ds in ("capno", "wesad"):
            s = summary(evaluate(m, D[ds], ci, nm), D[ds])
            s.pop("per")
            print(tag, ds, {k: round(v, 3) for k, v in s.items()}, round(time.time() - t), "s")
