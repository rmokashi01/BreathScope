"""Reference breathing rate from impedance pneumography: modified Count-orig breath detection with the impedance signal quality index
of Charlton et al., Biomed Signal Process Control 65 (2021) 102339. Checked against the rates supplied with MIMIC PERform (adults).
"""

import numpy as np
from scipy.signal import firwin, filtfilt, resample_poly, detrend


def lowpass(x, fs, cut):
    n = int(round(4 * fs / cut)) | 1
    b = firwin(n, cut, fs=fs, window="hamming")
    p = min(3 * n, x.size - 1)
    return filtfilt(b, [1.0], x, padlen=p)


def breaths(seg):
    """seg: one normalised, inverted, detrended segment -> peak indices and valid breaths"""
    d = np.diff(seg)
    pk = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) + 1
    tr = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0)) + 1
    if pk.size < 2 or tr.size < 2:
        return np.array([], int), []
    pk = pk[seg[pk] > 0.2 * np.percentile(seg[pk], 75)]
    tr = tr[seg[tr] < 0.2 * np.percentile(seg[tr], 25)]
    keep = []
    b = np.r_[-1, tr, seg.size]
    for i in range(b.size - 1):
        q = pk[(pk > b[i]) & (pk < b[i + 1])]
        if q.size:
            keep.append(q[np.argmax(seg[q])])
    keep = np.array(keep, int)
    v = [(keep[i], keep[i + 1]) for i in range(keep.size - 1) if ((tr > keep[i]) & (tr < keep[i + 1])).any()]
    return keep, v


def rate(imp, fs, cut=1.0, fd=5.0):
    """one 32-s segment -> (rate, quality ok)"""
    x = np.asarray(imp, float)
    x = lowpass(x, fs, cut)
    x = np.interp(np.arange(0, x.size / fs, 1 / fd), np.arange(x.size) / fs, x)
    if x.std() < 1e-12:
        return np.nan, False
    s = detrend(-(x - x.mean()) / x.std())
    pk, v = breaths(s)
    if len(v) < 2:
        return np.nan, False
    dur = np.array([b - a for a, b in v]) / fd
    rr = 60 / dur.mean()
    m = np.median(dur)
    if (
        dur.std(ddof=1) / dur.mean() >= 0.25
        or np.mean((dur > 1.5 * m) | (dur < 0.5 * m)) >= 0.15
        or dur.sum() <= 0.6 * s.size / fd
    ):
        return rr, False
    w = int(np.floor(np.mean(np.diff(pk)) / 2))
    B = [s[p - w : p + w + 1] for p in pk if p - w >= 0 and p + w + 1 <= s.size]
    if len(B) < 2:
        return rr, False
    B = np.array(B)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    T = B.mean(0)
    return rr, np.mean([np.corrcoef(b, T)[0, 1] for b in B]) > 0.75


if __name__ == "__main__":
    import pickle, os
    from common import CACHE

    D = pickle.load(open(os.path.join(CACHE, "mimic_a.pkl"), "rb"))
    r = np.array([q["ref"][0] for q in D])
    for cut in (1.0, 2.0):
        O = [rate(q["imp"], q["fs"], cut, 5.0 * cut) for q in D]
        e = np.array([o[0] for o in O])
        k = np.array([o[1] for o in O])
        print(
            f"cut {cut} Hz: quality ok {k.mean():.2f}; difference to the supplied rate, median {np.nanmedian(np.abs(e - r)):.2f}, mean {np.nanmean(np.abs(e - r)):.2f}, within 1: {np.nanmean(np.abs(e - r) <= 1):.3f}; with quality ok: mean {np.nanmean(np.abs(e - r)[k]):.2f}, within 1: {np.nanmean((np.abs(e - r) <= 1)[k]):.3f}"
        )
