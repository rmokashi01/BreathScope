from common import *


def rate_conf(sig, ends, fs=FS, win_s=32.0, band=(4, 60), nfft=8192):
    n = int(win_s * fs)
    out = np.full(len(ends), np.nan)
    cf = np.full(len(ends), np.nan)
    b = np.round(np.asarray(ends) * fs).astype(int)
    a = b - n
    ok = (a >= 0) & (b <= sig.size)
    X = detrend(sig[a[ok][:, None] + np.arange(n)[None]], axis=1) * np.hanning(n)[None]
    f = np.fft.rfftfreq(nfft, 1 / fs) * 60
    m = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    P = np.abs(np.fft.rfft(X, nfft, axis=1)[:, m]) ** 2
    F = f[m]
    k = P.argmax(1)
    r = F[k]
    w = np.abs(F[None] - r[:, None]) <= 3.0
    out[ok] = r
    cf[ok] = (P * w).sum(1) / P.sum(1)
    return out, cf


def curve(e, c, r):
    o = np.isfinite(e) & np.isfinite(r)
    e, c, r = e[o], c[o], r[o]
    i = np.argsort(-c)
    ae = np.abs(e - r)[i]
    return {q: ae[: max(1, int(q * len(ae)))].mean() for q in (0.3, 0.4, 0.549, 0.725, 0.9, 1)}
