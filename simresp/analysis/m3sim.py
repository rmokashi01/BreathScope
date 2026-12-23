"""RRWaveNet (published architecture, direct rate regression) trained on the simulator instead of BIDMC.
Same optimiser, batch, early stopping and schedule as scripts/train_rrwavenet.py; bfloat16 autocast for speed."""

import sys
from probe import *
import simppg, simvar
from adabelief_pytorch import AdaBelief


def windows(kind, n, seed):
    p = os.path.join(CACHE, f"m3w_{kind}_{n}_{seed}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["X"], z["y"], z["g"]
    rng = np.random.default_rng(seed)
    X, y, g = [], [], []
    b0 = simppg.breathing
    for i in range(n):

        def br(q, dur, fs, rr=None):
            if kind == "narrow":
                rr = q.normal(17.7, 3.1)
                while not 6 <= rr <= 28:
                    rr = q.normal(17.7, 3.1)
            v, rr = b0(q, dur, fs, rr)
            br.v = v
            return v, rr

        simppg.breathing = br
        x, v, m = simppg.simulate(rng)
        p50 = ppg_50hz(x, 125.0)
        d = np.diff((v > 0.5 * np.median(v[v > 0.05])).astype(int))
        on = np.flatnonzero(d == 1) / 125.0  # breath onsets of the simulated volume
        for e in np.arange(16, 240 + 1e-9, 6.0):
            q = on[(on > e - 16 - 60 / 4) & (on <= e + 60 / 4)]
            iv = np.diff(q)
            mid = (q[1:] + q[:-1]) / 2
            k = (mid > e - 16) & (mid <= e)
            if k.any():
                b = int(round(e * 50))
                s = p50[b - 800 : b]
                if s.size == 800:
                    X.append(((s - s.mean()) / (s.std() + 1e-8)).astype(np.float32))
                    y.append(60 / np.mean(iv[k]))
                    g.append(i)
    simppg.breathing = b0
    X, y, g = np.asarray(X), np.asarray(y, np.float32), np.asarray(g)
    np.savez(p, X=X, y=y, g=g)
    return X, y, g


def fit(X, y, g, seed, log, max_ep=100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    u = np.unique(g)
    va = np.isin(g, rng.choice(u, int(round(0.2 * u.size)), replace=False))
    T = lambda a: torch.from_numpy(a)
    Xt, yt, Xv, yv = T(X[~va][:, None]), T(y[~va][:, None]), T(X[va][:, None]), T(y[va][:, None])
    m = RRWaveNet()
    print("train", len(Xt), "val", len(Xv), flush=True)
    opt = AdaBelief(m.parameters(), lr=1e-3, eps=1e-16, rectify=True, weight_decouple=False, print_change_log=False)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.25, patience=4, threshold=1e-4, threshold_mode="abs")
    best, wait = np.inf, 0
    t = time.time()
    for ep in range(max_ep):
        m.train()
        p = torch.randperm(len(Xt))
        tl = 0
        for i in range(0, len(Xt), 100):
            j = p[i : i + 100]
            opt.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                o = m(Xt[j])
            l = torch.mean((o.float() - yt[j]) ** 2)
            l.backward()
            opt.step()
            tl += l.item() * len(j)
        m.eval()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            pv = torch.cat([m(Xv[i : i + 500]).float() for i in range(0, len(Xv), 500)])
        vl = torch.mean((pv - yv) ** 2).item()
        sch.step(vl)
        print(
            log,
            ep + 1,
            "train",
            round(tl / len(Xt), 2),
            "val mse",
            round(vl, 2),
            "val mae",
            round(float((pv - yv).abs().mean()), 2),
            f"{time.time()-t:.0f}s",
            flush=True,
        )
        if vl < best:
            best, wait = vl, 0
        else:
            wait += 1
        if wait >= 10:
            break
    return m


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("TH", "1")))
    kind = sys.argv[1]
    X, y, g = windows(kind, 300, 11)
    print(kind, X.shape, "target rate median", np.median(y), np.percentile(y, [5, 95]), flush=True)
    m = fit(X, y, g, 69420, "m3_" + kind)
    np.savez_compressed(
        OUT + f"/models/m3_sim_{kind}.npz", **{k: v.astype(np.float32) for k, v in export_state(m).items()}
    )
    D = build_test_cache()
    est = {}
    for ds in ("bidmc", "capno"):
        est[ds] = [rates_m3(m, r["ppg50"], r["ends"]) for r in D[ds]]
        s = summary(est[ds], D[ds])
        print("RESULT", kind, ds, "MAE", round(s["mae"], 2), "slope", round(s["slope"], 2), flush=True)
    pickle.dump(est, open(OUT + f"/runs/m3_sim_{kind}.pkl", "wb"))
