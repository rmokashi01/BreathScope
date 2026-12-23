"""Exploration only: wide population with stronger slow waves (up to twice the respiratory modulation) and recordings of 32-240 s."""

from simvar import *
import simppg, inspect


def make2(n, seed, slow=2.0, short=True):
    p = os.path.join(CACHE, f"simv_full2_{n}_{seed}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    src = inspect.getsource(simppg.simulate)
    assert "k = rng.uniform(0, 1, 3)" in src
    ns = dict(vars(simppg))
    exec(src.replace("k = rng.uniform(0, 1, 3)", f"k = rng.uniform(0, {slow}, 3)"), ns)
    sim = ns["simulate"]
    rng = np.random.default_rng(seed)
    out, meta = {}, []
    for i in range(n):
        x, v, m = sim(rng)
        seg = [(0, 240.0)]
        if short and i % 2:  # every second recording is cut into pieces of 32-64 s that are processed separately
            c = [0.0]
            while c[-1] < 240:
                c.append(c[-1] + rng.uniform(32, 64))
            c[-1] = 240.0
            seg = [(a, b) for a, b in zip(c[:-1], c[1:]) if b - a >= 20]
        parts = []
        for a, b in seg:
            y = x[int(a * 125) : int(b * 125)]
            ch = channels_30hz(y, 125.0)
            tg = bandpass(resample_to(v, 125.0, FS), 0.05, 0.8, FS)[int(round(a * FS)) :][: ch["n"]]
            k = min(ch["n"], tg.size)
            parts.append(np.stack([ch[c][:k] for c in CHN] + [tg[:k]]))
        out[f"sim_{i:04d}"] = np.concatenate(parts, 1).astype(np.float32)
        meta.append(m)
    pickle.dump((out, meta), open(p, "wb"), protocol=4)
    return out, meta


if __name__ == "__main__":
    t = time.time()
    o, m = make2(480, int(sys.argv[1]))
    print(len(o), round(time.time() - t), "s")
