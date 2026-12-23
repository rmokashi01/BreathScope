"""Training runs of the study. Same recipe as scripts/train_correncoder.py (optimiser, epochs, batch, loss, inner
validation, polarity harmonisation). Keys of a job:
  train     training set (bidmc, capno; runner.py adds the simulated populations)
  lo, hi    range of the time-scale factor (1, 1 = no time scaling)
  noise     1 = additive noise, baseline wander and modulation-channel drop-out
  ch        input channels
Every trained model is tested on the data sets it has not seen.
Usage: sweep.py jobs.json worker n_workers"""

from paths import BASE, ROOT
import sys, os, json, time
from common import *

MDIR = BASE + "/results/models"
RDIR = BASE + "/results/runs"
os.makedirs(MDIR, exist_ok=True)
os.makedirs(RDIR, exist_ok=True)


def training_data(name, D, harmonise):
    if name == "bidmc":
        z = np.load(os.path.join(CACHE, "bidmc_30hz.npz"))
        data = {k: z[k].astype(np.float32).copy() for k in z.files}
    else:
        data = {r["id"]: np.vstack([r["ch"], r["tgt"][None]]).astype(np.float32) for r in D["capno"]}
    flipped = []
    if harmonise:
        r = {k: float(np.corrcoef(v[1], v[4])[0, 1]) for k, v in data.items()}
        maj = 1.0 if sum(np.sign(list(r.values()))) >= 0 else -1.0
        for k, v in data.items():
            if np.sign(r[k]) != maj and abs(r[k]) >= 0.05:
                v[4] = -v[4]
                flipped.append(k)
    return data, flipped


class Sampler:
    """vectorised version of the original sampler (linear interpolation on the same grid)"""

    def __init__(self, data, recs, ch, hop, lo, hi, noise, rng, nm, room):
        T = max(v.shape[1] for v in data.values())
        self.A = np.stack([np.pad(data[r], ((0, 0), (0, T - data[r].shape[1]))) for r in recs])
        self.idx = np.array([(i, s) for i, r in enumerate(recs) for s in range(0, data[r].shape[1] - room, hop)])
        self.ch, self.lo, self.hi, self.noise, self.rng, self.nm = ch, lo, hi, noise, rng, nm
        self.u = np.linspace(0, 1, WIN)[None]

    def epoch(self):
        return self.rng.permutation(len(self.idx))

    def batch(self, ids):
        rng = self.rng
        ri, s = self.idx[ids].T
        B = len(ids)
        sc = np.exp(rng.uniform(np.log(self.lo), np.log(self.hi), B)) if self.hi > self.lo else np.ones(B)
        L = np.round(WIN * sc)
        pos = s[:, None] + (L - 1)[:, None] * self.u
        i0 = np.floor(pos + 1e-9).astype(int)
        fr = np.clip(pos - i0, 0, 1)[:, None]
        c = np.r_[self.ch, 4]
        g0 = self.A[ri[:, None, None], c[None, :, None], i0[:, None]]
        g1 = self.A[ri[:, None, None], c[None, :, None], i0[:, None] + 1]
        seg = g0 * (1 - fr) + g1 * fr
        x, y = norm(seg[:, :-1].astype(np.float64), self.nm), norm(seg[:, -1:].astype(np.float64), self.nm)
        if self.noise:
            x = x + rng.normal(size=x.shape) * rng.uniform(0, 0.3, (B, 1, 1))
            t = np.arange(WIN) / FS
            for j, cc in enumerate(self.ch):
                if cc == 0:
                    x[:, j] += rng.uniform(0, 0.5, (B, 1)) * np.sin(
                        2 * np.pi * rng.uniform(0.02, 0.1, (B, 1)) * t[None] + rng.uniform(0, 6.28, (B, 1))
                    )
                elif len(self.ch) > 1:
                    x[rng.random(B) < 0.15, j] = 0.0
            if self.nm == "zscore":
                x = norm(x, self.nm)
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))


def window_r(model, data, recs, ch, nm):
    rs = []
    for r in recs:
        a = data[r]
        st = window_starts(a.shape[1], WIN, WIN)
        ix = st[:, None] + np.arange(WIN)[None]
        X = norm(a[ch][:, ix].transpose(1, 0, 2).astype(np.float64), nm).astype(np.float32)
        o = infer(model, X)
        t = a[4][ix]
        o = o - o.mean(1, keepdims=True)
        t = t - t.mean(1, keepdims=True)
        rs.append(np.mean((o * t).sum(1) / (np.sqrt((o**2).sum(1) * (t**2).sum(1)) + 1e-8)))
    return float(np.mean(rs))


def train(job, data, recs):
    seed = job["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ch = job["ch"]
    m2 = job["arch"] == "official"
    nm = "minmax" if m2 else "zscore"
    if m2:
        base = OfficialCorrEncoder(0.5)
        val, fit = [], sorted(recs)
        ep, bs, wd, hop = 80, 30, 0.0, 288
    else:
        base = RehanCorrEncoder(len(ch), dropout=0.1)
        tr = rng.permutation(sorted(recs)).tolist()
        nv = max(2, int(round(0.15 * len(tr))))
        val, fit = tr[:nv], tr[nv:]
        ep, bs, wd, hop = 30, 64, 1e-4, job.get("hop", 45)
    model = Fast(base)
    S = Sampler(data, fit, ch, hop, job["lo"], job["hi"], job["noise"], rng, nm, job.get("room", 720))
    opt = torch.optim.Adam(base.parameters(), lr=1e-3, weight_decay=wd)
    best, bst, hist = -9, None, []
    for e in range(ep):
        model.train()
        o = S.epoch()
        tl = []
        for i in range(0, len(o) - bs + 1, bs):
            X, Y = S.batch(o[i : i + bs])
            opt.zero_grad()
            out = model(X)
            loss = torch.mean((out - Y) ** 2) if m2 else corr_smooth_loss(out, Y, delta=0.1)
            loss.backward()
            opt.step()
            tl.append(loss.item())
        h = [e + 1, float(np.mean(tl))]
        if val:
            v = window_r(base, data, val, ch, nm)
            h.append(v)
            if v > best:
                best, bst = v, {k: t.clone() for k, t in base.state_dict().items()}
        hist.append(h)
    if bst is not None:
        base.load_state_dict(bst)
    return base, nm, hist


def run(job, D):
    tag = job["tag"]
    out = os.path.join(RDIR, tag + ".pkl")
    if os.path.exists(out):
        return
    t = time.time()
    data, flipped = training_data(job["train"], D, job["harmonise"])
    rec = dict(job=job, flipped=flipped, est={})
    if job.get("cv"):  # within-data-set 5-fold cross-validation
        ds = job["train"]
        ids = sorted(data)
        fo = (
            json.load(open(ROOT + "/models/bidmc_folds.json"))
            if ds == "bidmc"
            else {r: int(i % 5) for i, r in enumerate(np.random.default_rng(0).permutation(ids).tolist())}
        )
        est = {}
        for k in range(5):
            m, nm, h = train({**job, "seed": job["seed"] + k}, data, [r for r in ids if fo[r] != k])
            te = [r for r in D[ds] if fo[r["id"]] == k]
            for r, e in zip(te, evaluate(m, te, job["ch"], nm)):
                est[r["id"]] = e
        rec["est"][ds + "_cv"] = [est[r["id"]] for r in D[ds]]
        s = summary(rec["est"][ds + "_cv"], D[ds])
        print(tag, ds + "_cv", round(s["mae"], 2), round(s["slope"], 2), f"{time.time()-t:.0f}s", flush=True)
    else:
        m, nm, h = train(job, data, sorted(data))
        rec["hist"] = h
        np.savez_compressed(
            os.path.join(MDIR, tag + ".npz"), **{k: v.astype(np.float32) for k, v in export_state(m).items()}
        )
        for ds in (("capno", "wesad") if job["train"] == "bidmc" else ("bidmc", "wesad")):
            rec["est"][ds] = evaluate(m, D[ds], job["ch"], nm)
            s = summary(rec["est"][ds], D[ds])
            print(
                tag,
                ds,
                "MAE",
                round(s["mae"], 2),
                "slope",
                round(s["slope"], 2),
                "bias",
                round(s["bias"], 2),
                f"{time.time()-t:.0f}s",
                flush=True,
            )
    pickle.dump(rec, open(out, "wb"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    jobs = json.load(open(sys.argv[1]))
    w, n = int(sys.argv[2]), int(sys.argv[3])
    D = build_test_cache()
    for i, j in enumerate(jobs):
        if i % n == w:
            try:
                run(j, D)
            except Exception as e:
                import traceback

                print("FAILED", j["tag"], repr(e), flush=True)
                traceback.print_exc()
    print("WORKER DONE", w, flush=True)
