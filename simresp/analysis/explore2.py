"""Exploration: train the compact network on the 'full2' population; test on BIDMC and on half of the MIMIC PERform patients (development half)."""

from sweep import *
from conf import rate_conf
from simwide2 import make2

torch.set_num_threads(1)
s = int(sys.argv[1])
data, _ = make2(480, 31 + s)
data = {k: v.copy() for k, v in data.items()}
t = time.time()
job = dict(
    tag=f"X_full2_s{s}",
    arch="rehan",
    ch=[1, 2, 3],
    lo=1.0,
    hi=1.0,
    noise=1,
    harmonise=0,
    seed=700 + s,
    hop=180,
    room=300,
)
m, nm, h = train(job, data, sorted(data))
np.savez_compressed(
    os.path.join(MDIR, job["tag"] + ".npz"), **{k: v.astype(np.float32) for k, v in export_state(m).items()}
)
print("trained", round(time.time() - t), "s", h[-1], flush=True)
D = build_test_cache()
A = pickle.load(open(os.path.join(CACHE, "mimic_aj.pkl"), "rb"))
ids = sorted(set(q["id"] for q in A))
dev = set(ids[::2])


def sc(recs):
    e, c, r = [], [], []
    for q in recs:
        a, b = rate_conf(reconstruct(m, q["ch"], [1, 2, 3], "zscore"), q["ends"])
        e.append(a)
        c.append(b)
        r.append(q["ref"])
    e, c, r = map(np.concatenate, (e, c, r))
    k = np.isfinite(e) & np.isfinite(r)
    e, c, r = e[k], c[k], r[k]
    i = np.argsort(-c)
    a = np.abs(e - r)
    return {q: round(float(a[i[: int(q * len(a))]].mean()), 2) for q in (0.4, 0.6, 0.8, 1)}


print("BIDMC", sc(D["bidmc"]), "MIMIC dev half", sc([q for q in A if q["id"] in dev]), flush=True)
m0 = load_torch(f"S_full_3ch_s{s}", "rehan", in_ch=3, mdir=MDIR)
m = m0
print("before: BIDMC", sc(D["bidmc"]), "MIMIC dev half", sc([q for q in A if q["id"] in dev]), flush=True)
