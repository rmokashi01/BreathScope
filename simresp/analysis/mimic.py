"""External test on the MIMIC PERform data sets (Zenodo 15906524, version 2.0): every method exactly as it was, no tuning.
A: Large Testing Dataset, 1257 recordings of 32 s from 166 adults (167 numbers in the file, two of them belong to one patient),
reference rates supplied with the data.
N: Testing Dataset, neonates, 100 recordings of 10 min, impedance signal only."""

from paths import ROOT
from probe import *
from conf import *
import scipy.io as sio, warnings

warnings.filterwarnings("ignore")
RAW = ROOT + "/data/mimic_perform/"
MD = OUT + "/models"


def build(kind):
    p = os.path.join(CACHE, f"mimic_{kind}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    f = RAW + ("mimic_perform_large_test_a_data.mat" if kind[0] == "a" else "mimic_perform_test_n_data.mat")
    d = sio.loadmat(f, struct_as_record=False, squeeze_me=True)["data"]
    out = []
    t = time.time()
    for i, x in enumerate(d):
        ppg = np.asarray(x.ppg.v, float)
        fs = float(x.ppg.fs)
        ends = np.array([32.0]) if kind == "a" else None
        sh = prepare(ppg, fs, ends)
        m1 = run_m1(sh)
        sid = str(x.fix.mimic_details.subj_id) if kind == "a" else str(x.fix.subj_id)
        ref = np.array([float(x.rr)]) if kind == "a" else np.full(sh.ends.size, np.nan)
        r = pack(sid, sh, ref, m1, ppg50=ppg_50hz(ppg, fs))
        r["imp"] = np.asarray(x.imp.v, np.float32)
        r["fs"] = fs
        out.append(r)
        if i % 200 == 0:
            print(kind, i, round(time.time() - t), "s", flush=True)
    pickle.dump(out, open(p, "wb"), protocol=4)
    return out


NETS = {"CorrEncoder": ("m2_official_final", "official", [0], "minmax", None)}
for v, k in (
    ("real3_ts1.0", 3),
    ("real3_ts1.6", 3),
    ("rev_real3", 3),
    ("S_narrow_3ch", 3),
    ("S_sine_3ch", 3),
    ("S_full_3ch", 5),
):
    for s in range(k):
        NETS[f"{v}_s{s}"] = (f"{v}_s{s}", "rehan", [1, 2, 3], "zscore", MD)
for v in ("S_full_m2", "rev_m2"):
    for s in range(3):
        NETS[f"{v}_s{s}"] = (f"{v}_s{s}", "official", [0], "minmax", MD)
if __name__ == "__main__":
    torch.set_num_threads(1)
    kind = sys.argv[1]
    D = build(kind)
    P = f"{OUT}/mimic_{kind}_windows.pkl"
    R = pickle.load(open(P, "rb")) if os.path.exists(P) else {}
    t = time.time()
    if "med" not in R:
        T3 = [np.stack([rate_conf(zscore(q["ch"][c].astype(float)), q["ends"])[0] for c in (1, 2, 3)]) for q in D]
        R["med"] = [dict(est=np.median(e, 0), conf=-e.std(0), three=e) for e in T3]
    W = {}
    for n, (tag, kd, ci, nm, md) in NETS.items():
        if n in R and not n.startswith("S_full_3ch"):
            continue
        m = load_torch(tag, kd, in_ch=len(ci), mdir=md)
        o = []
        for i, q in enumerate(D):
            w = reconstruct(m, q["ch"], ci, nm)
            e, c = rate_conf(w, q["ends"])
            o.append(dict(est=e, conf=c))
            if n.startswith("S_full_3ch"):
                W[i] = W.get(i, 0) + zscore(w) / 5
        R[n] = o
        print(kind, n, round(time.time() - t), "s", flush=True)
    R["SimResp"] = [dict(zip(("est", "conf"), rate_conf(W[i], q["ends"]))) for i, q in enumerate(D)]
    if "RRWaveNet" not in R:
        m3 = load_torch("m3_rrwavenet_bidmc", "rrwavenet")
        R["RRWaveNet"] = [dict(est=rates_m3(m3, q["ppg50"], q["ends"])) for q in D]
        print(kind, "RRWaveNet", round(time.time() - t), "s", flush=True)
    pickle.dump(R, open(P, "wb"), protocol=4)
    print("done", kind, flush=True)
