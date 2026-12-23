"""MIMIC PERform adults: adjacent 32-s recordings of the same patient are joined again before processing (all methods)."""

from mimic import *


def build_joined():
    p = os.path.join(CACHE, "mimic_aj.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    d = sio.loadmat(RAW + "mimic_perform_large_test_a_data.mat", struct_as_record=False, squeeze_me=True)["data"]
    key = [(x.fix.mimic_details.file, x.subj_no) for x in d]
    st = [x.fix.mimic_perform_details.start_samp for x in d]
    runs = []
    for i in range(len(d)):
        if i and key[i] == key[i - 1] and st[i] == st[i - 1] + 4000:
            runs[-1].append(i)
        else:
            runs.append([i])
    out = []
    t = time.time()
    for j, r in enumerate(runs):
        ppg = np.concatenate([np.asarray(d[r[0]].ppg.v, float)] + [np.asarray(d[i].ppg.v, float)[1:] for i in r[1:]])
        fs = float(d[r[0]].ppg.fs)
        ends = 32.0 * np.arange(1, len(r) + 1)
        sh = prepare(ppg, fs, ends)
        m1 = run_m1(sh)
        q = pack(
            str(d[r[0]].fix.mimic_details.subj_id),
            sh,
            np.array([float(d[i].rr) for i in r]),
            m1,
            ppg50=ppg_50hz(ppg, fs),
        )
        q["imp"] = np.concatenate(
            [np.asarray(d[r[0]].imp.v, np.float32)] + [np.asarray(d[i].imp.v, np.float32)[1:] for i in r[1:]]
        )
        q["fs"] = fs
        q["win"] = r
        q["pos"] = np.arange(len(r))
        q["len"] = np.full(len(r), len(r))
        out.append(q)
    print("joined", len(out), round(time.time() - t), "s")
    pickle.dump(out, open(p, "wb"), protocol=4)
    return out


if __name__ == "__main__":
    build_joined()
