"""MIMIC PERform: networks trained on BIDMC plus simulated PPG, added to the stored results of the joined recordings"""

from mimic import *

torch.set_num_threads(1)
P = f"{OUT}/mimic_aj_windows.pkl"
R = pickle.load(open(P, "rb"))
D = pickle.load(open(os.path.join(CACHE, "mimic_aj.pkl"), "rb"))
for s in range(3):
    n = f"mix_3ch_s{s}"
    if n in R:
        continue
    m = load_torch(n, "rehan", in_ch=3, mdir=MD)
    R[n] = [dict(zip(("est", "conf"), rate_conf(reconstruct(m, q["ch"], [1, 2, 3], "zscore"), q["ends"]))) for q in D]
    r = np.concatenate([q["ref"] for q in D])
    e = np.concatenate([x["est"] for x in R[n]])
    print(n, round(float(np.mean(np.abs(e - r))), 2), flush=True)
pickle.dump(R, open(P, "wb"), protocol=4)
