from conf import *
from impref import rate

D = pickle.load(open(os.path.join(CACHE, "mimic_n.pkl"), "rb"))
ok_all = 0
tot = 0
for q in D:
    e = []
    for t in q["ends"]:
        b = int(round(t * q["fs"]))
        r, ok = rate(q["imp"][b - int(32 * q["fs"]) : b], q["fs"], 2.0, 10.0)
        e.append(r if ok else np.nan)
        ok_all += ok
        tot += 1
    q["ref"] = np.array(e)
pickle.dump(D, open(os.path.join(CACHE, "mimic_n.pkl"), "wb"), protocol=4)
r = np.concatenate([q["ref"] for q in D])
print(
    "quality ok",
    round(ok_all / tot, 2),
    "of",
    tot,
    "| patients with a reference",
    sum(np.isfinite(q["ref"]).any() for q in D),
    "| ref percentiles",
    np.nanpercentile(r, [5, 25, 50, 75, 95]).round(1),
)
