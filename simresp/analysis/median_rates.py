"""Training-free method that answers every window: the median of the RIIV, RIAV and RIFV rates, each read with the spectral
estimator that is also used for the network outputs. Its confidence is the agreement of the three rates (minus their SD).
"""

from conf import *

if __name__ == "__main__":
    D = build_test_cache()
    O = {}
    for ds in D:
        O[ds] = []
        for q in D[ds]:
            e = np.stack([rate_conf(zscore(q["ch"][c].astype(float)), q["ends"])[0] for c in (1, 2, 3)])
            O[ds].append(
                dict(id=q["id"], est=np.median(e, 0), mean=e.mean(0), conf=-e.std(0), three=e.astype(np.float32))
            )
        r = np.concatenate([q["ref"] for q in D[ds]])
        e = np.concatenate([x["est"] for x in O[ds]])
        c = np.concatenate([x["conf"] for x in O[ds]])
        o = np.isfinite(e) & np.isfinite(r)
        ae = np.abs(e - r)[o]
        i = np.argsort(-c[o])
        print(
            ds,
            "MAE",
            round(ae.mean(), 2),
            "coverage",
            round(o.sum() / np.isfinite(r).sum(), 3),
            {q: round(ae[i[: int(q * len(i))]].mean(), 2) for q in (0.2, 0.4, 0.5, 0.55, 0.6, 0.7, 0.73, 0.8, 0.9)},
        )
    pickle.dump(O, open(OUT + "/median_rates.pkl", "wb"), protocol=4)
