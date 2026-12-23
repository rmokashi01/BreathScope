"""Job queue: every worker takes the next free job of queue/*.json (name order)."""

from paths import BASE, ROOT
import sys
from sweep import *
import sweep
from simvar import make

QD = BASE + "/analysis/queue"
LK = BASE + "/analysis/locks"
os.makedirs(QD, exist_ok=True)
os.makedirs(LK, exist_ok=True)
_old = sweep.training_data


def training_data(name, D, harmonise):
    if name.startswith("sim-"):  # sim-<variant>-<simulation seed>
        _, kind, seed = name.split("-")
        return {k: v.copy() for k, v in make(kind, 480, int(seed))[0].items()}, []
    if name.startswith("mix-"):  # BIDMC plus as many simulated 4-min recordings as give the same number of windows
        _, kind, seed = name.split("-")
        a, fl = _old("bidmc", D, 1)
        a = {k: v.copy() for k, v in a.items()}
        a.update({k: v.copy() for k, v in list(make(kind, 480, int(seed))[0].items())[:106]})
        return a, fl
    return _old(name, D, harmonise)


sweep.training_data = training_data


def go(job, D):
    tag = job["tag"]
    out = os.path.join(RDIR, tag + ".pkl")
    t = time.time()
    if os.path.exists(out):
        return
    data, fl = training_data(job["train"], D, job["harmonise"])
    rec = dict(job=job, flipped=fl, est={})
    ch = job["ch"]
    if job.get("cv"):
        ds = "capno" if job["train"] == "capno" else "bidmc"
        ids = [r["id"] for r in D[ds]]
        fo = (
            json.load(open(ROOT + "/models/bidmc_folds.json"))
            if ds == "bidmc"
            else {r: int(i % 5) for i, r in enumerate(np.random.default_rng(0).permutation(sorted(ids)).tolist())}
        )
        est = {}
        for k in range(5):
            m, nm, h = train({**job, "seed": job["seed"] + k}, data, [r for r in sorted(data) if fo.get(r, -1) != k])
            te = [r for r in D[ds] if fo[r["id"]] == k]
            for r, e in zip(te, evaluate(m, te, ch, nm)):
                est[r["id"]] = e
            np.savez_compressed(
                os.path.join(MDIR, f"{tag}_fold{k}.npz"),
                **{a: v.astype(np.float32) for a, v in export_state(m).items()},
            )
        rec["est"][ds + "_cv"] = [est[r["id"]] for r in D[ds]]
        s = summary(rec["est"][ds + "_cv"], D[ds])
        print(
            tag,
            ds + "_cv",
            "MAE",
            round(s["mae"], 2),
            "slope",
            round(s["slope"], 2),
            f"{time.time()-t:.0f}s",
            flush=True,
        )
    else:
        m, nm, h = train(job, data, sorted(data))
        rec["hist"] = h
        np.savez_compressed(
            os.path.join(MDIR, tag + ".npz"), **{a: v.astype(np.float32) for a, v in export_state(m).items()}
        )
        msg = [tag, f"{time.time()-t:.0f}s"]
        tests = [
            d
            for d in ("bidmc", "capno", "wesad")
            if D[d] and not (d == job["train"] or (d == "bidmc" and job["train"].startswith("mix")))
        ]
        for ds in tests:
            rec["est"][ds] = evaluate(m, D[ds], ch, nm)
            s = summary(rec["est"][ds], D[ds])
            msg.append(f"| {ds} MAE {s['mae']:.2f} slope {s['slope']:.2f} bias {s['bias']:.2f}")
        print(*msg, flush=True)
    pickle.dump(rec, open(out, "wb"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    D = build_test_cache()
    idle = 0
    while idle < 40:
        todo = [j for f in sorted(glob.glob(QD + "/*.json")) for j in json.load(open(f))]
        took = False
        for j in todo:
            if os.path.exists(os.path.join(RDIR, j["tag"] + ".pkl")):
                continue
            try:
                os.mkdir(os.path.join(LK, j["tag"]))
            except FileExistsError:
                continue
            took = True
            try:
                go(j, D)
            except Exception as e:
                import traceback

                print("FAILED", j["tag"], repr(e), flush=True)
                traceback.print_exc()
            break
        idle = 0 if took else idle + 1
        if not took:
            time.sleep(30)
    print("WORKER IDLE, EXIT", flush=True)
