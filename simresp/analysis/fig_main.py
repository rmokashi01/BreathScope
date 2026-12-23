from figstyle import *
from conf import *
import warnings

warnings.filterwarnings("ignore")
D = build_test_cache()
R = pickle.load(open(OUT + "/final_windows.pkl", "rb"))
SIM = [f"S_full_3ch_s{s}" for s in range(5) if f"S_full_3ch_s{s}" in R]
D["mimic"] = pickle.load(open(os.path.join(CACHE, "mimic_aj.pkl"), "rb"))
[q.update(ref=np.round(q["ref"], 6)) for q in D["mimic"]]
MM_ = pickle.load(open(OUT + "/mimic_aj_windows.pkl", "rb"))
for k_, v_ in MM_.items():
    R.setdefault(k_, {})["mimic"] = v_
CW = pd.read_csv(ROOT + "/results/capnobase_windows.csv")
CW["case"] = CW.case.astype(str).str.zfill(4)
BEST = json.load(open(OUT + "/best_sim.json"))["tag"] if os.path.exists(OUT + "/best_sim.json") else "S_full_3ch_s2"
refs = {ds: np.concatenate([q["ref"] for q in D[ds]]) for ds in D}


def fig_response():
    """(a) breathing rates of the data sets, (b) learned response of the networks"""
    from simvar import make

    G = pd.read_csv(OUT + "/gain_all.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 54 * MM), gridspec_kw=dict(wspace=0.24, width_ratios=[1, 1.25]))
    b = np.arange(3, 48, 1.5)
    S, meta = make("full", 480, 11)
    sr = np.concatenate(
        [
            ref_rr_from_breath_times(alternating_extrema(v[4].astype(float), FS)[0] / FS, np.arange(32, 240, 12.0))
            for v in S.values()
        ]
    )
    a = ax[0]
    for i, (r, lab, c) in enumerate(
        (
            (refs["bidmc"], "BIDMC", C["ce"]),
            (refs["capno"], "CapnoBase", C["real"]),
            (refs["mimic"], "MIMIC PERform", C["real"]),
            (refs["wesad"], "WESAD", C["real"]),
            (sr, "Simulated", C["sim"]),
        )
    ):
        r = r[np.isfinite(r)]
        h = np.histogram(r, b, density=True)[0]
        h = h / h.max() * 0.86
        y = 4 - i
        a.fill_between(np.r_[b[:-1], b[-1]], y, y + np.r_[h, 0], step="post", color=c, alpha=0.35, lw=0)
        a.step(np.r_[b[:-1], b[-1]], y + np.r_[h, 0], where="post", color=c, lw=1)
        a.text(47, y + 0.42, lab, ha="right", fontsize=8.5, color=INK)
        a.plot(np.median(r), y, marker="|", ms=7, mew=1.4, color=INK, clip_on=False, zorder=5)
    a.set_yticks([])
    clean(a, None)
    a.spines["left"].set_visible(False)
    a.set_xlim(3, 47)
    a.set_ylim(-0.02, 5.0)
    a.set_xticks([10, 20, 30, 40])
    a.set_xlabel("Breathing rate (breaths/min)")
    panel(a, "a")
    h = np.histogram(refs["bidmc"][np.isfinite(refs["bidmc"])], b, density=True)[0]
    h /= h.max()
    a = ax[1]
    a.fill_between(np.r_[b[:-1], b[-1]], 0, np.r_[h, 0], step="post", color="#dcdcdc", lw=0)
    f = [c for c in G.columns if c.startswith("S_full_3ch")]
    M = G[f].mean(1)
    M = M / M.max()
    lo, hi = G[f].min(1), G[f].max(1)
    a.plot(G.rr, G["CorrEncoder"], color=C["ce"], lw=1.8)
    a.plot(G.rr, M, color=C["sim"], lw=1.8)
    a.text(20.0, 1.05, "CorrEncoder (trained on BIDMC)", fontsize=8, color=INK, ha="center", va="bottom")
    a.text(
        44.8,
        0.60,
        "SimResp (trained\non simulated PPG)",
        fontsize=8,
        color=INK,
        ha="right",
        va="bottom",
        linespacing=1.25,
    )
    a.add_patch(plt.Rectangle((27.9, 0.345), 1.5, 0.055, color="#dcdcdc", lw=0))
    a.text(30.0, 0.372, "rates of the\nBIDMC patients", fontsize=8, color=INK, va="center", linespacing=1.25)
    clean(a)
    a.set_xlim(4, 45)
    a.set_ylim(0, 1.18)
    a.set_yticks([0, 0.5, 1])
    a.set_xticks([10, 20, 30, 40])
    a.set_xlabel("Breathing rate (breaths/min)")
    a.set_ylabel("Response of the network (relative)")
    panel(a, "b")
    save(fig, "fig2_response")


def fig_scatter():
    g = CW.groupby("case")
    ref = g.ref.median()
    E = {
        "ce": g["M2 CorrEncoder"].median(),
        "rw": g["M3 RRWaveNet"].median(),
        "sf": g["Official Smart Fusion (Karlen)"].median(),
    }
    E["sim"] = pd.Series({x["id"]: np.nanmedian(x["est"]) for x in R["SimResp"]["capno"]})
    V = pd.read_csv(OUT + "/virtual_short.csv").groupby("rate").median()
    VK = {"ce": "CorrEncoder", "rw": "RRWaveNet", "sf": "Smart Fusion", "sim": "SimResp"}
    fig, ax = plt.subplots(1, 4, figsize=(W2, 55 * MM), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.09))
    for a, k, t in zip(
        ax,
        ("ce", "rw", "sf", "sim"),
        (
            "CorrEncoder\n(trained on BIDMC)",
            "RRWaveNet\n(trained on BIDMC)",
            "Smart Fusion\n(no training)",
            "SimResp\n(trained on simulated PPG)",
        ),
    ):
        a.axhspan(12.86, 22.15, color="#eeeeee", lw=0, zorder=0)
        a.plot([0, 46], [0, 46], color=INK, lw=0.7, zorder=1)
        a.plot([0, 23], [0, 46], color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
        a.plot(
            V.index, V[VK[k]], color=C[k], lw=5.5, alpha=0.28, solid_capstyle="round", solid_joinstyle="round", zorder=2
        )
        a.scatter(ref, E[k].reindex(ref.index), s=17, marker=MK[k], facecolor=C[k], edgecolor="white", lw=0.5, zorder=3)
        a.set_title(t, fontsize=8)
        clean(a, "both")
        a.set_xlim(3, 46)
        a.set_ylim(3, 46)
        a.set_xticks([10, 20, 30, 40])
        a.set_yticks([10, 20, 30, 40])
        a.set_aspect("equal")
    ax[0].set_ylabel("Reported rate (breaths/min)")
    ax[0].text(40.5, 36.3, "correct", rotation=45, fontsize=7, ha="center", va="center", color=INK)
    ax[0].text(16.4, 38.2, "twice the rate", rotation=63, fontsize=7, ha="center", va="center", color=INK)
    ax[1].text(45.3, 13.2, "training range", fontsize=7, ha="right", va="bottom", color=MUTED)
    fig.supxlabel("True rate (breaths/min)", fontsize=8.5, y=-0.005)
    save(fig, "fig3_scatter")


def fig_example(case="0333", t0=200, dur=48):
    q = next(r for r in D["capno"] if r["id"] == case)
    ce = next(x for x in R["CorrEncoder"]["capno"] if x["id"] == case)["wave"]
    sm = next(x for x in R["SimResp"]["capno"] if x["id"] == case)["wave"]
    i = slice(int(t0 * FS), int((t0 + dur) * FS))
    t = np.arange(int(dur * FS)) / FS
    z = lambda x: (x[i] - x[i].mean()) / x[i].std()
    fig = plt.figure(figsize=(W2, 62 * MM))
    gs = fig.add_gridspec(5, 2, width_ratios=[2.35, 1], hspace=0.12, wspace=0.16)
    lab = [
        ("PPG", q["ch"][0], MUTED),
        ("Baseline (RIIV)", q["ch"][1], INK),
        ("CorrEncoder", ce, C["ce"]),
        ("SimResp", sm, C["sim"]),
        ("Capnogram (inverted)", q["tgt"], INK),
    ]
    for k, (n, x, c) in enumerate(lab):
        a = fig.add_subplot(gs[k, 0])
        a.plot(t, z(np.asarray(x, float)), color=c, lw=0.7 if k == 0 else 1.3)
        a.set_yticks([])
        a.set_xlim(0, dur)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.set_ylabel(n, rotation=0, ha="right", va="center", labelpad=6, fontsize=8)
        if k < 4:
            a.set_xticks([])
            a.spines["bottom"].set_visible(False)
        else:
            a.set_xlabel("Time (s)")
        if k == 0:
            panel(a, "a", dx=-0.21, dy=0.9)
    a = fig.add_subplot(gs[:, 1])
    f0 = np.nanmedian(q["ref"])
    for j, (n, x, c) in enumerate(((lab[1]), (lab[2]), (lab[3]))):
        x = np.asarray(x, float)
        n_ = int(32 * FS)
        P = np.mean(
            [
                np.abs(np.fft.rfft(detrend(x[s : s + n_]) * np.hanning(n_), 8192))
                for s in range(0, len(x) - n_, n_ // 2)
            ],
            0,
        )
        f = np.fft.rfftfreq(8192, 1 / FS) * 60
        m = (f >= 4) & (f <= 36)
        a.fill_between(f[m], 2 - j, 2 - j + P[m] / P[m].max() * 0.85, color=c, alpha=0.28, lw=0)
        a.plot(f[m], 2 - j + P[m] / P[m].max() * 0.85, color=c, lw=1.3)
        a.text(35.6, 2 - j + 0.62, n, ha="right", fontsize=8)
    for m_, l in ((1, "true rate"), (2, "twice the rate")):
        a.plot([m_ * f0] * 2, [0, 2.95], color=INK, lw=0.8, ls="-" if m_ == 1 else (0, (3, 2)), zorder=0)
        a.text(m_ * f0, 3.0, l, fontsize=7.5, va="bottom", ha="center")
    a.set_yticks([])
    a.set_ylim(-0.02, 3.2)
    a.set_xlim(4, 36)
    a.set_xlabel("Rate (breaths/min)")
    [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
    panel(a, "b", dx=0.02, dy=0.96)
    save(fig, "fig4_example")


def curve(e, c, r, q):
    o = np.isfinite(e) & np.isfinite(r)
    e, c, r = e[o], c[o], r[o]
    i = np.argsort(-c)
    ae = np.cumsum(np.abs(e - r)[i]) / np.arange(1, len(i) + 1)
    return ae[(np.clip(q * len(ae), 1, len(ae)) - 1).astype(int)]


def fig_coverage():
    qs = np.linspace(0.1, 1, 91)
    fig, ax = plt.subplots(1, 4, figsize=(W2, 55 * MM), sharey=True, gridspec_kw=dict(wspace=0.07))
    MED = pickle.load(open(OUT + "/median_rates.pkl", "rb"))
    MED["mimic"] = MM_["med"]
    m1 = {
        "bidmc": np.concatenate([q["m1"] for q in D["bidmc"]]),
        "capno": np.concatenate([q["sf"] for q in D["capno"]]),
        "wesad": np.concatenate([q["m1"] for q in D["wesad"]]),
        "mimic": np.concatenate([q["m1"] for q in D["mimic"]]),
    }
    J = lambda s, ds, f: np.concatenate([x[f] for x in s[ds]])
    for a, ds, t in zip(
        ax, ("bidmc", "capno", "mimic", "wesad"), ("BIDMC", "CapnoBase", "MIMIC PERform", "WESAD (wrist)")
    ):
        r = refs[ds]
        L = np.array([curve(J(R[s], ds, "est"), J(R[s], ds, "conf"), r, qs) for s in SIM])
        a.fill_between(qs * 100, L.min(0), L.max(0), color=C["sim"], alpha=0.22, lw=0)
        a.plot(qs * 100, curve(J(MED, ds, "est"), J(MED, ds, "conf"), r, qs), color=C["sf"], lw=1.3, ls=(0, (5, 1.2)))
        a.plot(qs * 100, curve(J(R["SimResp"], ds, "est"), J(R["SimResp"], ds, "conf"), r, qs), color=C["sim"], lw=1.7)
        k = "CorrEncoder CV" if ds == "bidmc" else "CorrEncoder"
        a.plot(qs * 100, curve(J(R[k], ds, "est"), J(R[k], ds, "conf"), r, qs), color=C["ce"], lw=1.5)
        o = np.isfinite(m1[ds]) & np.isfinite(r)
        a.plot(
            100 * o.sum() / np.isfinite(r).sum(),
            np.abs(m1[ds] - r)[o].mean(),
            marker="o",
            ms=6,
            color=C["sf"],
            mec="white",
            mew=0.7,
            zorder=5,
        )
        k0 = np.nanmean(np.abs(17.98 - r))
        a.axhline(k0, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
        a.set_title(t, fontsize=8.5)
        clean(a)
        a.set_xlim(8, 102)
        a.set_ylim(0, 8.6)
        a.set_xticks([20, 40, 60, 80, 100])
    ax[0].set_ylabel("Mean absolute error (breaths/min)")
    fig.supxlabel("Windows answered (%)", fontsize=8.5, y=-0.075)
    T = dict(fontsize=7.2, color=INK)
    L_ = dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkB=2)
    ax[0].text(13, 2.16, "always 18", va="top", **T)
    ax[0].annotate("Smart Fusion", (52, 4.3), (38, 5.9), ha="center", va="bottom", arrowprops=L_, **T)
    ax[0].text(101, 5.05, "modulation\nmedian", ha="right", va="bottom", linespacing=1.0, **T)
    ax[0].text(86, 2.72, "SimResp", ha="center", va="bottom", **T)
    ax[0].text(101, 0.30, "CorrEncoder", ha="right", va="center", **T)
    ax[1].text(11, 7.08, "always 18", va="bottom", **T)
    ax[1].text(101, 6.25, "CorrEncoder", ha="right", va="top", **T)
    ax[1].annotate("Smart Fusion", (54.5, 1.5), (36, 2.6), ha="center", va="bottom", arrowprops=L_, **T)
    ax[1].text(101, 3.65, "SimResp", ha="right", va="bottom", **T)
    ax[1].text(101, 0.78, "modulation median", ha="right", va="top", **T)
    ax[2].text(101, 5.06, "always 18", ha="right", va="top", **T)
    ax[2].annotate("Smart Fusion", (57, 6.25), (40, 7.35), ha="center", va="bottom", arrowprops=L_, **T)
    ax[2].text(101, 7.15, "modulation\nmedian", ha="right", va="bottom", linespacing=1.0, **T)
    ax[2].text(66, 3.3, "SimResp", ha="right", va="bottom", **T)
    ax[2].text(101, 1.95, "CorrEncoder", ha="right", va="top", **T)
    ax[3].text(101, 3.42, "always 18", ha="right", va="top", **T)
    ax[3].text(75, 7.45, "Smart\nFusion", ha="left", va="bottom", linespacing=1.0, **T)
    ax[3].text(36, 4.95, "SimResp", ha="left", va="top", **T)
    ax[3].text(11, 7.35, "modulation\nmedian", ha="left", va="bottom", linespacing=1.0, **T)
    ax[3].text(101, 4.55, "CorrEncoder", ha="right", va="bottom", **T)
    save(fig, "fig6_coverage")


def fig_byrate():
    """MIMIC PERform adults: error against the true rate"""
    r = refs["mimic"]
    b = np.array([0, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 60])
    J = lambda k, f="est": np.concatenate([x[f] for x in R[k]["mimic"]])
    q = J("SimResp", "conf") >= 0.6
    pid = np.concatenate([[z["id"]] * len(z["ref"]) for z in D["mimic"]])
    rng = np.random.default_rng(1)
    U, inv = np.unique(pid, return_inverse=True)
    B_ = rng.integers(0, len(U), (2000, len(U)))
    fig, a = plt.subplots(figsize=(W1, 62 * MM))
    xx = np.linspace(7, 38, 200)
    a.plot(xx, np.abs(xx - 17.98), color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    A_ = np.ones(r.size, bool)
    for k, m, c, mk, lw in (
        ("CorrEncoder", A_, C["ce"], "s", 1.6),
        ("SimResp", A_, C["sim"], "v", 1.6),
        ("SimResp", q, C["sim"], None, 1.2),
    ):
        e = np.abs(J(k) - r)
        X, Y, Lo, Hi = [], [], [], []
        for lo, hi in zip(b[:-1], b[1:]):
            s = (r >= lo) & (r < hi) & m
            A = np.bincount(inv[s], e[s], len(U))
            n = np.bincount(inv[s], minlength=len(U))
            w = A[B_].sum(1) / np.maximum(n[B_].sum(1), 1)
            X.append(np.median(r[s]))
            Y.append(e[s].mean())
            Lo.append(np.percentile(w, 2.5))
            Hi.append(np.percentile(w, 97.5))
        if mk:
            a.fill_between(X, Lo, Hi, color=c, alpha=0.18, lw=0)
        a.plot(X, Y, color=c, lw=lw, marker=mk, ms=4.5, mec="white", mew=0.6, ls="-" if mk else (0, (2, 1.4)))
        print(k, [f"{x_:.1f}: {y_:.1f} [{l_:.1f}, {h_:.1f}]" for x_, y_, l_, h_ in zip(X, Y, Lo, Hi)])
    clean(a)
    a.set_xlim(7, 38)
    a.set_ylim(0, 20)
    a.set_yticks([0, 5, 10, 15, 20])
    a.set_xticks([10, 15, 20, 25, 30, 35])
    a.set_xlabel("Reference breathing rate (breaths/min)")
    a.set_ylabel("Mean absolute error (breaths/min)")
    T = dict(fontsize=8, color=INK)
    from matplotlib.lines import Line2D

    a.legend(
        [
            Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2))),
            Line2D([], [], color=C["ce"], lw=1.6, marker="s", ms=4.5, mec="white", mew=0.6),
            Line2D([], [], color=C["sim"], lw=1.6, marker="v", ms=4.5, mec="white", mew=0.6),
            Line2D([], [], color=C["sim"], lw=1.2, ls=(0, (2, 1.4))),
        ],
        ["always 18", "CorrEncoder (trained in this hospital)", "SimResp, all windows", "SimResp, windows it answers"],
        loc="upper left",
        bbox_to_anchor=(0.03, 1.02),
        fontsize=7.8,
        handlelength=2.2,
        labelspacing=0.35,
    )
    save(fig, "fig7_byrate")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["response", "scatter", "example", "coverage"]
    for n in todo:
        globals()["fig_" + n]()
