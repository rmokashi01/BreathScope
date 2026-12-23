"""Every number, table and test of the manuscript. Reads only stored results; writes tex/numbers.tex, tex/table_*.tex and results/numbers.json."""

from paths import BASE, ROOT
from conf import *
import pandas as pd, warnings
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
TEX = BASE + "/tex"
os.makedirs(TEX, exist_ok=True)
RUN = OUT + "/runs"
N = {}
rng = np.random.default_rng(2026)
D = build_test_cache()
R = pickle.load(open(OUT + "/final_windows.pkl", "rb"))
f2 = lambda x: f"{x:.2f}"
f1 = lambda x: f"{x:.1f}"
f0 = lambda x: f"{x:.0f}"
D["mimic"] = pickle.load(open(os.path.join(CACHE, "mimic_aj.pkl"), "rb"))
[q.update(ref=np.round(q["ref"], 6)) for q in D["mimic"]]
# 12.5 and 25 must not depend on the last bit
MM = pickle.load(open(OUT + "/mimic_aj_windows.pkl", "rb"))
M1 = pickle.load(
    open(OUT + "/mimic_a_windows.pkl", "rb")
)  # MIMIC PERform adults: joined recordings; isolated 32-s recordings
for k, v in MM.items():
    R.setdefault(k, {})["mimic"] = v
SIM = [f"S_full_3ch_s{s}" for s in range(5) if f"S_full_3ch_s{s}" in R]
IDS = {ds: np.concatenate([[q["id"]] * len(q["ref"]) for q in D[ds]]) for ds in D}
REF = {ds: np.concatenate([q["ref"] for q in D[ds]]) for ds in D}
cat = lambda k, ds, f="est": np.concatenate([x[f] for x in R[k][ds]])
CW = pd.read_csv(ROOT + "/results/capnobase_windows.csv")
WW = pd.read_csv(ROOT + "/results/wesad_resp_windows.csv")
folds = json.load(open(ROOT + "/models/bidmc_folds.json"))
# ---------------------------------------------------------------- data sets
for ds, k in (("bidmc", "b"), ("capno", "c"), ("wesad", "w"), ("mimic", "m")):
    r = REF[ds][np.isfinite(REF[ds])]
    N[k + "_nwin"] = f"{r.size:,}".replace(",", r"\,")
    N[k + "_med"] = f1(np.median(r))
    N[k + "_p5"], N[k + "_p95"] = f1(np.percentile(r, 5)), f1(np.percentile(r, 95))
from simvar import make

S, _ = make("full", 480, 11)
sr = np.concatenate(
    [
        ref_rr_from_breath_times(alternating_extrema(v[4].astype(float), FS)[0] / FS, np.arange(32, 240.1, 3.0))
        for v in S.values()
    ]
)
sr = sr[np.isfinite(sr)]
N["s_med"], N["s_p5"], N["s_p95"] = f1(np.median(sr)), f1(np.percentile(sr, 5)), f1(np.percentile(sr, 95))
B = pd.read_csv(ROOT + "/results/beats_capnobase.csv")
N["beat_se"], N["beat_n"], N["beat_ppv"] = (
    f1(100 * B.tp.sum() / B.n_ref.sum()),
    f"{int(B.n_ref.sum()):,}".replace(",", r"\,"),
    f1(100 * B.tp.sum() / (B.tp + B.fp).sum()),
)
med = np.nanmedian(REF["bidmc"])
N["w_dur"] = f0(np.median([q["ends"][-1] for q in D["wesad"]]) / 60)
fb = np.array([folds[i] for i in IDS["bidmc"]])
cb = np.zeros(len(fb))
for k in range(5):
    cb[fb == k] = np.nanmedian(REF["bidmc"][fb != k])
EST = {
    "bidmc": {
        "const": [cb],
        "sf": [np.concatenate([q["m1"] for q in D["bidmc"]])],
        "ce": [cat("CorrEncoder CV", "bidmc")],
    },
    "capno": {
        "const": [np.full(len(REF["capno"]), med)],
        "sf": [np.concatenate([q["sf"] for q in D["capno"]])],
        "sfown": [np.concatenate([q["m1"] for q in D["capno"]])],
        "ce": [cat("CorrEncoder", "capno")],
        "rw": [CW["M3 RRWaveNet"].values],
    },
    "wesad": {
        "const": [np.full(len(REF["wesad"]), med)],
        "sf": [np.concatenate([q["m1"] for q in D["wesad"]])],
        "ce": [cat("CorrEncoder", "wesad")],
        "rw": [WW["m3"].values],
    },
    "mimic": {
        "const": [np.full(len(REF["mimic"]), med)],
        "sf": [np.concatenate([q["m1"] for q in D["mimic"]])],
        "ce": [cat("CorrEncoder", "mimic")],
        "rw": [cat("RRWaveNet", "mimic")],
    },
}
TS = json.load(open(OUT + "/threshold_simresp.json"))
THR = min(float(k) for k, v in TS.items() if v[1] < 1.0)
N["thr"] = f1(THR)  # lowest step of 0.1 with a mean error below 1 on held-out simulated recordings
MD = pickle.load(open(OUT + "/median_rates.pkl", "rb"))
MD["mimic"] = MM["med"]
for ds in EST:
    EST[ds]["mod"] = [np.concatenate([x["est"] for x in MD[ds]])]
    EST[ds]["sim"] = [cat("SimResp", ds)]
    EST[ds]["simt"] = [np.where(cat("SimResp", ds, "conf") >= THR, cat("SimResp", ds), np.nan)]
    EST[ds]["single"] = [cat(s, ds) for s in SIM]
    if ds == "mimic":
        EST[ds]["real"] = [cat(f"real3_ts1.0_s{s}", ds) for s in range(3)]
    elif not ds == "bidmc" and os.path.exists(RUN + "/real3_ts1.0_s0.pkl"):
        EST[ds]["real"] = [
            np.concatenate(pickle.load(open(f"{RUN}/real3_ts1.0_s{s}.pkl", "rb"))["est"][ds])
            for s in range(3)
            if os.path.exists(f"{RUN}/real3_ts1.0_s{s}.pkl")
        ]
if os.path.exists(RUN + "/cv_bidmc_real3.pkl"):
    EST["bidmc"]["real"] = [np.concatenate(pickle.load(open(RUN + "/cv_bidmc_real3.pkl", "rb"))["est"]["bidmc_cv"])]


def boot(ds, runs, nb=5000):
    """pooled MAE over windows, averaged over the runs, with a bootstrap over recordings"""
    r, ids = REF[ds], IDS[ds]
    u, inv = np.unique(ids, return_inverse=True)
    have = np.isfinite(r)
    T = []
    for e in runs:
        ok = have & np.isfinite(e)
        T.append(
            (np.bincount(inv[ok], np.abs(e - r)[ok], len(u)), np.bincount(inv[ok], minlength=len(u)).astype(float))
        )
    i = rng.integers(0, len(u), (nb, len(u)))
    b = np.mean([a[i].sum(1) / np.maximum(n[i].sum(1), 1) for a, n in T], 0)
    m = np.mean([a.sum() / n.sum() for a, n in T])
    cov = np.mean([n.sum() for _, n in T]) / have.sum()
    return m, *np.percentile(b, [2.5, 97.5]), cov


def slope(ds, runs):
    o = []
    for e in runs:
        g = pd.DataFrame(dict(id=IDS[ds], e=e, r=REF[ds])).dropna().groupby("id").median()
        o.append(np.polyfit(g.r, g.e, 1)[0])
    return np.mean(o)


per = lambda ds, runs, mask=None: pd.Series(
    np.mean(
        [
            pd.DataFrame(
                dict(
                    id=IDS[ds],
                    a=np.where(mask, np.abs(e - REF[ds]), np.nan) if mask is not None else np.abs(e - REF[ds]),
                )
            )
            .groupby("id")
            .a.mean()
            .values
            for e in runs
        ],
        0,
    )
)
TAB = {ds: {k: (*boot(ds, v), slope(ds, v) if k != "const" else 0.0) for k, v in EST[ds].items()} for ds in EST}
json.dump(
    {ds: {k: [float(x) for x in v] for k, v in t.items()} for ds, t in TAB.items()},
    open(OUT + "/table_main.json", "w"),
    indent=1,
)
for ds, k in (("bidmc", "b"), ("capno", "c"), ("wesad", "w"), ("mimic", "m")):
    for m, v in TAB[ds].items():
        N[f"{k}_{m}"] = f2(v[0])
        N[f"{k}_{m}_cov"] = f0(100 * v[3])
        N[f"{k}_{m}_sl"] = f2(v[4])
    N[k + "_mae_t"], N[k + "_cov_t"] = f2(TAB[ds]["simt"][0]), f0(100 * TAB[ds]["simt"][3])


# ---------------------------------------------------------------- tests (per recording, Holm within a data set)
def holm(p):
    o = np.argsort(p)
    q = np.empty(len(p))
    run = 0
    for j, i in enumerate(o):
        run = max(run, min(1, (len(p) - j) * p[i]))
        q[i] = run
    return q


P = {}
for ds in EST:
    ks = [k for k in ("const", "sf", "mod", "ce", "rw", "real") if k in EST[ds]]
    ps = []
    for k in ks:
        m = np.isfinite(EST[ds]["sf"][0]) & np.isfinite(REF[ds]) if k == "sf" else None
        a, b = per(ds, EST[ds]["sim"], m), per(ds, EST[ds][k], m)
        o = a.notna() & b.notna()
        ps.append(wilcoxon(a[o], b[o]).pvalue)
    P[ds] = dict(zip(ks, holm(np.array(ps))))


def ptxt(p):
    return "$<$ 0.001" if p < 0.001 else f"= {p:.3f}" if p < 0.1 else f"= {p:.2f}"


N["p_ce"] = ptxt(P["capno"]["ce"])
N["p_mod_b"], N["p_mod_c"] = ptxt(P["bidmc"]["mod"]), ptxt(P["capno"]["mod"])
json.dump({d: {k: float(v) for k, v in q.items()} for d, q in P.items()}, open(OUT + "/p_values.json", "w"), indent=1)
N["p_ce_const"] = f2(wilcoxon(per("capno", EST["capno"]["ce"]), per("capno", EST["capno"]["const"])).pvalue)
N["p_rw_const"] = ptxt(wilcoxon(per("capno", EST["capno"]["rw"]), per("capno", EST["capno"]["const"])).pvalue)
a = np.isfinite(EST["capno"]["sf"][0]) & np.isfinite(REF["capno"])
mm = lambda runs, ds="capno", m=a: np.mean([np.abs(e - REF[ds])[m].mean() for e in runs])
N["c_ce_m"], N["c_rw_m"], N["c_sim_m"] = (
    f2(mm(EST["capno"]["ce"])),
    f2(mm(EST["capno"]["rw"])),
    f2(mm(EST["capno"]["sim"])),
)
ab = np.isfinite(EST["bidmc"]["sf"][0]) & np.isfinite(REF["bidmc"])
N["b_sim_m"] = f2(mm(EST["bidmc"]["sim"], "bidmc", ab))
# ---------------------------------------------------------------- behaviour of the published networks
G = pd.read_csv(OUT + "/gain_all.csv")
g = G["CorrEncoder"].values
x = G.rr.values
N["pk_ce"] = f0(x[g.argmax()])


def cross(g):
    i = np.flatnonzero(g >= 0.5)
    lo, hi = i[0], i[-1]
    L = x[lo] if lo == 0 else np.interp(0.5, [g[lo - 1], g[lo]], [x[lo - 1], x[lo]])
    H = x[hi] if hi == len(g) - 1 else np.interp(-0.5, [-g[hi], -g[hi + 1]], [x[hi], x[hi + 1]])
    return L, H


N["lo_ce"], N["hi_ce"] = map(f0, cross(g))
r = REF["capno"]
e = EST["capno"]["ce"][0]
sl = r <= 12.5
q = e / r
N["ce_slow_dbl"], N["ce_slow_ok"] = f0(100 * np.mean(np.abs(q[sl] / 2 - 1) <= 0.05)), f0(
    100 * np.mean(np.abs(q[sl] - 1) <= 0.05)
)
md = (r > 12.5) & (r <= 25)
N["ce_mid"] = f2(np.abs(e - r)[md].mean())
N["slow_share"] = f0(100 * np.mean(sl[np.isfinite(r)]))
q = np.array([np.mean(np.abs(s[sl] / r[sl] / 2 - 1) <= 0.05) for s in EST["capno"]["sim"]])
N["sim_slow_dbl"] = f0(100 * q.mean())
q1 = np.array([np.mean(np.abs(s[sl] / r[sl] / 2 - 1) <= 0.05) for s in EST["capno"]["single"]])
N["sim_slow_ok"] = f0(100 * np.mean([np.mean(np.abs(s[sl] / r[sl] - 1) <= 0.05) for s in EST["capno"]["sim"]]))
N["sim_slow_mae"] = f2(np.mean([np.abs(s - r)[sl].mean() for s in EST["capno"]["sim"]]))
rw = EST["capno"]["rw"][0]
rw = rw[np.isfinite(rw)]
N["rw_lo"], N["rw_hi"] = f1(np.percentile(rw, 5)), f1(np.percentile(rw, 95))
PB = pd.read_csv(OUT + "/probe_playback.csv")
A = pd.read_csv(
    OUT + "/playback_all.csv"
)  # playback test: only speeds that keep the pulse at 62-200/min and the breathing at 4-45/min
kk = lambda T: [f"{a}|{str(b).lstrip('0')}|{c:.2f}" for a, b, c in zip(T.ds, T.id, T.s)]
PB["k"], A["k"] = kk(PB), kk(A)
PB = PB.merge(A.drop(columns=["ds", "id", "s"]), on="k")
h1 = PB[PB.s == 1].set_index(["ds", "id"]).hr
PB["h"] = [h1[(a, b)] * s for a, b, s in zip(PB.ds, PB.id, PB.s)]
PB = PB[(PB.h >= 62) & (PB.h <= 200) & (PB.ref >= 4) & (PB.ref <= 45)]


def play(ds, k):
    v = [
        np.polyfit(np.log(g.s[g[k].notna()]), np.log(g[k][g[k].notna()]), 1)[0]
        for _, g in PB[PB.ds == ds].groupby("id")
        if g[k].notna().sum() >= 3
    ]
    return np.median(v)


for a, d in (("b", "bidmc"), ("c", "capno")):
    N["pb_ce_" + a], N["pb_sf_" + a] = f2(play(d, "M2")), f2(play(d, "M1"))
    N["pb_sim_" + a] = f2(play(d, "SimResp")) if "SimResp" in PB else "??"
    if "S_narrow_3ch_s0" in PB:
        N["pb_narrow_" + a] = f2(play(d, "S_narrow_3ch_s0"))
N["pb_rw_c"] = f2(play("capno", "M3"))
N["pb_sim_txt"] = (
    N["pb_sim_b"] + " on both hospital data sets"
    if N["pb_sim_b"] == N["pb_sim_c"]
    else N["pb_sim_b"] + " on BIDMC and " + N["pb_sim_c"] + " on CapnoBase"
)


def amp(x, f0, n=int(32 * FS)):
    Q = np.sqrt(
        np.mean(
            [
                np.abs(np.fft.rfft(detrend(x[s : s + n]) * np.hanning(n), 8192)) ** 2
                for s in range(0, len(x) - n, n // 2)
            ],
            0,
        )
    )
    f = np.fft.rfftfreq(8192, 1 / FS) * 60
    g = lambda c: Q[(f > c * 0.93) & (f < c * 1.07)].max()
    return g(2 * f0) / g(f0)


slow = [i for i, z in enumerate(D["capno"]) if np.nanmedian(z["ref"]) <= 12.5]
h = {
    "in": [amp(D["capno"][i]["ch"][1].astype(float), np.nanmedian(D["capno"][i]["ref"])) for i in slow],
    "ce": [amp(R["CorrEncoder"]["capno"][i]["wave"].astype(float), np.nanmedian(D["capno"][i]["ref"])) for i in slow],
    "sim": [amp(R["SimResp"]["capno"][i]["wave"].astype(float), np.nanmedian(D["capno"][i]["ref"])) for i in slow],
}
N["n_slow_cases"] = str(len(slow))
N["h_in"], N["h_ce"], N["h_sim"] = f1(np.median(h["in"])), f1(np.median(h["ce"])), f1(np.median(h["sim"]))
N["n_flip"] = "18"
for d, a in (("bidmc", "b"), ("capno", "c")):
    T3 = np.concatenate([x["three"] for x in MD[d]], 1)
    for j, k in enumerate(("riiv", "riav", "rifv")):
        N[f"{a}_{k}"] = f2(np.nanmean(np.abs(T3[j] - REF[d])))
# ---------------------------------------------------------------- virtual patients (virtual.py) and what they predict for the real CapnoBase cases
V = pd.read_csv(OUT + "/virtual_short.csv").groupby("rate").median()
vr = V.index.values
vc = V["CorrEncoder"].values
good = np.abs(vc - vr) <= 1
i = np.flatnonzero(good)
assert np.all(np.diff(i) == 1)
N["vp_lo"], N["vp_hi"] = f0(vr[i[0]]), f0(vr[i[-1]])
hi = vc[vr > vr[i[-1]]]
N["vp_hi_min"], N["vp_hi_max"] = f0(hi.min()), f0(hi.max())
N["vp_9"] = f0(V["CorrEncoder"][9.0])
w = V["RRWaveNet"].values
N["vp_rw_lo"], N["vp_rw_hi"] = f0(w.min()), f0(w.max())
N["vp_sim_max"] = f1(np.abs(V["SimResp"].values - vr).max())
N["vp_n"] = str(len(vr))


def vrange(names):  # rates that every network of a population reads correctly
    ok = np.all([np.abs(V[n].values - vr) <= 1 for n in names if n in V], 0)
    i = np.flatnonzero(ok)
    assert np.all(np.diff(i) == 1), names
    return f0(vr[i[0]]), f0(vr[i[-1]])


N["vp_real_lo"], N["vp_real_hi"] = vrange([f"real3_ts1.0_s{s}" for s in range(3)])
N["vp_16_lo"], N["vp_16_hi"] = vrange([f"real3_ts1.6_s{s}" for s in range(3)])
mref = np.array([np.nanmedian(z["ref"]) for z in D["capno"]])
act = np.array([np.nanmedian(x["est"]) for x in R["CorrEncoder"]["capno"]])
near = np.array([np.abs(vr - a).argmin() for a in mref])
pred = vc[near] / vr[near] * mref
N["vp_within"], N["vp_true"], N["vp_cases"] = (
    str(int((np.abs(pred - act) <= 2).sum())),
    str(int((np.abs(mref - act) <= 2).sum())),
    str(len(mref)),
)


# ---------------------------------------------------------------- confidence
def half(ds, runs, confs, q=0.5):
    o = []
    for e, c in zip(runs, confs):
        ok = np.isfinite(e) & np.isfinite(REF[ds])
        i = np.flatnonzero(ok)[np.argsort(-c[ok])]
        o.append(np.abs(e - REF[ds])[i[: int(q * len(i))]].mean())
    return np.mean(o)


N["c_ce_half"] = f2(half("capno", EST["capno"]["ce"], [cat("CorrEncoder", "capno", "conf")]))
N["c_sim_half"], N["b_sim_half"] = (f2(half(d, EST[d]["sim"], [cat("SimResp", d, "conf")])) for d in ("capno", "bidmc"))
for d, a, k in (
    ("bidmc", "b", "sf"),
    ("capno", "c", "sf"),
    ("capno", "c", "sfown"),
    ("wesad", "w", "sf"),
    ("mimic", "m", "sf"),
):
    N[f"{a}_sim_at_{k}"] = f2(half(d, EST[d]["sim"], [cat("SimResp", d, "conf")], TAB[d][k][3]))
    N[f"{a}_ce_at_{k}"] = f2(
        half(d, EST[d]["ce"], [cat("CorrEncoder CV" if d == "bidmc" else "CorrEncoder", d, "conf")], TAB[d][k][3])
    )
for d, a in (("bidmc", "b"), ("capno", "c")):
    N[f"{a}_mod_at_sf"] = f2(half(d, EST[d]["mod"], [np.concatenate([x["conf"] for x in MD[d]])], TAB[d]["sf"][3]))
for d, a in (("bidmc", "b"), ("capno", "c"), ("wesad", "w"), ("mimic", "m")):
    m = np.isfinite(EST[d]["simt"][0]) & np.isfinite(REF[d])
    N[a + "_const_t"] = f2(np.abs(EST[d]["const"][0] - REF[d])[m].mean())
vt = np.concatenate([[q["vent"]] * len(q["ref"]) for q in D["capno"]])
gr = np.concatenate([[q["group"]] * len(q["ref"]) for q in D["capno"]])
ce, sr_ = EST["capno"]["ce"][0], EST["capno"]["sim"][0]
rr_ = REF["capno"]
dbl = np.abs(ce / rr_ / 2 - 1) <= 0.05
N["ce_dbl_contr"], N["ce_dbl_spont"] = f0(100 * dbl[(vt == "controlled") & np.isfinite(rr_)].mean()), f0(
    100 * dbl[(vt == "spontaneous") & np.isfinite(rr_)].mean()
)
N["ce_dbl_conf"] = f2(np.median(cat("CorrEncoder", "capno", "conf")[dbl]))
for a, m in (
    ("child", gr == "paediatric"),
    ("adult", gr == "adult"),
    ("contr", vt == "controlled"),
    ("spont", vt == "spontaneous"),
):
    N["c_sim_" + a] = f2(np.nanmean(np.abs(sr_ - rr_)[m]))
    N["c_ce_" + a] = f2(np.nanmean(np.abs(ce - rr_)[m]))


# ---------------------------------------------------------------- waveform agreement with the capnogram (best lag 0-4 s)
def lag_r(est, ref):
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    return max(c(est[: est.size - L] if L else est, ref[L:]) for L in range(0, 121, 3))


wf = {}
for k, W in (("ce", ["CorrEncoder"]), ("sim", ["SimResp"])):
    wf[k] = np.mean(
        [
            [
                lag_r(xx["wave"].astype(float), zscore(z["tgt"].astype(float)))
                for xx, z in zip(R[w]["capno"], D["capno"])
            ]
            for w in W
        ],
        0,
    )
    N["wf_" + k] = f2(np.median(wf[k]))
WP = pd.read_csv(ROOT + "/results/capnobase_waveform_per_case.csv")
N["wf_sf"] = f2(WP[WP.method == "M1 Smart Fusion"].r_best_lag_0_4s.median())
N["wf_ce_stored"] = f2(WP[WP.method == "M2 CorrEncoder"].r_best_lag_0_4s.median())
N["p_wf"] = ptxt(wilcoxon(wf["sim"], wf["ce"]).pvalue)
N["w_sqi"] = f0(100 * np.mean(np.concatenate([z["sqi"] for z in D["wesad"]]) >= 0.5))
N["w_sqi_mean"] = f0(100 * np.nanmean(np.concatenate([z["sqi"] for z in D["wesad"]])))


# ---------------------------------------------------------------- training populations
def runs(pat, ds, n=5):
    if ds == "mimic":
        return [float(np.nanmean(np.abs(cat(f"{pat}_s{s}", ds) - REF[ds]))) for s in range(n) if f"{pat}_s{s}" in MM]
    o = [
        np.mean(
            np.abs(np.concatenate(pickle.load(open(f"{RUN}/{pat}_s{s}.pkl", "rb"))["est"][ds]) - REF[ds])[
                np.isfinite(REF[ds])
            ]
        )
        for s in range(n)
        if os.path.exists(f"{RUN}/{pat}_s{s}.pkl") and ds in pickle.load(open(f"{RUN}/{pat}_s{s}.pkl", "rb"))["est"]
    ]
    return o


def cv(tag, ds):
    p = f"{RUN}/{tag}.pkl"
    return (
        [np.nanmean(np.abs(np.concatenate(pickle.load(open(p, "rb"))["est"][ds + "_cv"]) - REF[ds]))]
        if os.path.exists(p)
        else []
    )


POP = {
    "real": dict(
        bidmc=cv("cv_bidmc_real3", "bidmc"), capno=runs("real3_ts1.0", "capno"), mimic=runs("real3_ts1.0", "mimic")
    ),
    "real125": dict(capno=runs("real3_ts1.25", "capno")),
    "real16": dict(
        bidmc=cv("cv_bidmc_real3_ts16", "bidmc"), capno=runs("real3_ts1.6", "capno"), mimic=runs("real3_ts1.6", "mimic")
    ),
    "real20": dict(capno=runs("real3_ts2.0", "capno")),
    "real25": dict(capno=runs("real3_ts2.5", "capno")),
    "rev": dict(
        bidmc=runs("rev_real3", "bidmc"), capno=cv("cv_capno_real3", "capno"), mimic=runs("rev_real3", "mimic")
    ),
    "revce": dict(bidmc=runs("rev_m2", "bidmc"), capno=cv("cv_capno_m2", "capno")),
    "narrow": dict(
        bidmc=runs("S_narrow_3ch", "bidmc"), capno=runs("S_narrow_3ch", "capno"), mimic=runs("S_narrow_3ch", "mimic")
    ),
    "sine": dict(
        bidmc=runs("S_sine_3ch", "bidmc"), capno=runs("S_sine_3ch", "capno"), mimic=runs("S_sine_3ch", "mimic")
    ),
    "wide": dict(
        bidmc=runs("S_full_3ch", "bidmc"), capno=runs("S_full_3ch", "capno"), mimic=runs("S_full_3ch", "mimic")
    ),
    "mix": dict(bidmc=cv("cv_mix_3ch", "bidmc"), capno=runs("mix_3ch", "capno"), mimic=runs("mix_3ch", "mimic")),
    "4ch": dict(bidmc=runs("S_full_4ch", "bidmc"), capno=runs("S_full_4ch", "capno")),
    "ppg": dict(bidmc=runs("S_full_ppg", "bidmc"), capno=runs("S_full_ppg", "capno")),
    "simce": dict(bidmc=runs("S_full_m2", "bidmc"), capno=runs("S_full_m2", "capno")),
    "ce16": dict(capno=runs("m2_ts1.6", "capno")),
}
mpe = lambda tag, ds: np.median(
    [
        np.nanmean(np.abs(np.asarray(e) - q["ref"]))
        for e, q in zip(pickle.load(open(f"{RUN}/{tag}.pkl", "rb"))["est"][ds], D[ds])
    ]
)  # median of the patient errors
v_ = [mpe(f"rev_m2_s{s}", "bidmc") for s in range(3) if os.path.exists(f"{RUN}/rev_m2_s{s}.pkl")]
N["rev_ce_lo"], N["rev_ce_hi"] = f2(min(v_)), f2(max(v_))
p_ = RUN + "/m3_sim_full.pkl"  # RRWaveNet trained on simulated PPG (one run, 300 simulated recordings)
if os.path.exists(p_):
    q_ = pickle.load(open(p_, "rb"))
    for d, a in (("bidmc", "b"), ("capno", "c")):
        e_ = np.concatenate(q_[d])
        N[a + "_simrw"] = f2(np.nanmean(np.abs(e_ - REF[d])))
        N[a + "_simrw_sl"] = f2(slope(d, [e_]))


def dbl_share(pat, n=5):
    o = []
    for s in range(n):
        q = f"{RUN}/{pat}_s{s}.pkl"
        if os.path.exists(q):
            e = np.concatenate(pickle.load(open(q, "rb"))["est"]["capno"])
            m = REF["capno"] <= 12.5
            o.append(np.mean(np.abs(e[m] / REF["capno"][m] / 2 - 1) <= 0.05))
    return f0(100 * np.mean(o)) if o else "??"


for k, pat in (
    ("real", "real3_ts1.0"),
    ("real16", "real3_ts1.6"),
    ("real25", "real3_ts2.5"),
    ("narrow", "S_narrow_3ch"),
    ("sine", "S_sine_3ch"),
    ("simce", "S_full_m2"),
):
    N["dbl_" + k] = dbl_share(pat)
from scipy.stats import spearmanr

for ds, a in (
    ("bidmc", "b"),
    ("capno", "c"),
    ("mimic", "m"),
    ("wesad", "w"),
):  # does low confidence go with large errors?
    for k, n in (("SimResp", "sim"), ("CorrEncoder CV" if ds == "bidmc" else "CorrEncoder", "ce")):
        e = np.abs(cat(k, ds) - REF[ds])
        c = cat(k, ds, "conf")
        o = np.isfinite(e) & np.isfinite(c)
        N[f"{a}_rank_{n}"] = f2(-spearmanr(c[o], e[o])[0])
r_ = REF["bidmc"][np.isfinite(REF["bidmc"])]
N["b_const_capno"] = f2(np.abs(r_ - np.nanmedian(REF["capno"])).mean())
json.dump(
    {k: {d: [float(a) for a in v] for d, v in q.items()} for k, q in POP.items()},
    open(OUT + "/populations.json", "w"),
    indent=1,
)
for k, q in POP.items():
    for d, v in q.items():
        if v:
            N[f"{d[0]}_{k}"] = f2(np.mean(v))
            N[f"{d[0]}_{k}_sd"] = f2(np.std(v, ddof=1)) if len(v) > 1 else "--"
# ---------------------------------------------------------------- MIMIC PERform: errors by breathing rate, isolated recordings
r = REF["mimic"]
N["m_npat"], N["m_nrec"] = str(len(set(IDS["mimic"]))), str(len(D["mimic"]))
sq = cat("SimResp", "mimic", "conf")
lo_, hi_ = r <= 12.5, r > 25
mi_ = ~lo_ & ~hi_
for a, m in (("slow", lo_), ("mid", mi_), ("fast", hi_)):
    N["m_n_" + a], N["m_pat_" + a], N["m_share_" + a] = (
        str(int(m.sum())),
        str(len(set(IDS["mimic"][m]))),
        f0(100 * m.mean()),
    )
    for k in ("ce", "rw", "sim", "simt", "const", "mod"):
        N[f"m_{k}_{a}"] = f2(np.nanmean(np.abs(EST["mimic"][k][0] - r)[m]))
e = EST["mimic"]["ce"][0]
N["m_ce_slow_dbl"] = f0(100 * np.mean(np.abs(e[lo_] / r[lo_] / 2 - 1) <= 0.05))
e = EST["mimic"]["sim"][0]
N["m_sim_slow_dbl"] = f0(100 * np.mean(np.abs(e[lo_] / r[lo_] / 2 - 1) <= 0.05))
bad = np.abs(e - r) > 4
N["m_sim_low"] = f0(100 * np.mean((e - r)[bad] < 0))
N["m_sim_bad"] = f0(100 * bad.mean())
e = EST["mimic"]["sim"][0]
bad_ = (np.abs(e - r) > 4) & (e < r)
N["m_sim_lowmed"], N["m_sim_lowref"] = f1(np.median(e[bad_])), f1(np.median(r[bad_]))
N["m_ce_t"] = f2(np.nanmean(np.abs(EST["mimic"]["ce"][0] - r)[sq >= THR]))
N["m_ce_at_t"] = f2(half("mimic", EST["mimic"]["ce"], [cat("CorrEncoder", "mimic", "conf")], TAB["mimic"]["simt"][3]))
r1 = np.array([q["ref"][0] for q in pickle.load(open(os.path.join(CACHE, "mimic_a.pkl"), "rb"))])
o_ = np.argsort(-cat("CorrEncoder", "mimic", "conf"), kind="stable")[: int(np.sum(sq >= THR))]
top_ = np.zeros(len(r), bool)
top_[o_] = True
e = EST["mimic"]["ce"][0]  # the CorrEncoder on as many windows as SimResp answers, its own most confident ones
for a_, m_ in (("slow", lo_), ("mid", mi_), ("fast", r > 25)):
    N[f"m_ce_{a_}_t"] = f2(np.abs(e - r)[m_ & top_].mean())
N["m_ce_slow_dbl_t"] = f0(100 * np.mean(np.abs(e[lo_ & top_] / r[lo_ & top_] / 2 - 1) <= 0.05))
N["m_ce_in2_t"] = f0(100 * np.mean(np.abs(e - r)[top_] <= 2))
N["m_sim_in2_t"] = f0(100 * np.mean(np.abs(EST["mimic"]["sim"][0] - r)[sq >= THR] <= 2))
N["m1_sim"], N["m1_ce"] = (
    f2(np.mean(np.abs(np.concatenate([x["est"] for x in M1[k]]) - r1))) for k in ("SimResp", "CorrEncoder")
)
N["p_m_ce"] = ptxt(P["mimic"]["ce"])
N["p_m_const"] = ptxt(P["mimic"]["const"])
s_, c_ = per("mimic", EST["mimic"]["sim"], lo_), per("mimic", EST["mimic"]["ce"], lo_)
o_ = s_.notna() & c_.notna()
N["p_m_slow"] = ptxt(wilcoxon(s_[o_], c_[o_]).pvalue)
s_, c_ = per("mimic", EST["mimic"]["sim"], mi_), per("mimic", EST["mimic"]["ce"], mi_)
o_ = s_.notna() & c_.notna()
N["p_m_mid"] = ptxt(wilcoxon(s_[o_], c_[o_]).pvalue)
MN = pickle.load(open(os.path.join(CACHE, "mimic_n.pkl"), "rb"))
RN = pickle.load(open(OUT + "/mimic_n_windows.pkl", "rb"))
rn = np.concatenate([q["ref"] for q in MN])
N["nn_share"], N["nn_med"], N["nn_sim"] = (
    f0(100 * np.isfinite(rn).mean()),
    f0(np.nanmedian(rn)),
    f0(np.nanmean(np.abs(np.concatenate([x["est"] for x in RN["SimResp"]]) - rn))),
)
# ---------------------------------------------------------------- stress
SP = (
    [OUT + "/stress_SimResp.csv"]
    if os.path.exists(OUT + "/stress_SimResp.csv")
    else sorted(glob.glob(OUT + "/stress_S_full_3ch_s*.csv"))
)
T = [pd.read_csv(p).set_index("features") for p in SP]
Q = [pd.read_csv(p.replace("/stress_S", "/stress_per_subject_S")) for p in SP]
if T:
    acc = lambda k: np.mean([t.acc[k] for t in T if k in t.index]) * 100
    au = lambda k: np.mean([t.auc[k] for t in T if k in t.index])
    fq = lambda k: np.mean([t.f1[k] for t in T if k in t.index]) * 100
    ps = lambda k: np.mean([c[k] for c in Q if k in c], 0)
    N["s_prv"], N["s_belt"], N["s_beltonly"], N["s_sim"], N["s_simonly"] = map(
        f1,
        map(
            acc,
            ("PRV", "PRV + belt breathing", "belt breathing only", "PRV + SimResp breathing", "SimResp breathing only"),
        ),
    )
    pv = lambda k: wilcoxon(ps(k), ps("PRV")).pvalue
    N["p_belt"], N["p_sim"] = f"{pv('PRV + belt breathing'):.3f}", f2(pv("PRV + SimResp breathing"))
    rows = [
        ("PRV", "PRV"),
        ("PRV + CorrEncoder breathing", "PRV + CorrEncoder breathing"),
        ("PRV + SimResp breathing", "PRV + SimResp breathing"),
        ("PRV + chest-belt breathing", "PRV + belt breathing"),
        ("SimResp breathing only", "SimResp breathing only"),
        ("Chest-belt breathing only", "belt breathing only"),
    ]
    s = (
        "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}l r r r r@{}}\n\\toprule\nFeatures & Acc. (\\%) & F1 (\\%) & AUC & $p$ \\\\\n\\midrule\n"
        + "".join(
            f"{a} & {acc(b):.1f} & {fq(b):.1f} & {au(b):.2f} & {'--' if b == 'PRV' else f'{pv(b):.3f}' if pv(b) < .1 else f'{pv(b):.2f}'} \\\\\n"
            for a, b in rows
        )
        + "\\bottomrule\n\\end{tabular}\n\\begin{tablenotes}\\footnotesize\n\\item F1: mean over the two classes. $p$: Wilcoxon test of the accuracies of the 15 participants against PRV, not corrected.\n\\end{tablenotes}\n"
    )
    open(TEX + "/table_stress.tex", "w").write(s)
    F = pd.read_csv(OUT + "/wesad_features_" + os.path.basename(SP[0])[7:-4] + ".csv")
    L = F[F.label.isin([1, 2, 3])]
    y = (L.label == 2).astype(int)
    from sklearn.metrics import roc_auc_score

    def sa(c):
        v = L[c]
        o = v.notna()
        a = roc_auc_score(y[o], v[o])
        return max(a, 1 - a)

    N["auc_rate"], N["auc_sd"] = f2(sa("belt_rate")), f2(sa("belt_interval_sd"))
    rr = []
    for p in SP:
        z = pd.read_csv(OUT + "/wesad_features_" + os.path.basename(p)[7:-4] + ".csv")
        z = z[z.label.isin([1, 2, 3])]
        o = z.s_interval_sd.notna() & z.belt_interval_sd.notna()
        rr.append(np.corrcoef(z.s_interval_sd[o], z.belt_interval_sd[o])[0, 1])
    N["r_sd"] = f2(np.mean(rr)).replace("-", "$-$")
    N["auc_sd_sim"] = f2(sa("s_interval_sd"))
rngs = lambda ds: (lambda v: f"{min(v):.2f}--{max(v):.2f}")(
    [np.nanmean(np.abs(e - REF[ds])) for e in EST[ds]["single"]]
)
N["b_single_rng"], N["c_single_rng"] = rngs("bidmc"), rngs("capno")
N["thr_mae"], N["thr_cov"], N["thr_prev"] = (
    f2(TS[f"{THR:.1f}"][1]),
    f0(100 * TS[f"{THR:.1f}"][0]),
    f2(TS[f"{THR - .1:.1f}"][1]),
)
# ---------------------------------------------------------------- main table
rows = [
    ("h", "No training"),
    ("Smart Fusion", "sf"),
    ("a", "sf"),
    ("Modulation median", "mod"),
    ("h", "Trained on BIDMC"),
    ("Constant, 18~\\bpm{}", "const"),
    ("CorrEncoder", "ce"),
    ("RRWaveNet", "rw"),
    ("Compact network", "real"),
    ("h", "Trained on simulated PPG"),
    ("SimResp, all windows", "sim"),
    ("SimResp, $q \\geq$ " + f1(THR), "simt"),
    ("a", "simt"),
]


def cell(ds, k):
    if k == "rw" and ds == "bidmc":
        return r"\emph{1.62}$^{\ast}$ & --"
    m, lo, hi, c, s = TAB[ds][k]
    t = f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
    t = r"\emph{" + t + "}" if ds == "bidmc" and k in ("const", "ce", "real") else t
    return f"{t} & {'0' if k == 'const' else f'{s:.2f}'.replace('-', '$-$')}"


DS4 = ("bidmc", "capno", "mimic", "wesad")
s = "\\begin{tabular}{@{}l l r l r l r l r@{}}\n\\toprule\n & \\multicolumn{2}{l}{BIDMC (53)} & \\multicolumn{2}{l}{CapnoBase (42)} & \\multicolumn{2}{l}{MIMIC PERform (166)} & \\multicolumn{2}{l}{WESAD, wrist (15)} \\\\\n\\cmidrule(r){2-3}\\cmidrule(r){4-5}\\cmidrule(r){6-7}\\cmidrule{8-9}\nMethod & MAE & Slope & MAE & Slope & MAE & Slope & MAE & Slope \\\\\n\\midrule\n"
for i, (n, k) in enumerate(rows):
    if n == "h":
        s += ("\\addlinespace\n" if i else "") + "\\multicolumn{9}{@{}l}{\\emph{" + k + "}} \\\\\n"
    elif n == "a":
        s += "\\quad windows answered & " + " & ".join(f"{100 * TAB[d][k][3]:.0f}~\\% &" for d in DS4) + " \\\\\n"
    else:
        s += n + " & " + " & ".join(cell(d, k) for d in DS4) + " \\\\\n"
s += (
    "\\bottomrule\n\\end{tabular}\n\\begin{tablenotes}\\footnotesize\n\\item Italics: measured on the data set that was used for training (five-fold cross-validation over patients). $^{\\ast}$Value reported by the authors of RRWaveNet for windows of 32~s; we did not repeat its cross-validation. The five single networks of SimResp had errors of "
    + rngs("bidmc")
    + " on BIDMC, "
    + rngs("capno")
    + " on CapnoBase and "
    + rngs("mimic")
    + " on MIMIC PERform.\n\\end{tablenotes}\n"
)
open(TEX + "/table_main.tex", "w").write(s)
# ---------------------------------------------------------------- published results (values of other studies are the authors' own)
for d, a in (("bidmc", "b"), ("capno", "c")):
    for k in ("sim", "simt"):
        N[f"{a}_{k}_mp"] = f2(np.nanmedian(per(d, EST[d][k])))
s = (
    r"""\begin{tabular}{@{}l r l l@{}}
\toprule
Study & Window & BIDMC & CapnoBase \\
\midrule
\multicolumn{4}{@{}l}{\emph{Same data set, other patients}} \\
RRWaveNet \cite{Osathitporn2023} & 32~s & 1.62 & 1.86 \\
CorrEncoder \cite{Davies2023} & 30.6~s & 1.58$^{\dagger}$ & 0.50$^{\dagger}$ \\
CNN--LSTM \cite{Chin2024} & 7~s & 2.42 & -- \\
Transformer$^{\S}$ \cite{Zhao2023} & 16~s & 1.33 & 0.96 \\
Seven networks \cite{Hwang2023} & 60~s & 2.30--3.07 & -- \\
Tree-based models \cite{Aaron2026} & 32~s & 1.65--1.70 & 3.55--4.02 \\
\addlinespace
\multicolumn{4}{@{}l}{\emph{Pre-trained, then retrained on the test data set}} \\
CorrEncoder \cite{Davies2023} & 30.6~s & 1.50$^{\dagger}$ & -- \\
Late fusion \cite{Ho2026} & 9.6~s & 1.33 & 2.27 \\
\addlinespace
\multicolumn{4}{@{}l}{\emph{Unseen data set}} \\
CorrEncoder \cite{Davies2023} & 30.6~s & 3.02$^{\dagger}$ & -- \\
CNN--LSTM \cite{Chin2024} & 7~s & -- & 1.99$^{\ddagger}$ \\
Transformer$^{\S}$ \cite{Zhao2023} & 16~s & 3.98 & 3.47 \\
Seven networks \cite{Hwang2023} & 60~s & -- & 3.39--7.63$^{\P}$ \\
Tree-based model \cite{Aaron2026} & 32~s & 4.90 & 6.19 \\
"""
    + f"SimResp, all windows & 32~s & {N['b_sim']} ({N['b_sim_mp']}$^{{\\dagger}}$) & {N['c_sim']} ({N['c_sim_mp']}$^{{\\dagger}}$) \\\\\nSimResp, $q \\geq$ {N['thr']} & 32~s & {N['b_simt']} ({N['b_simt_mp']}$^{{\\dagger}}$) & {N['c_simt']} ({N['c_simt_mp']}$^{{\\dagger}}$) \\\\\n"
    + r"""\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item $^{\dagger}$Median of the mean errors of the patients; all other values are means. $^{\ddagger}$The input was an already filtered respiratory signal. $^{\S}$Input of ECG and PPG, without the ten youngest children and without rates above 30~\bpm{}. $^{\P}$Adults only.
\end{tablenotes}
"""
)
open(TEX + "/table_published.tex", "w").write(s)
TX = os.path.join(OUT, "texts.json")
N.update(json.load(open(TX)) if os.path.exists(TX) else {})
N.setdefault("ex_case", "0333")
N["n_sim"] = str(len(SIM))
json.dump(N, open(OUT + "/numbers.json", "w"), indent=1)
open(TEX + "/numbers.tex", "w").write(
    "% written by analysis/make_numbers.py - do not edit\n\\makeatletter\n\\newcommand{\\N}[1]{\\@ifundefined{N@#1}{\\textcolor{red}{??\\detokenize{#1}??}}{\\csname N@#1\\endcsname}}\n\\makeatother\n"
    + "".join("\\expandafter\\def\\csname N@%s\\endcsname{%s}\n" % (k, v) for k, v in N.items() if k != "beat_cols")
)
if __name__ == "__main__":
    for ds in TAB:
        print(ds)
        [
            print(f"   {k:6s} MAE {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] cov {v[3]:.3f} slope {v[4]:.2f}")
            for k, v in TAB[ds].items()
        ]
    print("Holm p, SimResp against", {d: {k: float(f"{v:.2g}") for k, v in q.items()} for d, q in P.items()})
    print({k: v for k, v in N.items() if not k.endswith("_sd")})
