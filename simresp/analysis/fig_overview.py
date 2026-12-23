from figstyle import *
from conf import *
import simppg
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

D = build_test_cache()
BEST = json.load(open(OUT + "/best_sim.json"))["tag"] if os.path.exists(OUT + "/best_sim.json") else "S_full_3ch_s2"
fig = plt.figure(figsize=(W2, 78 * MM))
BLUE, SOFT = C["sim"], "#eef4fb"
bg = fig.add_axes([0, 0, 1, 1])
bg.axis("off")
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)


def box(x, w, t, n, c=BLUE, fc="#f7f7f7"):
    bg.add_patch(
        FancyBboxPatch(
            (x, 0.03),
            w,
            0.94,
            boxstyle="round,pad=0,rounding_size=.012",
            fc=fc,
            ec="#c9c9c9",
            lw=0.7,
            mutation_aspect=2.4,
        )
    )
    bg.text(x + 0.012, 0.905, n, fontsize=9.5, fontweight="bold", color=c, va="center")
    bg.text(x + 0.032, 0.905, t, fontsize=8.6, va="center", color=INK)


B = [
    (0.004, 0.222, "Draw a virtual patient"),
    (0.258, 0.222, "Simulate the PPG"),
    (0.512, 0.222, "Train small networks"),
    (0.766, 0.230, "Test on real people"),
]
for i, (x, w, t) in enumerate(B):
    box(x, w, t, str(i + 1), c=BLUE if i < 3 else C["sf"], fc=SOFT if i < 3 else "#fdf3e7")
for i in range(3):
    bg.add_patch(
        FancyArrowPatch(
            (B[i][0] + B[i][1] + 0.003, 0.5),
            (B[i + 1][0] - 0.003, 0.5),
            arrowstyle="-|>",
            mutation_scale=9,
            lw=1.3,
            color="#6b6b6b",
        )
    )


def small(rect):
    a = fig.add_axes(rect)
    a.patch.set_alpha(0)
    [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
    a.set_yticks([])
    a.tick_params(labelsize=6.8, pad=1.5, length=2)
    a.spines["bottom"].set_linewidth(0.5)
    return a


rng = np.random.default_rng(3)
x0, w = B[0][0] + 0.018, B[0][1] - 0.036
a = small([x0, 0.635, w, 0.17])
r = np.linspace(4, 45, 200)
a.fill_between(r, 1 / r, color=BLUE, alpha=0.3, lw=0)
a.plot(r, 1 / r, color=BLUE, lw=1.1)
a.set_xlim(0, 50)
a.set_ylim(0, 0.3)
a.set_xticks([4, 15, 30, 45])
a.text(49, 0.17, "breathing rate\n4\u201345 per min", ha="right", fontsize=7)
a = small([x0, 0.375, w, 0.13])
a.fill_between([45, 160], 1, color=BLUE, alpha=0.3, lw=0)
a.plot([45, 45, 160, 160], [0, 1, 1, 0], color=BLUE, lw=1.1)
a.set_xlim(30, 175)
a.set_ylim(0, 1.9)
a.set_xticks([45, 100, 160])
a.text(102, 1.18, "pulse rate, independent", ha="center", fontsize=7)
a = small([x0, 0.10, w, 0.13])
a.spines["bottom"].set_visible(False)
a.set_xticks([])
for k, (d, p) in enumerate(((0.45, 0), (0.33, 0.2), (0.22, 0.5))):
    q = np.linspace(0, 1, 200)
    te = (1 - d) * (1 - p)
    v = np.where(
        q < d, 0.5 * (1 - np.cos(np.pi * q / d)), np.where(q < d + te, 0.5 * (1 + np.cos(np.pi * (q - d) / te)), 0)
    )
    a.plot(k * 1.25 + q, v, color=BLUE, lw=1.2)
a.set_ylim(-0.05, 1.55)
a.text(1.75, 1.2, "breath shape", ha="center", fontsize=7)
rng = np.random.default_rng(12)
x, v, m = simppg.simulate(rng)
while not (11 < m["rr"] < 15 and 65 < m["hr"] < 85 and m["bw"] > 0.15 and m["am"] > 0.1 and m["fm"] > 0.05):
    x, v, m = simppg.simulate(rng)
ch = channels_30hz(x, 125.0)
t0, d_ = 60, 24
i30 = slice(t0 * 30, (t0 + d_) * 30)
x0, w = B[1][0] + 0.012, B[1][1] - 0.024
for k, (lab, y, c, h) in enumerate(
    (
        ("breathing (target)", resample_to(v, 125.0, 30)[i30], INK, 0.11),
        ("simulated PPG", resample_to(x, 125.0, 30)[i30], MUTED, 0.17),
        ("baseline (RIIV)", ch["riiv"][i30], BLUE, 0.095),
        ("amplitude (RIAV)", ch["riav"][i30], BLUE, 0.095),
        ("interval (RIFV)", ch["rifv"][i30], BLUE, 0.095),
    )
):
    yb = [0.715, 0.49, 0.345, 0.20, 0.055][k]
    a = small([x0, yb, w, h])
    a.spines["bottom"].set_visible(False)
    a.set_xticks([])
    a.plot(y, color=c, lw=0.9 if k else 1.2)
    a.set_xlim(0, len(y))
    bg.text(x0 + 0.002, yb + h + 0.012, lab, fontsize=6.9, color=INK, va="bottom")
x0, w = B[2][0], B[2][1]
cx = x0 + w / 2
for k, l in enumerate(("RIIV", "RIAV", "RIFV")):
    bg.add_patch(
        FancyBboxPatch(
            (x0 + 0.014, 0.665 - k * 0.075),
            0.042,
            0.055,
            boxstyle="round,pad=0,rounding_size=.006",
            fc="white",
            ec=BLUE,
            lw=0.9,
            mutation_aspect=2.4,
        )
    )
    bg.text(x0 + 0.035, 0.692 - k * 0.075, l, ha="center", va="center", fontsize=6.6)
bg.add_patch(
    Polygon(
        [(x0 + 0.072, 0.75), (x0 + 0.108, 0.67), (x0 + 0.108, 0.555), (x0 + 0.072, 0.475)],
        closed=True,
        fc=BLUE,
        alpha=0.8,
        lw=0,
    )
)
bg.add_patch(
    Polygon(
        [(x0 + 0.152, 0.75), (x0 + 0.116, 0.67), (x0 + 0.116, 0.555), (x0 + 0.152, 0.475)],
        closed=True,
        fc=BLUE,
        alpha=0.55,
        lw=0,
    )
)
bg.text(x0 + 0.112, 0.795, "encoder  decoder", ha="center", fontsize=6.9)
bg.text(x0 + 0.112, 0.425, "5 networks, 21 000 weights each", ha="center", fontsize=6.9)
from simresp import wave as sr_wave

C4 = np.stack([ch[c] for c in CHN]).astype(np.float32)
wv = sr_wave(C4)
a = small([x0 + 0.158, 0.53, 0.058, 0.17])
a.spines["bottom"].set_visible(False)
a.set_xticks([])
a.plot(wv[t0 * 30 : (t0 + 14) * 30], color=BLUE, lw=1.2)
a = small([x0 + 0.02, 0.115, w - 0.04, 0.23])
s = wv[t0 * 30 - 480 : t0 * 30 + 480]
P = np.abs(np.fft.rfft(detrend(s) * np.hanning(len(s)), 8192)) ** 2
f = np.fft.rfftfreq(8192, 1 / 30) * 60
k = (f >= 4) & (f <= 40)
fh = f[k][P[k].argmax()]
P = np.sqrt(P / P[k].max())
z = k & (np.abs(f - fh) <= 3)
a.fill_between(f[z], P[z], color=BLUE, alpha=0.45, lw=0)
a.plot(f[k], P[k], color=BLUE, lw=1.1)
a.set_xlim(4, 40)
a.set_ylim(0, 1.35)
a.set_xticks([10, 20, 30, 40])
a.text(39.5, 0.95, "rate = peak\nconfidence = shaded share", ha="right", fontsize=6.9, va="center")
a.set_xlabel("per min", fontsize=6.8, labelpad=0)
D["mimic"] = pickle.load(open(os.path.join(CACHE, "mimic_aj.pkl"), "rb"))
x0, w = B[3][0] + 0.014, B[3][1] - 0.028
for k, (ds, l1, l2) in enumerate(
    (
        ("bidmc", "BIDMC", "53 patients, intensive care"),
        ("capno", "CapnoBase", "42 patients, anaesthesia"),
        ("mimic", "MIMIC PERform", "166 patients"),
        ("wesad", "WESAD", "15 volunteers, wristband"),
    )
):
    yb = 0.722 - k * 0.198
    r = np.concatenate([q["ref"] for q in D[ds]])
    a = small([x0, yb, w, 0.085])
    b = np.arange(3, 48, 1.5)
    h = np.histogram(r[np.isfinite(r)], b)[0]
    a.stairs(h / h.max(), b, fill=True, color=C["sf"], alpha=0.35)
    a.stairs(h / h.max(), b, color=C["sf"], lw=0.9)
    a.set_xlim(3, 47)
    a.set_ylim(0, 1.05)
    a.set_xticks([10, 20, 30, 40])
    bg.text(x0, yb + 0.118, l1, fontsize=7.4, fontweight="bold", va="center")
    bg.text(x0 + w, yb + 0.118, l2, fontsize=6.7, ha="right", va="center")
    if k < 3:
        a.set_xticklabels([])
    if k == 3:
        a.set_xlabel("breathing rate (per min)", fontsize=6.8, labelpad=1)
save(fig, "fig1_overview")
