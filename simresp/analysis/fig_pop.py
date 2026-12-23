from figstyle import *

P = json.load(open(OUT + "/populations.json"))
T = json.load(open(OUT + "/table_main.json"))
items = [
    ("real", "BIDMC", C["ce"], 0),
    ("real16", "BIDMC, time scaling", C["ce"], 1),
    ("rev", "CapnoBase", C["real"], 2),
    ("mix", "BIDMC and simulated, mixed", None, 3.0),
    ("narrow", "Simulated, rates of BIDMC", C["sim"], 4.45),
    ("sine", "Simulated, wide range, sine breaths", C["sim"], 5.45),
    ("wide", "Simulated, wide range (SimResp)", C["sim"], 6.45),
]
items = [q for q in items if P[q[0]].get("capno") or P[q[0]].get("bidmc")]
fig, ax = plt.subplots(1, 3, figsize=(W2, 58 * MM), sharey=True, gridspec_kw=dict(wspace=0.06))
own = {("real", "bidmc"), ("real16", "bidmc"), ("rev", "capno"), ("mix", "bidmc")}
for a, ds, t in zip(ax, ("bidmc", "capno", "mimic"), ("BIDMC", "CapnoBase", "MIMIC PERform")):
    for k, l, c, y in items:
        v = P[k].get(ds) or []
        if not v:
            a.text(0.12, y, "\u2013", fontsize=7, color=MUTED, va="center")
            continue
        h = (k, ds) in own
        m = np.mean(v)
        for c_, y_, g in (((c, y, 0.64),) if c else ((C["ce"], y - 0.16, 0.32), (C["sim"], y + 0.16, 0.32))):
            a.barh(
                y_,
                m,
                height=g,
                facecolor=c_ if not h else "white",
                alpha=0.85 if not h else 1,
                edgecolor=c_,
                lw=0.8,
                hatch="////" if h else None,
                zorder=2,
            )
        a.text(
            max(max(v), m) + 0.22,
            y,
            f"{m:.2f}",
            va="center",
            fontsize=7.5,
            zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8),
        )
        if len(v) > 1:
            a.scatter(v, [y] * len(v), s=9, color="white", edgecolor=INK, lw=0.6, zorder=5)
    k0 = T[ds]["const"][0]
    a.axvline(k0, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    clean(a, "x")
    a.set_xlim(0, 8.4)
    a.set_xticks([0, 2, 4, 6, 8])
    a.tick_params(axis="y", length=0)
    a.set_title(t, fontsize=8.5, pad=9)
    a.text(
        k0 + (0.10 if ds == "bidmc" else -0.10),
        -0.50,
        "always 18",
        fontsize=7,
        color=INK,
        ha="left" if ds == "bidmc" else "right",
        va="bottom",
    )
ax[0].set_yticks([i[3] for i in items], [i[1] for i in items])
ax[0].set_ylim(6.95, -0.95)
ax[0].set_ylabel("Training population")
fig.supxlabel("Mean absolute error (breaths/min)", fontsize=8.5, x=0.57, y=-0.08)
save(fig, "fig5_population")
