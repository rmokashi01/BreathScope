"""Plotly figures for the app, in one visual system: pulse in crimson, breathing in teal,
references in dark grey dashes, one fixed colour per method."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

INK = "#1D2B33"
MUTED = "#5E6B73"
RULE = "#DDE4E1"
PULSE = "#B3263A"
REF = "#4A555C"
GOOD = "#2E7D4F"
POOR = "#B3263A"
METHOD_COLOR = {"m1": "#eb6834", "m2": "#6250d6", "m3": "#008300", "m4": "#2a78d6"}   # validated: CVD + normal-vision separation, >= 3:1 contrast
METHOD_LABEL = {"m1": "M1 Smart Fusion", "m2": "M2 CorrEncoder", "m3": "M3 RRWaveNet", "m4": "M4 Rehan (proposed)"}
FONT = dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", color=INK, size=13)


def base_layout(fig: go.Figure, height: int = 320, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=56, r=16, t=64 if legend else 36, b=40), font=FONT, paper_bgcolor="white",
        plot_bgcolor="white", hovermode="x unified" if legend else "closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12)),
        showlegend=legend,
    )
    fig.update_xaxes(showgrid=True, gridcolor=RULE, zeroline=False, linecolor=RULE, ticks="outside",
                     tickcolor=RULE)
    fig.update_yaxes(showgrid=True, gridcolor=RULE, zeroline=False, linecolor=RULE)
    return fig


def _decimate(t, y, max_points=6000):
    step = max(1, int(np.ceil(len(t) / max_points)))
    return t[::step], y[::step]


def ppg_beats_quality(sh, t0: float, t1: float) -> go.Figure:
    fs = sh.fs
    a, b = int(t0 * fs), int(min(t1, sh.duration) * fs)
    t = np.arange(a, b) / fs
    y = sh.ppg_filt[a:b]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.06)
    tt, yy = _decimate(t, y)
    fig.add_trace(go.Scatter(x=tt, y=yy, mode="lines", line=dict(color=PULSE, width=1.3), name="PPG (0.5-8 Hz)"), 1, 1)
    pk = sh.beats.peaks[(sh.beats.peaks >= a) & (sh.beats.peaks < b)]
    fig.add_trace(go.Scatter(x=pk / fs, y=sh.ppg_filt[pk], mode="markers", name="detected beats",
                             marker=dict(color=INK, size=5, symbol="circle-open")), 1, 1)
    q = sh.sqi
    m = (q["t"] >= t0 - q["win_s"] / 2) & (q["t"] <= t1 + q["win_s"] / 2)
    tq, sq, okq = q["t"][m], q["sqi"][m], q["ok"][m].astype(bool)
    fig.add_trace(go.Scatter(x=tq, y=sq, mode="lines", line=dict(color=MUTED, width=1), showlegend=False,
                             hoverinfo="skip"), 2, 1)
    fig.add_trace(go.Scatter(x=tq[okq], y=sq[okq], mode="markers", name="quality passes",
                             marker=dict(color=GOOD, size=9, symbol="circle", line=dict(color="white", width=2)),
                             hovertemplate="SQI %{y:.2f}, passes<extra></extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=tq[~okq], y=sq[~okq], mode="markers", name="quality fails",
                             marker=dict(color=POOR, size=10, symbol="x-thin", line=dict(color=POOR, width=2)),
                             hovertemplate="SQI %{y:.2f}, fails<extra></extra>"), 2, 1)
    fig.add_hline(y=0.86, line=dict(color=MUTED, dash="dot", width=1), row=2, col=1)
    fig.update_yaxes(title_text="PPG", row=1, col=1)
    fig.update_yaxes(title_text="SQI", range=[0, 1.05], row=2, col=1)
    fig.update_xaxes(range=[t0, t1], row=2, col=1)
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    return base_layout(fig, 420)


def breathing_waveforms(outputs: dict, ref: np.ndarray | None, fs_ref: float | None, t0: float, t1: float,
                        ref_label: str = "reference", expert: dict | None = None) -> go.Figure:
    from .signals import bandpass, zscore
    fig = go.Figure()
    if ref is not None and fs_ref:
        a, b = int(t0 * fs_ref), int(min(t1 * fs_ref, ref.size))
        try:
            r = zscore(bandpass(ref, 0.05, 1.0, fs_ref, order=2))
        except ValueError:
            r = zscore(ref)
        t = np.arange(a, b) / fs_ref
        tt, yy = _decimate(t, r[a:b])
        fig.add_trace(go.Scatter(x=tt, y=yy, mode="lines", name=ref_label, line=dict(color=REF, width=2.4)))
    offset = 0
    for k, o in outputs.items():
        if o.waveform is None:
            continue
        a, b = int(t0 * 30), int(min(t1 * 30, o.waveform.size))
        t, yv = _decimate(np.arange(a, b) / 30.0, o.waveform[a:b])
        fig.add_trace(go.Scatter(x=t, y=yv, mode="lines", name=METHOD_LABEL[k],
                                 line=dict(color=METHOD_COLOR[k], width=2.6 if k == "m4" else 1.6)))
        offset += 1
    if expert and "insp_start_s" in expert:
        ins = expert["insp_start_s"]
        ins = ins[(ins >= t0) & (ins <= t1)]
        for x in ins:
            fig.add_vline(x=x, line=dict(color=RULE, width=1))
    fig.update_yaxes(title_text="breathing (z-score)")
    fig.update_xaxes(title_text="time (s)")
    return base_layout(fig, 380)


CONDITION_NAMES = {1: "baseline", 2: "stress (TSST)", 3: "amusement", 4: "meditation"}
CONDITION_SHADE = {1: "#EEF3F7", 2: "#F8E7EA", 3: "#F6F0E1", 4: "#E9F2EA"}


def shade_conditions(fig: go.Figure, labels: dict | None, scale: float = 1.0) -> None:
    """Background bands for the WESAD protocol conditions (x in seconds / scale)."""
    if labels is None:
        return
    y, lt = labels["y"], labels["t"]
    ch = np.flatnonzero(np.diff(y) != 0) + 1
    bounds = np.concatenate([[0], ch, [y.size]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        lab = int(y[a])
        if lab in CONDITION_NAMES and (lt[b - 1] - lt[a]) > 30:
            fig.add_vrect(x0=lt[a] / scale, x1=lt[b - 1] / scale, fillcolor=CONDITION_SHADE[lab], line_width=0,
                          layer="below", annotation_text=CONDITION_NAMES[lab], annotation_position="top left",
                          annotation_font_size=11, annotation_font_color=MUTED)


def rr_over_time(ends: np.ndarray, outputs: dict, ref_rr: np.ndarray | None, extra: dict | None = None,
                 labels: dict | None = None) -> go.Figure:
    fig = go.Figure()
    shade_conditions(fig, labels)
    if ref_rr is not None and np.isfinite(ref_rr).any():
        fig.add_trace(go.Scatter(x=ends, y=ref_rr, mode="lines", name="reference", line=dict(color=REF, width=3)))
    mode = "lines+markers" if ends.size <= 200 else "lines"      # long recordings: lines only
    for k, o in outputs.items():
        fig.add_trace(go.Scatter(x=ends, y=o.rr, mode=mode, name=METHOD_LABEL[k],
                                 line=dict(color=METHOD_COLOR[k], width=2.4 if k == "m4" else 1.4),
                                 marker=dict(size=4), connectgaps=False))
    for name, (x, y, color) in (extra or {}).items():
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=1, dash="dot")))
    fig.update_yaxes(title_text="breaths / min")
    fig.update_xaxes(title_text="end of 32 s window (s)")
    return base_layout(fig, 340)


def bland_altman(est: np.ndarray, ref: np.ndarray, color: str, title: str) -> go.Figure:
    ok = np.isfinite(est) & np.isfinite(ref)
    m = (est[ok] + ref[ok]) / 2
    d = est[ok] - ref[ok]
    fig = go.Figure(go.Scattergl(x=m, y=d, mode="markers", marker=dict(color=color, size=4, opacity=0.35),
                                 name="window", hovertemplate="mean %{x:.1f}, diff %{y:+.1f}<extra></extra>"))
    if d.size > 2:
        bias, sd = d.mean(), d.std(ddof=1)
        for y, lab in ((bias, f"bias {bias:+.2f}"), (bias + 1.96 * sd, f"+1.96 SD {bias + 1.96 * sd:+.1f}"),
                       (bias - 1.96 * sd, f"-1.96 SD {bias - 1.96 * sd:+.1f}")):
            fig.add_hline(y=y, line=dict(color=INK if lab.startswith("bias") else MUTED, dash="solid" if lab.startswith("bias") else "dash", width=1),
                          annotation_text=lab, annotation_position="right", annotation_font_size=11)
    fig.update_xaxes(title_text="mean of method and reference (breaths/min)")
    fig.update_yaxes(title_text="method - reference")
    fig.update_layout(title=dict(text=title, font=dict(size=14), x=0, xanchor="left"))
    return base_layout(fig, 340, legend=False)


def stress_timeline(t: np.ndarray, prob: np.ndarray, labels: dict | None, threshold: float = 0.5) -> go.Figure:
    fig = go.Figure()
    shade_conditions(fig, labels, scale=60.0)
    t = np.asarray(t, float)
    prob = np.asarray(prob, float)
    if t.size > 1:                                   # break the line where windows are missing
        step = np.median(np.diff(t))
        gap = np.flatnonzero(np.diff(t) > 2.5 * step)
        t = np.insert(t, gap + 1, np.nan)
        prob = np.insert(prob, gap + 1, np.nan)
    fig.add_trace(go.Scatter(x=t / 60, y=prob, mode="lines+markers", line=dict(color=PULSE, width=2),
                             marker=dict(size=4), name="stress probability", connectgaps=False))
    fig.add_hline(y=threshold, line=dict(color=MUTED, dash="dot", width=1))
    fig.update_yaxes(title_text="P(stress)", range=[0, 1])
    fig.update_xaxes(title_text="time (min)")
    return base_layout(fig, 340, legend=False)


def bars(names: list[str], values: list[float], colors: list[str], title: str, fmt: str = ".2f",
         xtitle: str = "") -> go.Figure:
    fig = go.Figure(go.Bar(y=names, x=values, orientation="h", marker_color=colors, marker_cornerradius=4,
                           text=[format(v, fmt) if np.isfinite(v) else "n/a" for v in values], textposition="outside",
                           cliponaxis=False))
    fig.update_layout(title=dict(text=title, font=dict(size=14), x=0, xanchor="left"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text=xtitle)
    return base_layout(fig, 60 + 46 * len(names), legend=False)
