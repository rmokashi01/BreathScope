"""
BreathScope - breathing and stress from a PPG pulse signal.
M.Tech dissertation demonstration, R. I. Mokashi, Government College of Engineering, Karad.

Run:  streamlit run app.py      (or double-click run_app.bat)
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from breathscope import plots
from breathscope.export import FOLDER, build_files, to_zip, write_to_disk
from breathscope.features_resp import FEATURE_INFO, respiratory_features, morlet_ridge, wavedec_db4
from breathscope.io_data import Recording, cohort, list_records, load_record, sniff_upload
from breathscope.methods import METHOD_INFO, ModelBank, analyse
from breathscope.rate import agreement, breath_phases_labels, summarise_phases
from breathscope.signals import bandpass, resample_to, zscore

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
INFO = json.load(open(os.path.join(ROOT, "project_info.json"))) if os.path.exists(
    os.path.join(ROOT, "project_info.json")) else {}

st.set_page_config(page_title="BreathScope", page_icon=os.path.join(ROOT, "assets", "icon.png"), layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1280px;}
h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.2rem;}
h2, h3 {letter-spacing: -0.01em;}
.lede {font-size: 1.15rem; line-height: 1.55; color: #33434C; max-width: 52rem;}
.small {font-size: 0.9rem; color: #5E6B73;}
.stage {border-left: 4px solid #2a78d6; padding: 0.35rem 0 0.35rem 0.9rem; margin-bottom: 0.6rem;}
.stage b {font-size: 1.02rem;}
.method-tag {display:inline-block; padding: 1px 8px; border-radius: 4px; color: white; font-size: 0.82rem;
             margin-right: 6px;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
div[data-testid="stSidebarContent"] h2 {font-size: 1.05rem; margin-top: 0.8rem;}
</style>
""", unsafe_allow_html=True)

KEYS = ["m1", "m2", "m3", "m4"]


def tag(k: str) -> str:
    return f'<span class="method-tag" style="background:{plots.METHOD_COLOR[k]}">{plots.METHOD_LABEL[k]}</span>'


@st.cache_resource
def model_bank() -> ModelBank:
    return ModelBank()


@st.cache_resource(show_spinner=False, max_entries=16)
def cached_record(source: str, rid: str) -> Recording:
    return load_record(source, rid)


@st.cache_resource(show_spinner=False, max_entries=24)
def cached_analysis(_rec: Recording, key: str, methods: tuple, variant, m4_gate: bool = True):
    return analyse(_rec.ppg, _rec.fs, methods=methods, bank=model_bank(), variant=variant, m4_gate=m4_gate)


def show_table(df: pd.DataFrame, pct=(), nd: int = 2, highlight_min=(), height=None, gradient: bool = False) -> None:
    """Numbers formatted to strings here (independent of the Styler support of the installed
    Streamlit/pandas), with optional shading of the lowest value per column."""
    disp = df.copy()
    for c in disp.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            if c in pct:
                disp[c] = df[c].map(lambda v: "-" if pd.isna(v) else f"{v:.0%}")
            elif pd.api.types.is_integer_dtype(df[c]):
                disp[c] = df[c].map(lambda v: f"{int(v):,}")
            else:
                disp[c] = df[c].map(lambda v: "-" if pd.isna(v) else f"{v:.{nd}f}")
    for c in disp.columns:
        if disp[c].dtype == object:
            disp[c] = disp[c].map(lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else v)
    kw = {"width": "stretch"}
    if height:
        kw["height"] = height
    if highlight_min or gradient:
        def css(_):
            out = pd.DataFrame("", index=df.index, columns=df.columns)
            for c in highlight_min:
                col = pd.to_numeric(df[c], errors="coerce")
                if col.notna().any():
                    out.loc[col.idxmin(), c] = "background-color: #d7e8fb"
            if gradient:
                vals = df.apply(pd.to_numeric, errors="coerce")
                lo, hi = np.nanmin(vals.values), np.nanmax(vals.values)
                for c in df.columns:
                    for i in df.index:
                        v = vals.loc[i, c]
                        if pd.notna(v) and hi > lo:
                            a = 0.08 + 0.5 * (v - lo) / (hi - lo)
                            out.loc[i, c] = f"background-color: rgba(42, 120, 214, {a:.2f})"
            return out
        st.dataframe(disp.style.apply(css, axis=None), **kw)
    else:
        st.dataframe(disp, **kw)


def results_csv(name: str) -> pd.DataFrame | None:
    p = os.path.join(RESULTS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def model_variant(rec: Recording):
    """BIDMC records are shown with the cross-validation model that never saw them."""
    if rec.source == "BIDMC":
        folds = json.load(open(os.path.join(ROOT, "models", "bidmc_folds.json")))
        return ("fold", folds[rec.rid])
    return "final"


# ============================================================================= sidebar: data + methods
st.sidebar.markdown("## BreathScope")
st.sidebar.caption("Breathing and stress from a PPG pulse signal")
page = st.sidebar.radio("Go to", ["Overview", "Method guide", "Analysis", "Compare and recommend",
                                  "Patient files", "Validation results", "About"], label_visibility="collapsed")

st.sidebar.markdown("## 1. Patient data")
src = st.sidebar.radio("Source", ["Benchmark recording", "Upload a file"], horizontal=True,
                       label_visibility="collapsed")
rec: Recording | None = None
have = [s for s in ("CapnoBase", "BIDMC", "WESAD") if list_records(s)]
if src == "Benchmark recording" and not have:
    st.sidebar.info("No benchmark recordings found in data/ (see data/README.md). Choose \"Upload a file\".")
elif src == "Benchmark recording":
    labels = {"CapnoBase": "CapnoBase - test set (42)", "BIDMC": "BIDMC - training set (53)",
              "WESAD": "WESAD - wrist, stress study (15)"}
    ds = st.sidebar.selectbox("Dataset", have, format_func=lambda s: labels[s])
    ids = list_records(ds)
    co = cohort(ds)
    fmt = (lambda r: r)
    if ds == "CapnoBase" and co is not None:
        co["case"] = co["case"].astype(str).str.zfill(4)
        d = co.set_index("case")
        fmt = (lambda r: f"{r}  ({'child' if d.loc[r, 'group'] == 'paediatric' else 'adult'}, "
                         f"{'age n/a' if pd.isna(d.loc[r, 'age']) else format(d.loc[r, 'age'], '.0f') + ' y'})"
               if r in d.index else r)
    elif ds == "WESAD" and co is not None:
        d = co.set_index("subject")
        fmt = (lambda r: f"{r}  ({d.loc[r, 'gender']}, {d.loc[r, 'age']} y)" if r in d.index else r)
    elif ds == "BIDMC" and co is not None:
        d = co.set_index("record")
        fmt = (lambda r: f"{r}  {d.loc[r, 'gender']}, {d.loc[r, 'age']:.0f} y" if r in d.index else r)
    rid = st.sidebar.selectbox("Recording", ids, format_func=fmt)
    rec = cached_record(ds, rid)
else:
    up = st.sidebar.file_uploader("PPG file (.csv, .txt, .mat, Empatica BVP.csv)", type=["csv", "txt", "mat"])
    if up is not None:
        raw = up.getvalue()
        info = sniff_upload(up.name, raw)
        if info.get("columns") is not None:
            cols = list(info["columns"].columns)
            col = st.sidebar.selectbox("PPG column", cols, index=cols.index(info["ppg_col"]) if info["ppg_col"] in cols else 0)
            fs = st.sidebar.number_input("Sampling rate (Hz)", 10.0, 2000.0, float(info["fs"] or 100.0), step=1.0)
            ppg = info["columns"][col].to_numpy(float)
        else:
            ppg, fs = info["ppg"], info["fs"]
            st.sidebar.caption(f"Read {info['kind']} file: {ppg.size} samples at {fs:g} Hz")
        if ppg.size / fs < 40:
            st.sidebar.error("The recording is shorter than 40 s. Upload at least one minute of PPG.")
        else:
            rec = Recording("Upload", os.path.splitext(up.name)[0], np.asarray(ppg, float), float(fs),
                            meta={"File": up.name, "Duration": f"{ppg.size / fs / 60:.1f} min",
                                  "Sampling rate": f"{fs:g} Hz"})
    else:
        st.sidebar.caption("Any PPG recording of one minute or more. A time column in seconds, if present, "
                           "is used to work out the sampling rate.")

st.sidebar.markdown("## 2. Methods")
st.sidebar.caption("Method 4 runs for every patient. Pick at least one published method to compare it with.")
bank = model_bank()
sel = {}
for k in ("m1", "m2", "m3"):
    ok = bank.available(k)
    sel[k] = st.sidebar.checkbox(METHOD_INFO[k]["title"].replace(" - ", ": ", 1), value=ok and k != "m3",
                                 disabled=not ok, help=None if ok else "model file not found in models/")
st.sidebar.checkbox(METHOD_INFO["m4"]["title"].replace(" - ", ": ", 1), value=True, disabled=True)
m4_gate = st.sidebar.toggle("Method 4 quality gate", value=True,
                            help="On: 32 s windows whose PPG fails the quality check get no breathing rate (validated "
                                 "setting). Off: Method 4 answers every window - useful for noisy wrist signals.")
if not any(sel.values()):
    st.sidebar.warning("Select at least one of Methods 1 to 3 for the comparison.")
methods = tuple([k for k in ("m1", "m2", "m3") if sel[k]] + ["m4"])
if sel.get("m3"):
    st.sidebar.caption("Method 3 is a large network; it adds about 10-30 s per 8 min of signal.")

run = st.sidebar.button("Run analysis", type="primary", width="stretch", disabled=rec is None)
if run and rec is not None:
    key = f"{rec.source}/{rec.rid}/" + hashlib.md5(rec.ppg.tobytes()).hexdigest()[:12] + f"/{rec.fs}"
    with st.spinner("Detecting beats, checking quality and running the selected methods..."):
        sh, outs = cached_analysis(rec, key, methods, model_variant(rec), m4_gate)
    st.session_state["result"] = {"rec": rec, "sh": sh, "outs": outs, "methods": methods, "m4_gate": m4_gate}
    st.session_state.pop("stress", None)

res = st.session_state.get("result")
if res is not None and rec is not None and (res["rec"].source, res["rec"].rid) != (rec.source, rec.rid):
    st.sidebar.info("The results shown belong to the previous recording. Press Run analysis to update them.")


def need_result() -> bool:
    if st.session_state.get("result") is None:
        st.info("Choose a recording in the sidebar and press **Run analysis**.")
        return False
    return True


def ref_rr_for(r: dict) -> np.ndarray | None:
    rec_, sh_ = r["rec"], r["sh"]
    if rec_.ref_rr_fn is not None:
        return rec_.ref_rr_fn(sh_.ends)
    if rec_.source == "WESAD" and rec_.ref_resp is not None:
        from breathscope.rate import ref_rr_from_breath_times, alternating_extrema
        x = bandpass(rec_.ref_resp, 0.05, 1.0, rec_.fs_ref, order=2)
        pk, _ = alternating_extrema(x, rec_.fs_ref)
        return ref_rr_from_breath_times(pk / rec_.fs_ref, sh_.ends)
    return None


# ============================================================================= pages
def page_overview():
    st.title("BreathScope")
    st.markdown('<p class="lede">Reads breathing from an ordinary PPG pulse signal - the signal a smartwatch or a '
                'finger clip already records - and uses the pulse and the breathing together to detect stress. '
                'Four methods run side by side on the same recording: three published ones and the method '
                'proposed in this dissertation.</p>', unsafe_allow_html=True)
    show = cached_record("CapnoBase", "0009") if "0009" in list_records("CapnoBase") else None
    if show is not None and bank.available("m4"):
        sh, outs = cached_analysis(show, "CapnoBase/0009/showcase", ("m4",), "final")
        t0, t1 = 120.0, 150.0
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.45, 0.55])
        a, b = int(t0 * sh.fs), int(t1 * sh.fs)
        fig.add_trace(go.Scatter(x=np.arange(a, b) / sh.fs, y=sh.ppg_filt[a:b], line=dict(color=plots.PULSE, width=1.4),
                                 name="PPG (input)"), 1, 1)
        r = zscore(bandpass(show.ref_resp, 0.05, 1.0, show.fs_ref, order=2))
        ra, rb = int(t0 * show.fs_ref), int(t1 * show.fs_ref)
        fig.add_trace(go.Scatter(x=np.arange(ra, rb) / show.fs_ref, y=r[ra:rb], name="capnogram (reference)",
                                 line=dict(color=plots.REF, width=2.4)), 2, 1)
        w = outs["m4"].waveform
        fig.add_trace(go.Scatter(x=np.arange(int(t0 * 30), int(t1 * 30)) / 30, y=w[int(t0 * 30):int(t1 * 30)],
                                 name="breathing from the PPG (Method 4)", line=dict(color=plots.METHOD_COLOR["m4"], width=3)), 2, 1)
        fig.update_xaxes(title_text="time (s)", row=2, col=1)
        fig.update_yaxes(showticklabels=False)
        st.plotly_chart(plots.base_layout(fig, 380), width="stretch")
        st.caption("CapnoBase case 0009, a 4-year-old breathing on his own. The model was trained only on adult "
                   "ICU patients (BIDMC) and never saw this dataset.")
    st.subheader("How it works")
    cols = st.columns(4)
    stages = [
        ("1. Patient PPG data", "A benchmark recording or your own file: .csv, .mat or a wearable's raw export. "
                                "Beats are detected and every 10 s of signal gets a quality score."),
        ("2. Method selection", "Read the method guide, tick the published methods to compare. Method 4, the "
                                "proposed one, always runs."),
        ("3. Files per patient", "Each method writes its waveform, rates, breaths, features and a figure into "
                                 "the patient's own folder, ready to inspect by eye."),
        ("4. Stress analysis", "Pulse-rate variability and the extracted breathing feed a classifier trained on "
                               "the WESAD stress study."),
    ]
    for c, (h, t) in zip(cols, stages):
        c.markdown(f'<div class="stage"><b>{h}</b><br><span class="small">{t}</span></div>', unsafe_allow_html=True)
    st.subheader("Validation in brief")
    t = cross_dataset_summary()
    if t is not None:
        st.markdown("Breathing-rate error (mean absolute error, breaths/min) on three public datasets. Learned models were "
                    "trained on BIDMC only, so CapnoBase and WESAD are unseen hospitals and devices.")
        show_table(t, pct=[c for c in t.columns if "answered" in c],
                   highlight_min=[c for c in t.columns if "answered" not in c])
        st.caption("Shaded: lowest error per dataset. No method wins everywhere, so the app recommends one per recording "
                   "(Compare and recommend). Details and stress-detection results: Validation results.")
    else:
        st.caption("Validation tables appear here once results/ is filled by the evaluation scripts.")


def page_guide():
    st.title("Method guide")
    st.markdown('<p class="lede">Read this before choosing methods. Each entry says what the method gives you, '
                'which files it writes into the patient folder, and where it comes from.</p>', unsafe_allow_html=True)
    cap = pd.DataFrame({
        "Breathing waveform": ["yes (modulations)", "yes", "no", "yes"],
        "Breathing rate": ["yes", "yes", "yes", "yes"],
        "Breath timing (Ti, Te, I:E)": ["approximate", "yes", "no", "yes"],
        "Signal-quality aware": ["rejects disagreeing windows", "no", "no", "yes (SQI gate)"],
        "Learned from data": ["no", "yes (18 k parameters)", "yes (6.9 M parameters)", "yes (22 k parameters)"],
    }, index=[plots.METHOD_LABEL[k] for k in KEYS])
    st.dataframe(cap, width="stretch")
    for k in KEYS:
        i = METHOD_INFO[k]
        with st.expander(i["title"], expanded=(k == "m4")):
            st.markdown(f"{tag(k)} <span class='small'>{i['kind']}</span>", unsafe_allow_html=True)
            st.markdown(i["idea"])
            c1, c2 = st.columns(2)
            c1.markdown("**What it gives**\n\n" + "\n".join(f"- {g}" for g in i["gives"]))
            c2.markdown("**Files it writes**\n\n" + "\n".join(f"- {g}" for g in i["files"]))
            st.markdown(f"**Strengths.** {i['strengths']}  \n**Limits.** {i['limits']}")
            st.markdown(f"<span class='small'>Reference: {i['reference']}<br>Code: {i['code']}</span>",
                        unsafe_allow_html=True)


def page_analysis():
    if not need_result():
        return
    r = st.session_state["result"]
    rec_, sh, outs = r["rec"], r["sh"], r["outs"]
    st.title(f"{rec_.source} {rec_.rid}")
    meta = " | ".join(f"{k}: {v}" for k, v in rec_.meta.items() if k != "Reference")
    st.markdown(f'<span class="small">{meta}</span>', unsafe_allow_html=True)
    if rec_.source == "BIDMC":
        st.caption("BIDMC is the training dataset. Methods 2 and 4 are shown with the cross-validation model that "
                   "did not see this record; Method 3 was trained on all BIDMC records, so its numbers here are "
                   "in-sample.")
    ref_rr = ref_rr_for(r)
    t_sig, t_br, t_feat, t_stress = st.tabs(["Signal quality", "Breathing", "Breath features", "Stress"])

    with t_sig:
        c = st.columns(4)
        hr = 60.0 / np.median(sh.beats.ibi) if sh.beats.ibi.size else np.nan
        c[0].metric("Duration", f"{sh.duration / 60:.1f} min")
        c[1].metric("Beats detected", f"{sh.beats.peaks.size}")
        c[2].metric("Median pulse rate", f"{hr:.0f} /min")
        c[3].metric("Good-quality windows", f"{np.mean(sh.sqi['ok']) * 100:.0f} %",
                    help="Share of 10 s windows whose beats pass the quality check")
        span = st.slider("Time window (s)", 0.0, max(10.0, sh.duration - 20), (0.0, min(30.0, sh.duration)),
                         step=5.0, key="sig_span")
        st.plotly_chart(plots.ppg_beats_quality(sh, *span), width="stretch")
        st.caption("Quality (SQI) = how similar each beat is to the average beat in a 10 s window (template "
                   "matching, Orphanidou et al. 2015). Green dots pass the published 0.86 threshold (dotted line); red "
                   "crosses fail it.")
        if rec_.expert.get("ppg_peaks_s") is not None:
            from breathscope.beats import match_beats
            tp, fp, fn = match_beats(sh.beats.t_peaks, rec_.expert["ppg_peaks_s"], 0.15)
            st.markdown(f"Against the experts' beat marks: sensitivity **{tp / max(1, tp + fn) * 100:.1f} %**, "
                        f"precision **{tp / max(1, tp + fp) * 100:.1f} %** ({tp} matched, {fp} extra, {fn} missed; "
                        f"150 ms tolerance).")

    with t_br:
        wave_outs = {k: o for k, o in outs.items() if o.waveform is not None}
        span = st.slider("Time window (s)", 0.0, max(10.0, sh.duration - 30), (0.0, min(60.0, sh.duration)),
                         step=5.0, key="br_span")
        st.plotly_chart(plots.breathing_waveforms(wave_outs, rec_.ref_resp, rec_.fs_ref, *span,
                                                  ref_label=f"reference: {rec_.ref_kind}" if rec_.ref_kind else "reference",
                                                  expert=rec_.expert), width="stretch")
        st.caption("All waveforms are z-scored and drawn with inspiration upwards. Method 3 gives a rate only.")
        st.plotly_chart(plots.rr_over_time(sh.ends, outs, ref_rr, labels=rec_.labels), width="stretch")
        rows = []
        for k, o in outs.items():
            row = {"method": plots.METHOD_LABEL[k], "mean rate (breaths/min)": np.nanmean(o.rr),
                   "windows answered": f"{np.mean(np.isfinite(o.rr)) * 100:.0f} %"}
            if ref_rr is not None and np.isfinite(ref_rr).any():
                a = agreement(o.rr, ref_rr)
                row.update({"MAE vs reference": a["mae"], "bias": a["bias"], "within 2 breaths/min": f"{a['within_2bpm'] * 100:.0f} %"})
            if o.morph is not None and o.morph.n_breaths:
                row.update({"breaths found": o.morph.n_breaths, "duty cycle Ti/Ttot": o.morph.duty_cycle,
                            "I:E": o.morph.ie_ratio})
            row["run time (s)"] = o.runtime_s
            rows.append(row)
        if rec_.expert.get("insp_start_s") is not None:
            _, ti, te = breath_phases_labels(rec_.expert["insp_start_s"], rec_.expert["exp_start_s"])
            mx = summarise_phases(ti, te)
            rows.append({"method": "expert marks (capnogram)", "breaths found": mx.n_breaths,
                         "duty cycle Ti/Ttot": mx.duty_cycle, "I:E": mx.ie_ratio,
                         "mean rate (breaths/min)": np.nanmean(ref_rr) if ref_rr is not None else np.nan})
        show_table(pd.DataFrame(rows).set_index("method"))

    with t_feat:
        st.markdown("Multi-domain breathing features from the pipeline of Wagh, Bethencourt Estrella, "
                    "Rodriguez Exposito and Mokashi (BIDMC paper), computed on each reconstructed waveform"
                    + (" and on the reference." if rec_.ref_resp is not None else "."))
        feats = {plots.METHOD_LABEL[k]: o.features for k, o in outs.items() if o.features}
        if rec_.ref_resp is not None:
            feats["reference"] = respiratory_features(rec_.ref_resp, rec_.fs_ref)
        if feats:
            df = pd.DataFrame(feats)
            df.index = [f"{FEATURE_INFO[i][0]} ({FEATURE_INFO[i][1]})" for i in df.index]
            disp = df.apply(lambda row: row.map(lambda v: "-" if pd.isna(v) else
                                                (f"{v:.0f}" if float(v).is_integer() and abs(v) >= 1 else f"{v:.3g}")), axis=1)
            st.dataframe(disp, width="stretch", height=600)
            k = st.selectbox("Look inside one waveform", [kk for kk in outs if outs[kk].waveform is not None],
                             format_func=lambda kk: plots.METHOD_LABEL[kk])
            w = outs[k].waveform
            import plotly.graph_objects as go
            c1, c2 = st.columns(2)
            x4 = resample_to(w, 30.0, 4.0)
            ridge, freqs, power = morlet_ridge(x4, 4.0, 4 / 60, 1.0, n_freq=48)
            n = min(x4.size, int(240 * 4))
            pw = power[:, :n] / (power[:, :n].max(axis=0, keepdims=True) + 1e-12)     # each instant scaled to its peak
            fig = go.Figure(go.Heatmap(x=np.arange(n) / 4.0, y=freqs * 60, z=pw, zmin=0, zmax=1,
                                       colorscale=[[0, "#FFFFFF"], [0.5, "#86b6ef"], [1, "#104281"]], showscale=False,
                                       hovertemplate="%{x:.0f} s, %{y:.1f} breaths/min<extra></extra>"))
            fig.update_yaxes(title_text="breaths/min")
            fig.update_xaxes(title_text="time (s), first 4 minutes")
            fig.update_layout(title=dict(text="Wavelet (Morlet) scalogram", font=dict(size=14), x=0))
            c1.plotly_chart(plots.base_layout(fig, 330, legend=False), width="stretch")
            e = [np.sum(cc ** 2) for cc in wavedec_db4(w - w.mean(), 4)]
            e = np.asarray(e) / np.sum(e)
            c2.plotly_chart(plots.bars(["A4", "D4", "D3", "D2", "D1"], (e * 100).tolist(),
                                       [plots.METHOD_COLOR[k]] * 5, "db4 wavelet energy (% of total)", ".1f"),
                            width="stretch")

    with t_stress:
        stress_tab(r)


@st.cache_resource(show_spinner=False)
def stress_models():
    """Fits the stress classifiers from the saved WESAD feature table (a few seconds)."""
    df = results_csv("wesad_stress_features.csv")
    if df is None:
        return None
    from breathscope.stress import make_classifier, columns_for
    df = df[df.label.isin([1, 2, 3])]
    y = (df.label == 2).astype(int).to_numpy()
    sets = {"ppg": columns_for(df, ["prv_", "m4_"]),
            "multimodal": columns_for(df, ["prv_", "m4_", "eda_", "temp_", "acc_"])}
    out = {}
    for name, cols in sets.items():
        clf = make_classifier("rf")
        clf.fit(df[cols].to_numpy(float), y)
        out[name] = (clf, cols)
    return out


def stress_tab(r: dict):
    rec_, sh, outs = r["rec"], r["sh"], r["outs"]
    if sh.duration < 60:
        st.info("Stress analysis needs at least one minute of signal.")
        return
    from breathscope.stress import feature_table, WIN_S
    if rec_.source == "WESAD":
        loso = results_csv("wesad_stress_loso_predictions.csv")
        if loso is not None:
            sub = loso[loso.subject == rec_.rid]
            st.markdown("These probabilities come from the leave-one-subject-out model that was trained on the "
                        "other 14 WESAD participants and never saw this person.")
            prefer = ["PRV + breathing (M4 proposed)", "PRV only", "PRV + M4 breathing + EDA + TEMP + ACC"]
            options = [f for f in prefer if f in set(sub.feature_set)] + \
                      sorted(f for f in sub.feature_set.unique() if f not in prefer)
            choice = st.selectbox("Features the classifier uses", options)
            s = sub[sub.feature_set == choice]
            fig = plots.stress_timeline(((s.t0 + s.t1) / 2).to_numpy(), s.p_stress.to_numpy(), rec_.labels)
            st.plotly_chart(fig, width="stretch")
            lab = s[s.label.isin([1, 2, 3])]
            acc = np.mean((lab.p_stress >= 0.5) == (lab.label == 2))
            st.markdown(f"Windows correctly called stress or non-stress for this person: **{acc * 100:.0f} %** "
                        f"({len(lab)} windows of {WIN_S:.0f} s).")
            return
    models = stress_models()
    if models is None:
        st.info("The stress classifier is not trained yet: run scripts/train_stress.py on the WESAD data first.")
        return
    extra = rec_.extra if rec_.extra else None
    feats = feature_table(sh, outs, resp_keys=("m4",), extra=extra)
    name = "multimodal" if extra and all(k in extra for k in ("eda", "temp", "acc")) else "ppg"
    clf, cols = models[name]
    X = feats.reindex(columns=cols).to_numpy(float)
    p = clf.predict_proba(X)[:, 1]
    st.session_state["stress"] = pd.DataFrame({"window_start_s": feats.t0, "window_end_s": feats.t1, "p_stress": p,
                                               "ppg_quality_ok": feats.ppg_quality_ok})
    st.plotly_chart(plots.stress_timeline(((feats.t0 + feats.t1) / 2).to_numpy(), p, rec_.labels),
                    width="stretch")
    st.markdown(f"Classifier: random forest on **{'PPG + EDA + temperature + motion' if name == 'multimodal' else 'PPG only (pulse-rate variability + Method 4 breathing)'}**, "
                f"trained on all 15 WESAD participants. Mean probability of stress over the recording: "
                f"**{np.mean(p):.2f}**.")
    if rec_.source in ("CapnoBase", "BIDMC"):
        st.warning("This recording comes from a hospital patient (anaesthesia or intensive care). The stress model was "
                   "trained on awake, healthy adults in a laboratory study, so its output here is outside the conditions "
                   "it was validated for and should not be interpreted.")
    st.caption("A research prototype trained on one laboratory study (WESAD, Trier Social Stress Test). "
               "It is not a medical device and its output is not a diagnosis.")


def page_compare():
    if not need_result():
        return
    r = st.session_state["result"]
    rec_, sh, outs = r["rec"], r["sh"], r["outs"]
    st.title("Compare and recommend")
    ref_rr = ref_rr_for(r)
    keys = list(outs)
    st.markdown("**Agreement between methods on this recording** (mean absolute difference of the breathing "
                "rate, breaths/min, over windows where both answered)")
    M = pd.DataFrame(index=[plots.METHOD_LABEL[k] for k in keys], columns=[plots.METHOD_LABEL[k] for k in keys], dtype=float)
    for a in keys:
        for b in keys:
            x, y = outs[a].rr, outs[b].rr
            ok = np.isfinite(x) & np.isfinite(y)
            M.loc[plots.METHOD_LABEL[a], plots.METHOD_LABEL[b]] = np.abs(x[ok] - y[ok]).mean() if ok.any() else np.nan
    show_table(M, gradient=True)
    q = float(np.mean(sh.sqi["ok"]))
    rr_est = np.nanmedian(outs["m4"].rr) if "m4" in outs else np.nan
    st.subheader("Recommendation for this recording")
    rec_tab = results_csv("recommender_table.csv")
    quality = "good" if q >= 0.5 else "poor"
    band = "fast (>= 20 breaths/min)" if np.isfinite(rr_est) and rr_est >= 20 else "normal (< 20 breaths/min)"
    st.markdown(f"Signal quality: **{quality}** ({q * 100:.0f} % of 10 s windows acceptable). "
                f"Estimated breathing: **{band}**.")
    if rec_tab is not None:
        cand = rec_tab[(rec_tab.quality == quality) & (rec_tab.rate_band == band.split(" ")[0])]
        label = dict(plots.METHOD_LABEL, m4open="M4 Rehan (proposed), quality gate off")
        cand = cand[cand.method.isin(list(KEYS) + ["m4open"])].sort_values("score")
        if len(cand):
            best = cand.iloc[0]
            st.success(f"Recommended: **{label[best.method]}**. In validation recordings with the same "
                       f"quality and breathing speed it had a mean absolute error of {best.mae:.2f} breaths/min "
                       f"and answered {best.coverage * 100:.0f} % of windows.")
            if best.method not in keys and best.method != "m4open":
                st.caption("That method was not selected for this run; tick it in the sidebar and run the analysis again "
                           "to see its output.")
            if best.method == "m4open" and r.get("m4_gate", True):
                st.caption("Switch the Method 4 quality gate off in the sidebar and run the analysis again to use it.")
            show = cand.copy()
            show["method"] = show.method.map(label)
            show_table(show[["method", "mae", "coverage", "n_windows", "score"]].set_index("method")
                       .rename(columns={"mae": "MAE", "coverage": "windows answered", "n_windows": "validation windows"}),
                       pct=["windows answered"])
            st.caption("Score = mean absolute error + 2 x share of windows left unanswered, taken from the "
                       "validation tables (results/recommender_table.csv). The table is built from data, so the "
                       "recommendation changes if the validation results change.")
    if ref_rr is not None and np.isfinite(ref_rr).any():
        rows = []
        for k, o in outs.items():
            a = agreement(o.rr, ref_rr)
            rows.append({"method": plots.METHOD_LABEL.get(k, "M4 Rehan (proposed), quality gate off"), "MAE": a["mae"], "RMSE": a["rmse"], "bias": a["bias"],
                         "windows answered": a["coverage"]})
        st.markdown("**Against this recording's reference** (only possible on benchmark data)")
        show_table(pd.DataFrame(rows).set_index("method"), pct=["windows answered"])


def page_files():
    if not need_result():
        return
    r = st.session_state["result"]
    rec_, sh, outs = r["rec"], r["sh"], r["outs"]
    st.title("Patient files")
    st.markdown('<p class="lede">Everything the selected methods produced for this patient, organised so it can be '
                'opened and checked by eye: one folder per patient, one sub-folder per method.</p>',
                unsafe_allow_html=True)
    ref_rr = ref_rr_for(r)
    comp = pd.DataFrame([{"method": FOLDER[k], "mean_rr_bpm": np.nanmean(o.rr), "coverage": np.mean(np.isfinite(o.rr)),
                          **({"mae_vs_reference": agreement(o.rr, ref_rr)["mae"]} if ref_rr is not None else {}),
                          "runtime_s": o.runtime_s} for k, o in outs.items()])
    with st.spinner("Writing files..."):
        files = build_files(rec_, sh, outs, ref_rr, st.session_state.get("stress"), comp)
    tree = {}
    for p in files:
        parts = p.split("/")
        tree.setdefault("/".join(parts[:-1]), []).append(parts[-1])
    lines = []
    for folder in sorted(tree):
        lines.append(folder + "/")
        lines += [f"    {f}  ({len(files[folder + '/' + f]) / 1024:.0f} kB)" for f in sorted(tree[folder])]
    st.code("\n".join(lines), language=None)
    c1, c2 = st.columns(2)
    c1.download_button("Download as .zip", to_zip(files), file_name=f"BreathScope_{rec_.source}_{rec_.rid}.zip",
                       mime="application/zip", type="primary", width="stretch")
    if c2.button("Save into the project's outputs folder", width="stretch"):
        where = write_to_disk(files, os.path.join(ROOT, "outputs"))
        c2.success(f"Saved to {where}")
    k = st.selectbox("Preview a method's figure", list(outs), format_func=lambda kk: plots.METHOD_LABEL[kk])
    st.image(files[f"{rec_.source}/{rec_.rid}/{FOLDER[k]}/plot.png"], width="stretch")


def cross_dataset_summary() -> pd.DataFrame | None:
    """One row per method, breathing-rate MAE (and share of windows answered) on every dataset."""
    cap, bid, wes = results_csv("capnobase_rate.csv"), results_csv("bidmc_cv_rate.csv"), results_csv("wesad_resp_rate.csv")
    if cap is None and bid is None and wes is None:
        return None
    rows = []
    for k, cap_name, bid_name, wes_name in (("m1", "M1 Smart Fusion", "M1 Smart Fusion", "M1 Smart Fusion"),
                                            ("m2", "M2 CorrEncoder", "M2 CorrEncoder", "M2 CorrEncoder"),
                                            ("m3", "M3 RRWaveNet", None, "M3 RRWaveNet"),
                                            ("m4", "M4 proposed", "M4 proposed (fused)", "M4 proposed"),
                                            ("m4open", "M4 DL only", "M4 DL (spectral)", "M4 DL only")):
        def pick(t, name, col):
            if t is None or name is None or name not in set(t.method):
                return np.nan
            return float(t[t.method == name][col].iloc[0])
        rows.append({"method": plots.METHOD_LABEL.get(k, "M4 Rehan (proposed), quality gate off"),
                     "BIDMC, cross-validation": pick(bid, bid_name, "mae"),
                     "CapnoBase, finger PPG test": pick(cap, cap_name, "mae"),
                     "CapnoBase answered": pick(cap, cap_name, "coverage"),
                     "WESAD, wrist PPG test": pick(wes, wes_name, "MAE all"),
                     "WESAD answered": pick(wes, wes_name, "coverage all")})
    return pd.DataFrame(rows).set_index("method")


def page_validation():
    st.title("Validation results")
    st.markdown('<p class="lede">How the four methods perform on public data. Learned models were trained on BIDMC '
                'only; CapnoBase and WESAD were never used for training or tuning.</p>', unsafe_allow_html=True)
    tabs = st.tabs(["Summary", "CapnoBase (finger, 42)", "BIDMC (cross-validation, 53)", "WESAD wrist breathing (15)",
                    "Stress detection", "Method 4 ablation", "Protocol"])
    with tabs[0]:
        t = cross_dataset_summary()
        if t is None:
            st.info("Run the evaluation scripts to fill this page.")
        else:
            st.markdown("**Breathing-rate error on every dataset** (mean absolute error, breaths/min; lower is better)")
            show_table(t, pct=[c for c in t.columns if "answered" in c],
                       highlight_min=[c for c in t.columns if "answered" not in c])
            st.caption("Method 3 has no BIDMC cross-validation number because it was trained on all BIDMC records. "
                       "Method 4 is listed twice: with its validated quality gate, and with the gate switched off "
                       "(it then answers every window). The shaded cell is the lowest error in each column.")
            st.markdown(findings_text())
    with tabs[1]:
        t = results_csv("capnobase_rate.csv")
        if t is None:
            st.info("Run scripts/evaluate_capnobase.py to fill this page.")
        else:
            main_rows = ["M1 Smart Fusion", "Official Smart Fusion (Karlen)", "M2 CorrEncoder", "M3 RRWaveNet",
                         "M4 proposed", "M4 DL only", "M1 RIIV", "M1 RIAV", "M1 RIFV", "M1 fusion (mean)", "Official fusion (Karlen)"]
            show = t[t.method.isin(main_rows)].set_index("method").loc[[m for m in main_rows if m in set(t.method)]]
            show = show[["mae", "rmse", "bias", "loa_low", "loa_high", "coverage", "within_2bpm", "subject_mae_mean",
                         "worst_subject_mae"]]
            show.columns = ["MAE", "RMSE", "bias", "LoA low", "LoA high", "windows answered", "within 2 bpm",
                            "per-patient MAE", "worst patient MAE"]
            show_table(show, pct=["windows answered", "within 2 bpm"])
            st.caption("Breathing rate in 32 s windows every 3 s (6,300 windows), breaths/min. LoA = Bland-Altman 95 % limits "
                       "of agreement. 'Official' rows are the Smart Fusion outputs published with CapnoBase by Karlen et al., "
                       "scored against the same reference.")
            W = results_csv("capnobase_windows.csv")
            if W is not None:
                pick = st.selectbox("Bland-Altman plot", ["M4 proposed", "M1 Smart Fusion", "M2 CorrEncoder",
                                                         "M3 RRWaveNet", "Official Smart Fusion (Karlen)"])
                kk = {"M4 proposed": "m4", "M1 Smart Fusion": "m1", "M2 CorrEncoder": "m2", "M3 RRWaveNet": "m3"}.get(pick, "m1")
                st.plotly_chart(plots.bland_altman(W[pick].to_numpy(), W["ref"].to_numpy(), plots.METHOD_COLOR[kk], pick),
                                width="stretch")
            s = results_csv("capnobase_rate_subgroups.csv")
            if s is not None:
                keep = ["M1 Smart Fusion", "M2 CorrEncoder", "M3 RRWaveNet", "M4 proposed"]
                p = s[s.method.isin(keep)].pivot_table(index="subgroup", columns="method", values="mae")
                st.markdown("**Mean absolute error by subgroup** (breaths/min)")
                show_table(p[[c for c in keep if c in p.columns]])
            fig_path = os.path.join(RESULTS, "figures", "fig09_rate_prior.png")
            if os.path.exists(fig_path):
                st.markdown("**Why the learned models lose here.** Per patient, their estimates drift towards the breathing "
                            "rates of the training set (BIDMC adults, mostly 12-25 breaths/min): slow ventilator breathing "
                            "is over-estimated and infants' fast breathing under-estimated. Smart Fusion has no such prior.")
                st.image(fig_path, width="stretch")
            wv = results_csv("capnobase_waveform.csv")
            if wv is not None:
                wv = wv[~wv.method.str.startswith("ablation")].set_index("method")
                wv.columns = ["r at zero lag", "best r, lag 0-4 s"]
                st.markdown("**Waveform agreement** with the inverted capnogram (median per patient)")
                show_table(wv, nd=3)
                st.caption("The capnograph samples gas through a tube, so its trace lags the breath by about a second, and a "
                           "volume-like waveform peaks later in the cycle than the CO2 dip; the best-lag value allows for that.")
            tm = results_csv("capnobase_timing.csv")
            if tm is not None:
                tm = tm[~tm.method.str.startswith("ablation")]
                st.markdown("**Breath timing** against the experts' inspiration and expiration marks (per patient)")
                show_table(tm.set_index("method"), nd=3)
                st.caption("No method beats the best constant guess (last row): breath timing is not recoverable from these "
                           "PPG waveforms yet - the same conclusion Davies and Mandic reached for the CorrEncoder.")
    with tabs[2]:
        w = results_csv("bidmc_cv_waveform.csv")
        r_ = results_csv("bidmc_cv_rate.csv")
        if r_ is None:
            st.info("Run scripts/evaluate_bidmc_cv.py to fill this page.")
        else:
            st.markdown("**Breathing rate**, 5-fold subject-wise cross-validation (out-of-fold estimates only)")
            show_table(r_[["method", "mae", "rmse", "bias", "loa_low", "loa_high", "coverage", "subject_mae_mean"]]
                       .set_index("method"), pct=["coverage"])
            if w is not None:
                st.markdown("**Waveform agreement** with impedance pneumography (|Pearson r|, median per record)")
                show_table(w.set_index("method"), nd=3)
                st.caption("Reported as |r| because the BIDMC impedance channel has no fixed polarity: its correlation with "
                           "the PPG baseline is positive in some records and negative in others.")
            st.caption("Method 3 is absent on purpose: it was trained on all BIDMC records.")
    with tabs[3]:
        t = results_csv("wesad_resp_rate.csv")
        if t is None:
            st.info("WESAD results appear here after scripts/train_stress.py has run.")
        else:
            st.markdown("**Breathing rate from a wrist PPG** (Empatica E4, 64 Hz) against a chest belt (RespiBAN), "
                        "MAE in breaths/min by study condition")
            show_table(t.set_index("method"), pct=["coverage all"])
            st.caption("Smart Fusion locks onto slow (about 0.1 Hz, Mayer-wave) fluctuations of the wrist pulse and reports "
                       "about 6 breaths/min. Method 4 answers only the windows whose PPG passes the quality check, which on "
                       "the wrist is a minority; its network alone answers every window.")
    with tabs[4]:
        t = results_csv("wesad_stress_results.csv")
        if t is None:
            st.info("Stress results appear here after scripts/train_stress.py has run.")
        else:
            st.markdown("**Stress vs non-stress**, leave-one-subject-out over 15 participants (60 s windows)")
            norm = st.toggle("Per-subject feature normalisation (needs unlabelled data from the new person)", value=False)
            v = t[(t.subject_normalised == norm)].copy()
            v = v[["feature_set", "classifier", "accuracy", "balanced_accuracy", "f1_macro", "auc", "subject_accuracy_min"]]
            v.columns = ["features", "classifier", "accuracy", "balanced accuracy", "macro F1", "AUC", "worst person accuracy"]
            show_table(v.set_index("features"), nd=3)
            st.caption("For context: the WESAD paper (Schmidt et al., ICMI 2018, Table 4) reports 87.12 % accuracy / 84.11 % F1 "
                       "with all wrist modalities and 85.83 % / 83.08 % with the BVP signal alone (same protocol, 60 s windows).")
            fig_path = os.path.join(RESULTS, "figures", "fig08_stress_feature_sets.png")
            if os.path.exists(fig_path):
                st.image(fig_path, width="stretch")
    with tabs[5]:
        t = results_csv("capnobase_rate.csv")
        b = results_csv("bidmc_cv_waveform.csv")
        fig_path = os.path.join(RESULTS, "figures", "fig06_ablation.png")
        if os.path.exists(fig_path):
            st.image(fig_path, width="stretch")
        st.markdown(ablation_note(t, results_csv("capnobase_waveform.csv")))
    with tabs[6]:
        st.markdown(PROTOCOL)


def findings_text() -> str:
    sub = results_csv("capnobase_rate_subgroups.csv")
    cap = results_csv("capnobase_rate.csv")
    wes = results_csv("wesad_resp_rate.csv")

    def val(t, method, col, extra=None):
        if t is None:
            return float("nan")
        r = t[t.method == method]
        if extra is not None:
            r = r[r.subgroup == extra]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    fast = "rate>=20 bpm (case median)"
    return f"""
**What the numbers say**
- **No single method wins everywhere.** On clean finger PPG from anaesthetised patients (CapnoBase) the classical Smart
  Fusion is the most accurate ({val(cap, 'M1 Smart Fusion', 'mae'):.2f} breaths/min); on a wrist PPG from awake people
  (WESAD) it locks onto slow pulse fluctuations ({val(wes, 'M1 Smart Fusion', 'MAE all'):.2f}) and the learned methods are far
  better. This is why BreathScope recommends a method for each recording instead of fixing one.
- **Method 4 is the best learned method on unseen hospital data and gives the best breathing waveform.** CapnoBase:
  Method 4 {val(cap, 'M4 proposed', 'mae'):.2f}, CorrEncoder {val(cap, 'M2 CorrEncoder', 'mae'):.2f},
  RRWaveNet {val(cap, 'M3 RRWaveNet', 'mae'):.2f}. Its time-scale augmentation pays off on fast (mostly children's)
  breathing: patients at 20 breaths/min or more give {val(sub, 'M4 proposed', 'mae', fast):.2f} with Method 4 against
  {val(sub, 'M2 CorrEncoder', 'mae', fast):.2f} with the official CorrEncoder. On the wrist the learned methods are close
  (RRWaveNet {val(wes, 'M3 RRWaveNet', 'MAE all'):.2f}, Method 4 without its gate {val(wes, 'M4 DL only', 'MAE all'):.2f},
  CorrEncoder {val(wes, 'M2 CorrEncoder', 'MAE all'):.2f}), and Method 4 has the smallest bias
  ({val(wes, 'M4 DL only', 'bias all'):+.2f} against {val(wes, 'M3 RRWaveNet', 'bias all'):+.2f}).
- **Every learned model inherits the breathing rates of its training set**: slow ventilator breathing (about 9-12 per
  minute) is over-estimated by all of them. Widening the training range is the main open problem.
- **Breathing carries stress information.** Adding chest-belt breathing to pulse-rate variability raises stress-detection
  accuracy clearly; breathing derived from the wrist PPG does not yet recover most of that gain.
"""


def ablation_note(rate: pd.DataFrame | None, wave: pd.DataFrame | None) -> str:
    def mae(name):
        if rate is None or name not in set(rate.method):
            return float("nan")
        return float(rate[rate.method == name]["mae"].iloc[0])

    def wr(name):
        if wave is None or name not in set(wave.method):
            return float("nan")
        return float(wave[wave.method == name]["r_best_lag_0_4s"].iloc[0])

    a = {k: mae(k) for k in ("ablation: abl_ppg_noaug", "ablation: abl_4ch_noaug", "ablation: abl_ppg_aug",
                             "ablation: abl_4ch_aug_nosmooth", "ablation: abl_noharm", "M4 DL only", "M4 proposed",
                             "M2 CorrEncoder", "ablation: abl_m2_harm")}
    return f"""
Every variant was trained on BIDMC only and scored on CapnoBase (breathing-rate MAE, breaths/min). Read it as an analysis of
what each part does, not as a way of choosing the method: Method 4's configuration was fixed before any CapnoBase number existed.

- **Modulation channels**: {a['ablation: abl_ppg_noaug']:.2f} with the PPG alone, {a['ablation: abl_4ch_noaug']:.2f} with the
  three modulation channels added.
- **Time-scale augmentation**: {a['ablation: abl_ppg_noaug']:.2f} without, {a['ablation: abl_ppg_aug']:.2f} with (PPG input).
- **Smoothness penalty**: {a['ablation: abl_4ch_aug_nosmooth']:.2f} without, {a['M4 DL only']:.2f} with (full network).
- **Polarity harmonisation of the training reference**: it is what makes the *waveform* consistent - best-lag correlation
  with the capnogram {wr('ablation: abl_noharm'):.2f} without and {wr('M4 proposed'):.2f} with it - while the rate alone does not
  need it ({a['ablation: abl_noharm']:.2f} without, {a['M4 DL only']:.2f} with). For the official CorrEncoder:
  {a['M2 CorrEncoder']:.2f} as trained by its authors' recipe, {a['ablation: abl_m2_harm']:.2f} with harmonised targets.
- **Quality gate**: on CapnoBase's finger PPG it removes almost nothing ({a['M4 proposed']:.2f} vs {a['M4 DL only']:.2f}); on the
  wrist it makes Method 4 abstain on poor-quality windows.
"""


PROTOCOL = """
**Datasets**
- **BIDMC** PPG and Respiration Dataset (Pimentel et al., IEEE TBME 2017; PhysioNet): 53 adult ICU patients,
  8 min each, finger PPG + impedance pneumography, breaths marked by two annotators. **Training only.**
- **CapnoBase** IEEE TBME Respiratory Rate Benchmark (Karlen et al., 2013; doi:10.5683/SP2/NLB8IT): 42 patients
  (29 children, 13 adults) during anaesthesia, 8 min each, finger PPG + capnography with expert labels.
  **Test only**, as its owners intend.
- **WESAD** (Schmidt et al., ACM ICMI 2018): 15 participants, wrist PPG (Empatica E4) + chest belt, baseline /
  Trier Social Stress Test / amusement. **Test for breathing; leave-one-subject-out for stress.**

**Rules followed**
- Every method uses the same windows: 32 s, moved in 3 s steps (the grid of the official CapnoBase results).
- Nothing was tuned on a test set. Method 4's fusion rule and quality threshold were fixed on BIDMC
  cross-validation and written to models/m4_config.json before the CapnoBase run.
- All windows are scored; a sensitivity analysis without expert-marked PPG artefacts is in results/.
- Reference RR: mean of the instantaneous rates of the expert/annotator breaths inside each window.
- Methods 2 and 3 copy the architectures and training settings of the official repositories; they were
  re-trained here on BIDMC, so their numbers are not the ones printed in the original papers.
"""


def page_about():
    st.title("About this project")
    st.markdown(f"""
**{INFO.get('title', 'Deep learning-based respiration extraction from PPG for multimodal stress detection')}**

{INFO.get('student', 'Rehan I. Mokashi')}, {INFO.get('programme', 'M.Tech Computer Science and Engineering')}
{INFO.get('college', 'Government College of Engineering, Karad (Shivaji University, Kolhapur)')}
{('Guide: ' + INFO['guide']) if INFO.get('guide') else ''}

**What is new in Method 4**
- the PPG and its three respiratory modulations go into the network together (physiology-informed input);
- a correlation loss with a smoothness penalty, and time-scale augmentation that speeds up heart and breathing
  rate together, so a model trained on adults can follow children's fast breathing;
- a polarity-harmonised training reference (BIDMC's impedance channel has no fixed sign);
- a signal-quality gate: windows whose PPG fails the check are left unanswered instead of guessed;
- breath timing and the multi-domain feature set of the authors' BIDMC paper on every reconstructed waveform;
- the whole pipeline from PPG to stress probability, with files for every patient and method.

**Honest limitations**
- Every learned model here was trained on one dataset (BIDMC, adult ICU). CapnoBase and WESAD test how far that
  carries, but they are still small.
- Breath timing (duty cycle, I:E) is only weakly recoverable from a PPG by any method tested.
- The stress classifier comes from one laboratory protocol (WESAD) and is not a medical device.
""")
    st.markdown("**Software**  \nPython: NumPy, SciPy, pandas, scikit-learn, Streamlit, Plotly, Matplotlib. "
                "Training used PyTorch; the app runs the trained networks with a small NumPy engine, so PyTorch is "
                "not needed to run it.")


{"Overview": page_overview, "Method guide": page_guide, "Analysis": page_analysis,
 "Compare and recommend": page_compare, "Patient files": page_files, "Validation results": page_validation,
 "About": page_about}[page]()
