import html
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.matcher import build_matcher, parse_log_lines
from src.count_models import load_count_models, count_features, score_counts
from src.lstm_detector import (load_lstm, encode, build_windows, window_ranks,
                               block_misses, explain_block, make_index_to_text)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
TEMPLATES_PATH = DATA_DIR / "my_templates.csv"
DEMO_LOG = DATA_DIR / "demo" / "demo_hdfs.log"
DEMO_LABELS = DATA_DIR / "demo" / "demo_labels.csv"
DATASET_LABELS = DATA_DIR / "raw" / "preprocessed" / "anomaly_label.csv"

BLK_RE = re.compile(r"blk_-?\d+")
IP_RE = re.compile(r"\b(\d{1,3}\.\d{1,3})\.\d{1,3}\.\d{1,3}\b")
SEVERITY = {3: "High", 2: "Medium", 1: "Low", 0: "Clear"}

st.set_page_config(page_title="HDFS log triage", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --paper: #EEF1F4; --panel: #FFFFFF; --ink: #14213D; --muted: #56627A;
  --rule: #D6DCE4; --tile: #C9D3E0;
  --high: #B42318; --high-bg: #FCEBE9;
  --med: #9A5B00; --med-bg: #FCF1DD;
  --low: #2F6690; --low-bg: #E6EFF7;
  --clear: #6B7A8F;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
button, input, textarea, p, li, label { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1400px; }
[data-testid="stSidebar"] { background: #E2E7EE; border-right: 1px solid var(--rule); }

.app-head { display: flex; align-items: baseline; justify-content: space-between;
  border-bottom: 2px solid var(--ink); padding-bottom: .75rem; margin-bottom: 1.5rem; }
.app-head h1 { font-size: 1.9rem; font-weight: 600; letter-spacing: -.02em; margin: 0; color: var(--ink); }
.app-head p { margin: .2rem 0 0; color: var(--muted); font-size: .95rem; max-width: 62ch; }
.app-head .status { color: var(--muted); font-size: .85rem; white-space: nowrap; }

.panel { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 1.1rem 1.25rem; }
.panel h3 { font-size: 1rem; font-weight: 600; margin: 0 0 .6rem; color: var(--ink); }

.summary { display: grid; grid-template-columns: 180px 1fr; gap: 1.5rem; align-items: center; }
.summary .total { font-size: 2.6rem; font-weight: 600; line-height: 1; color: var(--ink); }
.summary .total span { display: block; font-size: .85rem; font-weight: 400; color: var(--muted); margin-top: .35rem; }
.sevbar { display: flex; height: 14px; border-radius: 7px; overflow: hidden; background: var(--rule); }
.sevbar div { height: 100%; }
.sevlegend { display: flex; flex-wrap: wrap; gap: 1.4rem; margin-top: .7rem; font-size: .9rem; color: var(--muted); }
.sevlegend b { color: var(--ink); font-weight: 600; margin-right: .25rem; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: .4rem; }
.modelcounts { margin-top: .6rem; font-size: .85rem; color: var(--muted); }

.tag { display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.tag.High { color: var(--high); background: var(--high-bg); }
.tag.Medium { color: var(--med); background: var(--med-bg); }
.tag.Low { color: var(--low); background: var(--low-bg); }
.tag.Clear { color: var(--clear); background: #EDF0F4; }

.detail-head { display: flex; align-items: center; gap: .75rem; flex-wrap: wrap; margin-bottom: .9rem; }
.blockid { font-family: 'IBM Plex Mono', monospace; font-size: 1.05rem; font-weight: 500; color: var(--ink); }
.models { display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: .9rem; }
.model { font-size: .8rem; padding: .2rem .55rem; border-radius: 6px; border: 1px solid var(--rule); color: var(--clear); }
.model.on { border-color: var(--ink); color: var(--ink); font-weight: 600; }

.reasons { margin: 0 0 1rem; padding-left: 1.1rem; color: var(--ink); }
.stMarkdown .reasons li { font-size: .92rem; margin-bottom: .3rem; }
.reasons .num { font-family: 'IBM Plex Mono', monospace; font-size: .85rem; color: var(--muted); }

.strip-wrap { margin: .4rem 0 1rem; }
.strip { display: flex; flex-wrap: wrap; gap: 3px; }
.tile { width: 18px; height: 26px; border-radius: 3px; background: var(--tile); position: relative; }
.tile.miss { background: var(--high); }
.tile.unknown { background: repeating-linear-gradient(135deg, var(--high) 0 3px, #fff 3px 6px); }
.strip-legend { display: flex; gap: 1.2rem; font-size: .8rem; color: var(--muted); margin-top: .5rem; }
.strip-legend i { display: inline-block; width: 11px; height: 15px; border-radius: 2px; vertical-align: -3px; margin-right: .35rem; }

.breaks { border-left: 3px solid var(--high); padding: .1rem 0 .1rem .9rem; margin-bottom: 1rem; }
.break { margin-bottom: .8rem; }
.break .pos { font-size: .85rem; font-weight: 600; color: var(--ink); margin-bottom: .2rem; }
.break .row { display: grid; grid-template-columns: 70px 1fr; font-size: .82rem; line-height: 1.5; }
.break .row span:first-child { color: var(--muted); }
.break .row span:last-child { font-family: 'IBM Plex Mono', monospace; color: var(--ink); }
.break .row.got span:last-child { color: var(--high); font-weight: 500; }
.breaks code, .tpl { font-family: 'IBM Plex Mono', monospace; font-size: .8rem; background: #F2F4F7;
  padding: .05rem .3rem; border-radius: 4px; color: var(--ink); }

.loglines { font-family: 'IBM Plex Mono', monospace; font-size: .76rem; line-height: 1.55; background: #F6F8FA;
  border: 1px solid var(--rule); border-radius: 8px; padding: .7rem .85rem; max-height: 260px; overflow: auto;
  white-space: pre; color: #2A3550; }

.stMarkdown .empty, .stMarkdown .empty p { color: var(--muted); font-size: .95rem; }
.empty b { color: var(--ink); }
.stMarkdown p.note, .stMarkdown span.note { font-size: .82rem; color: var(--muted); }
.stMarkdown p.decision { font-size: .88rem; font-weight: 600; margin-top: .4rem; }
.stMarkdown h3.sub { font-size: 1rem; font-weight: 600; margin: .3rem 0 .5rem; padding: 0; color: var(--ink); }
.decision.confirmed { color: var(--high); }
.decision.dismissed { color: var(--clear); }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models")
def load_resources():
    vocab = joblib.load(MODELS_DIR / "event_vocabulary.pkl")
    template_table = pd.read_csv(TEMPLATES_PATH)
    templates = dict(zip(template_table["event_id"], template_table["template"]))
    rules = build_matcher(TEMPLATES_PATH)
    count_models = load_count_models(str(MODELS_DIR))
    lstm, lstm_config = load_lstm(str(MODELS_DIR))

    labels = {}
    if DATASET_LABELS.exists():
        table = pd.read_csv(DATASET_LABELS)
        labels = dict(zip(table["BlockId"], (table["Label"] == "Anomaly").astype(int)))
    elif DEMO_LABELS.exists():
        table = pd.read_csv(DEMO_LABELS)
        labels = dict(zip(table["block_id"], table["label"]))

    return vocab, templates, rules, count_models, lstm, lstm_config, labels


@st.cache_data(show_spinner="Analysing log")
def analyse(text):
    vocab, templates, rules, count_models, lstm, cfg, labels = load_resources()
    e2i, unk, n_features = vocab["event_to_index"], vocab["unknown_index"], vocab["num_features"]

    lines = text.splitlines()
    blocks = parse_log_lines(lines, rules)
    if not blocks:
        return None, None, None

    raw_lines = {}
    for line in lines:
        for block_id in set(BLK_RE.findall(line)):
            raw_lines.setdefault(block_id, []).append(line.strip())

    ids = list(blocks)
    sequences = [blocks[b] for b in ids]

    counts = count_features(sequences, e2i, unk, n_features)
    has_unknown = counts[:, unk] > 0
    count_scores = score_counts(counts, *count_models)

    X, y, pos = build_windows(sequences, e2i, cfg["unk"], cfg["window"], cfg["pad"])
    ranks = window_ranks(lstm, X, y, cfg["unk"])
    misses = block_misses(ranks, pos, len(ids), cfg["g"])

    iso_flag = count_scores["iso_flag"] | has_unknown
    ae_flag = count_scores["ae_flag"] | has_unknown
    lstm_flag = (misses >= cfg["k"]) | has_unknown
    votes = iso_flag.astype(int) + ae_flag.astype(int) + lstm_flag.astype(int)

    results = pd.DataFrame({
        "block_id": ids,
        "events": [len(s) for s in sequences],
        "votes": votes,
        "severity": [SEVERITY[v] for v in votes],
        "iso_flag": iso_flag,
        "ae_flag": ae_flag,
        "lstm_flag": lstm_flag,
        "unknown": has_unknown,
        "misses": misses,
        "iso_score": count_scores["iso_score"],
        "ae_error": count_scores["ae_error"],
        "label": [labels.get(b) for b in ids],
    })
    return results, blocks, raw_lines


def pretty(template):
    return template.replace("<BLK>", "blk").replace("<*>", "*")


def short(text, limit=56):
    prefix, _, rest = pretty(text).partition(": ")
    if not rest:
        prefix, rest = "", prefix
    rest = rest.replace("BLOCK* NameSystem.", "").strip("* ").replace(" * ", " … ").replace(" *", " …")
    text = f"{prefix}: {rest}" if prefix else rest
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def mask(line):
    return IP_RE.sub(r"\1.x.x", line)


def summary_html(results, show_labels):
    total = len(results)
    counts = results["severity"].value_counts()
    colours = {"High": "var(--high)", "Medium": "var(--med)", "Low": "var(--low)", "Clear": "var(--tile)"}

    bar = "".join(
        f'<div style="width:{100 * counts.get(s, 0) / total:.2f}%;background:{colours[s]}"></div>'
        for s in ["High", "Medium", "Low", "Clear"]
    )
    legend = "".join(
        f'<span><i class="dot" style="background:{colours[s]}"></i><b>{counts.get(s, 0)}</b>{s}</span>'
        for s in ["High", "Medium", "Low", "Clear"]
    )
    alerts = results[results["votes"] > 0]
    model_line = (f"Flagged by Isolation Forest: {int(results['iso_flag'].sum())}, "
                  f"Autoencoder: {int(results['ae_flag'].sum())}, "
                  f"LSTM: {int(results['lstm_flag'].sum())}. "
                  f"Blocks with unknown events: {int(results['unknown'].sum())}.")

    label_line = ""
    if show_labels and results["label"].notna().any():
        known = results[results["label"].notna()]
        correct = int((alerts["label"] == 1).sum())
        missed = int(((known["label"] == 1) & (known["votes"] == 0)).sum())
        label_line = (f"<div class='modelcounts'>Against dataset labels: {correct} of {len(alerts)} alerts "
                      f"are real anomalies, {missed} anomalies were not flagged.</div>")

    return f"""
    <div class="panel summary">
      <div class="total">{total}<span>blocks analysed, {len(alerts)} alerts</span></div>
      <div>
        <div class="sevbar">{bar}</div>
        <div class="sevlegend">{legend}</div>
        <div class="modelcounts">{model_line}</div>
        {label_line}
      </div>
    </div>"""


def detail_html(row, sequence, cfg, vocab, templates, lstm):
    e2i, unk = vocab["event_to_index"], vocab["unknown_index"]
    index_to_text = make_index_to_text(e2i, unk, cfg["pad"], templates)

    chips = "".join(
        f'<span class="model {"on" if row[col] else ""}">{name}</span>'
        for name, col in [("Isolation Forest", "iso_flag"), ("Autoencoder", "ae_flag"), ("LSTM", "lstm_flag")]
    )

    reasons = []
    if row["unknown"]:
        new = sorted({e for e in sequence if e not in e2i})
        names = ", ".join(f'<span class="tpl">{html.escape(pretty(templates.get(e, f"E{e}")))}</span>'
                          if e != -1 else '<span class="tpl">unrecognised line</span>' for e in new)
        reasons.append(f"Contains an event never seen in normal logs: {names}")
    if row["iso_flag"] and not row["unknown"]:
        reasons.append(f"The mix of events is unusual "
                       f"<span class='num'>(score {row['iso_score']:.4g}, threshold {iso_threshold:.4g})</span>")
    if row["ae_flag"] and not row["unknown"]:
        reasons.append(f"The event counts do not match normal blocks "
                       f"<span class='num'>(error {row['ae_error']:.4g}, threshold {ae_threshold:.4g})</span>")
    details = explain_block(lstm, sequence, e2i, unk, cfg["pad"], cfg["window"], cfg["g"], index_to_text)
    order_breaks = [d for d in details if d["actual"] != "(unknown event)"]

    if order_breaks:
        noun = "event" if len(order_breaks) == 1 else "events"
        reasons.append(f"{len(order_breaks)} {noun} came in an order the LSTM did not expect")
    if not reasons:
        reasons.append("No model flagged this block.")
    reasons_html = "".join(f"<li>{r}</li>" for r in reasons)
    miss_positions = {d["position"] for d in details}
    seq_idx = encode(sequence, e2i, unk)

    tiles = []
    for i, (event, idx) in enumerate(zip(sequence, seq_idx)):
        kind = "unknown" if idx == unk else ("miss" if i in miss_positions else "")
        label = "unrecognised line" if event == -1 else pretty(templates.get(event, f"E{event}"))
        tiles.append(f'<div class="tile {kind}" title="Event {i + 1}: {html.escape(label)}"></div>')

    breaks = ""
    if order_breaks:
        items = "".join(
            f"<div class='break'><div class='pos'>Event {d['position'] + 1}</div>"
            f"<div class='row'><span>after</span><span>{html.escape(short(d['previous']))}</span></div>"
            f"<div class='row'><span>expected</span><span>{html.escape(short(d['expected'][0]))}</span></div>"
            f"<div class='row got'><span>got</span><span>{html.escape(short(d['actual']))}</span></div></div>"
            for d in order_breaks[:3]
        )
        breaks = f'<h3 class="sub">Where the order broke</h3><div class="breaks">{items}</div>'

    return f"""
    <div class="detail-head"><span class="blockid">{row['block_id']}</span>
      <span class="tag {row['severity']}">{row['severity']}</span>
      <span class="note">{row['events']} events</span></div>
    <div class="models">{chips}</div>
    <ul class="reasons">{reasons_html}</ul>
    <h3 class="sub">Event sequence</h3>
    <div class="strip-wrap"><div class="strip">{''.join(tiles)}</div>
      <div class="strip-legend"><span><i style="background:var(--tile)"></i>Expected</span>
      <span><i style="background:var(--high)"></i>Unexpected order</span>
      <span><i style="background:repeating-linear-gradient(135deg,var(--high) 0 3px,#fff 3px 6px)"></i>Unknown event</span></div>
    </div>
    {breaks}"""


vocab, templates, rules, count_models, lstm, cfg, dataset_labels = load_resources()
iso_threshold = count_models[2]["threshold"]
ae_threshold = count_models[4]["threshold"]

if "decisions" not in st.session_state:
    st.session_state.decisions = {}

with st.sidebar:
    st.markdown("### Log source")
    source = st.radio("Log source", ["Demo log", "Upload a file"], label_visibility="collapsed")
    uploaded = None
    if source == "Upload a file":
        uploaded = st.file_uploader("HDFS log file", type=["log", "txt"])
    run = st.button("Analyse log", type="primary", width="stretch")
    show_labels = st.toggle("Show dataset labels", value=True,
                            help="Compares alerts with the labels in the HDFS dataset. Not available in real use.")

    with st.expander("Model settings"):
        st.markdown(
            f"**Isolation Forest**: threshold {iso_threshold:.4g}  \n"
            f"**Autoencoder**: bottleneck {count_models[4]['bottleneck_size']}, threshold {ae_threshold:.4g}  \n"
            f"**LSTM**: window {cfg['window']}, top-{cfg['g']} predictions, flag at {cfg['k']} miss(es)  \n"
            "Blocks with an event never seen in normal training are flagged by all three models."
        )
    st.markdown("<p class='note'>Alerts are recommendations. The app takes no action on the system.</p>",
                unsafe_allow_html=True)

st.markdown("""
<div class="app-head">
  <div><h1>HDFS log triage</h1>
  <p>Finds storage blocks whose log activity departs from normal behaviour and explains why.</p></div>
  <div class="status">Isolation Forest, Autoencoder and LSTM loaded</div>
</div>""", unsafe_allow_html=True)

if run:
    if source == "Demo log":
        if not DEMO_LOG.exists():
            st.error("Demo log not found. Run python src/make_demo_log.py from the project folder to create it.")
            st.stop()
        st.session_state.log_text = DEMO_LOG.read_text(encoding="utf-8", errors="ignore")
    elif uploaded is None:
        st.warning("Choose a log file to upload first.")
        st.stop()
    else:
        st.session_state.log_text = uploaded.getvalue().decode("utf-8", errors="ignore")
    st.session_state.decisions = {}

if "log_text" not in st.session_state:
    st.markdown("""
    <div class="panel empty">
      <b>Choose a log to analyse.</b> Pick the demo log or upload a raw HDFS log in the sidebar,
      then select <b>Analyse log</b>. Each block is scored by three models, and blocks flagged by more
      models get a higher severity.
    </div>""", unsafe_allow_html=True)
    st.stop()

results, blocks, raw_lines = analyse(st.session_state.log_text)

if results is None:
    st.error("No HDFS block IDs were found. Upload a raw HDFS log, where lines contain IDs like blk_123.")
    st.stop()

st.markdown(summary_html(results, show_labels), unsafe_allow_html=True)
st.write("")

alerts = results[results["votes"] > 0].sort_values(["votes", "misses"], ascending=False).reset_index(drop=True)

if alerts.empty:
    st.markdown("<div class='panel empty'><b>No suspicious blocks found in this log.</b></div>",
                unsafe_allow_html=True)
    st.stop()

left, right = st.columns([6, 6], gap="large")

with left:
    st.markdown("#### Alerts")
    level = st.segmented_control("Severity", ["High and Medium", "High", "Medium", "Low", "All"],
                                 default="High and Medium", label_visibility="collapsed")
    if level in (None, "All"):
        shown = alerts
    elif level == "High and Medium":
        shown = alerts[alerts["votes"] >= 2]
    else:
        shown = alerts[alerts["severity"] == level]

    st.markdown("<p class='note'>Low alerts are flagged by one model only. "
                "High and Medium alerts are flagged by two or more.</p>", unsafe_allow_html=True)

    if shown.empty:
        st.markdown("<p class='empty'>No alerts at this severity in this log.</p>", unsafe_allow_html=True)
        st.stop()

    flagged_by = [", ".join(name for name, on in zip(["IF", "AE", "LSTM"], flags) if on)
                  for flags in zip(shown["iso_flag"], shown["ae_flag"], shown["lstm_flag"])]
    table = pd.DataFrame({
        "Severity": shown["severity"],
        "Block": shown["block_id"],
        "Flagged by": flagged_by,
        "Analyst": [st.session_state.decisions.get(b, "") for b in shown["block_id"]],
    })

    colours = {"High": "#B42318", "Medium": "#9A5B00", "Low": "#2F6690"}
    styled = table.style.map(lambda v: f"color:{colours.get(v, '')};font-weight:600", subset=["Severity"])

    column_config = {
        "Severity": st.column_config.TextColumn(width=72),
        "Block": st.column_config.TextColumn(width=185),
        "Flagged by": st.column_config.TextColumn(width=100),
        "Analyst": st.column_config.TextColumn(width=85),
    }
    event = st.dataframe(styled, hide_index=True, width="stretch", height=480,
                         column_config=column_config,
                         on_select="rerun", selection_mode="single-row", key=f"alerts_{level}")
    selected_rows = event.selection.rows
    chosen = shown.iloc[selected_rows[0] if selected_rows else 0]

with right:
    with st.container(border=True):
        sequence = blocks[chosen["block_id"]]
        st.markdown(detail_html(chosen, sequence, cfg, vocab, templates, lstm), unsafe_allow_html=True)

        if show_labels and pd.notna(chosen["label"]):
            truth = "Anomaly" if chosen["label"] == 1 else "Normal"
            st.markdown(f"<p class='note'>Dataset label: <b>{truth}</b></p>", unsafe_allow_html=True)

        st.markdown("<h3 class='sub'>Log lines</h3>", unsafe_allow_html=True)
        lines = "\n".join(html.escape(mask(l)) for l in raw_lines.get(chosen["block_id"], []))
        st.markdown(f"<div class='loglines'>{lines}</div>", unsafe_allow_html=True)
        st.markdown("<p class='note'>IP addresses are partly hidden.</p>", unsafe_allow_html=True)

        b1, b2 = st.columns(2)
        block_id = chosen["block_id"]
        if b1.button("Confirm incident", key=f"confirm_{block_id}", width="stretch"):
            st.session_state.decisions[block_id] = "Confirmed"
            st.rerun()
        if b2.button("Mark as false alarm", key=f"dismiss_{block_id}", width="stretch"):
            st.session_state.decisions[block_id] = "False alarm"
            st.rerun()

        decision = st.session_state.decisions.get(block_id)
        if decision:
            css = "confirmed" if decision == "Confirmed" else "dismissed"
            st.markdown(f"<p class='decision {css}'>Analyst decision: {decision}</p>", unsafe_allow_html=True)