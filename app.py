"""Drone Security Analyst Agent - operator dashboard.

Run locally:  python -m streamlit run app.py
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

try:  # Streamlit Cloud secrets -> env, before the LLM factory reads them
    for _k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_VISION_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

from drone_agent.adapters import CAPABILITIES, SOURCE_PROFILES  # noqa: E402
from drone_agent.config import PropertyConfig  # noqa: E402
from drone_agent.llm import get_client, text_model  # noqa: E402
from drone_agent.mapview import KIND_COLOR, MODE_COLOR, render_map  # noqa: E402
from drone_agent.models import Frame, Telemetry  # noqa: E402
from drone_agent.pipeline import SecurityAgent  # noqa: E402
from drone_agent.qa import QAAgent, summarize  # noqa: E402
from drone_agent.simulator import generate_feed, load_feed, load_legacy_demo  # noqa: E402
from drone_agent.threat import risk_level  # noqa: E402

st.set_page_config(page_title="Drone Security Analyst Agent", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

SEV = {"critical": "#ff5d63", "high": "#ff9f43", "medium": "#ffb224", "low": "#3ecf8e", "info": "#7f8aa3"}
RISK = {"critical": "#ff5d63", "high": "#ff9f43", "elevated": "#ffb224", "low": "#3ecf8e"}
AUTONOMY = {"auto": ("AUTO", "#3ecf8e"), "notify": ("NOTIFY", "#4f8cff"), "approval": ("NEEDS YOU", "#ffb224")}
STATUS_ICON = {"executed": "✓", "pending": "⏳", "approved": "✓", "rejected": "✕", "overridden": "⤫"}
KIND_ICON = {"vehicle": "🚗", "person": "🧍", "animal": "🐕", "hazard": "🔥", "object": "📦"}
REAL_FEED = ROOT / "data" / "real_feed.json"
SOURCES = {"native": "Docked drone · full telemetry", "legacy": "Older DJI drone · video + .SRT file"}
if REAL_FEED.exists():
    SOURCES["real"] = "Real clip · AI-described video"

st.markdown("""
<style>
.block-container {padding-top: 2.6rem; max-width: 1480px;}
[data-testid="stSidebarNav"] a span {font-size: .95rem;}
.pagehead h2 {margin: 0 0 .1rem 0; font-size: 1.55rem;}
.pagehead p {color:#8b95aa; margin:0 0 1rem 0; font-size:.95rem;}
.status {display:flex; flex-wrap:wrap; gap:.45rem; margin:0 0 1rem 0;}
.chip {background:#121a28; border:1px solid #1f2a3d; border-radius:999px; padding:.16rem .65rem; font-size:.76rem; color:#aab3c5;}
.chip b {color:#e6e9f0;}
.dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; vertical-align:middle;}
.live {animation: blink 1.4s infinite;} @keyframes blink {50% {opacity:.25;}}
.banner {border-radius:12px; padding:1rem 1.2rem; margin-bottom:1rem; border:1px solid var(--c);
  background: linear-gradient(90deg, color-mix(in srgb, var(--c) 18%, transparent), #0f1726 70%);}
.banner .t {font-size:1.25rem; font-weight:750;}
.banner .s {color:#c3c9d6; margin-top:.25rem; font-size:.95rem;}
.kpi {background:#0f1726; border:1px solid #1f2a3d; border-radius:12px; padding:.8rem 1rem; height:100%;}
.kpi .v {font-size:1.75rem; font-weight:780; line-height:1.1;}
.kpi .l {font-size:.9rem; color:#e6e9f0; margin-top:.15rem;}
.kpi .h {font-size:.75rem; color:#7f8aa3; margin-top:.1rem;}
.card {background:#0f1726; border:1px solid #1f2a3d; border-radius:12px; padding:.85rem 1rem; margin-bottom:.7rem;}
.meta {font-size:.75rem; color:#7f8aa3;}
.big {font-size:1.06rem; font-weight:650; margin:.25rem 0 .35rem 0;}
.badge {display:inline-block; border-radius:5px; padding:1px 7px; font-size:.66rem; font-weight:800;
  letter-spacing:.04em; text-transform:uppercase; color:#0a0e16;}
.tel {display:flex; gap:.45rem; flex-wrap:wrap; margin-top:.4rem;}
.tel span {background:#121a28; border:1px solid #1f2a3d; border-radius:6px; padding:.12rem .5rem; font-size:.78rem;}
.sec {font-size:.72rem; color:#7f8aa3; text-transform:uppercase; letter-spacing:.08em; margin:.8rem 0 .35rem 0;}
.alert {border-left:4px solid var(--c); background:#121a28; border-radius:8px; padding:.5rem .75rem; margin-bottom:.45rem;}
.alert .m {font-weight:600; font-size:.88rem; margin-top:.2rem;}
.alert .r {font-size:.79rem; color:#9aa4b8; margin-top:.2rem;}
.act {font-size:.85rem; padding:.35rem 0; border-bottom:1px dashed #1c273a;}
.act .n {font-weight:650; margin-left:.35rem;}
.act .d {display:block; color:#8b95aa; font-size:.78rem; margin-top:.15rem;}
.act .e {color:#ffb224;}
.bar {height:8px; background:#1a2436; border-radius:6px; overflow:hidden; margin:.2rem 0 .45rem 0;}
.bar > div {height:100%; border-radius:6px;}
.trow {display:flex; justify-content:space-between; font-size:.82rem;}
.tl {border-left:2px solid #26344d; margin-left:.4rem; padding-left:.9rem;}
.tl .s {position:relative; font-size:.84rem; padding:.18rem 0;}
.tl .s:before {content:''; position:absolute; left:-1.28rem; top:.5rem; width:9px; height:9px; border-radius:50%; background:var(--c,#4f8cff);}
.mode {display:inline-block; font-weight:800; font-size:.78rem; letter-spacing:.08em; padding:.18rem .6rem; border-radius:6px; color:#0a0e16;}
.res {background:#0f1726; border:1px solid #1f2a3d; border-radius:10px; padding:.6rem .8rem; margin-bottom:.5rem;}
.res .w {font-size:.78rem; color:#7f8aa3;}
.res .o {font-weight:650; font-size:.95rem; margin:.1rem 0;}
.res .x {font-size:.8rem; color:#9aa4b8;}
.cap td, .cap th {padding:.35rem .6rem; border-bottom:1px solid #1f2a3d; font-size:.85rem;}
.cap th {color:#7f8aa3; font-weight:600; text-align:left;}
.cap {border-collapse:collapse; width:100%;}
.st-key-ask_fab {position: fixed; bottom: 26px; right: 30px; z-index: 1000; width: auto !important;}
.st-key-ask_fab button {border-radius: 999px; padding: .7rem 1.2rem; font-weight: 700; background:#4f8cff; color:white;
  border: 0; box-shadow: 0 8px 28px rgba(79,140,255,.45);}
.st-key-ask_fab button:hover {background:#6b9dff; color:white;}
</style>
""", unsafe_allow_html=True)


# =============== state ===============
def build_agent(source: str) -> SecurityAgent:
    cfg = PropertyConfig.load()
    agent = SecurityAgent(cfg)
    if source == "legacy":
        agent.run(load_legacy_demo(cfg))
    elif source == "real":
        agent.run(load_feed(REAL_FEED))
    else:
        agent.run(generate_feed(cfg))
    return agent


def get_agent(source: str) -> SecurityAgent:
    key = f"agent::{source}"
    if key not in st.session_state:
        st.session_state[key] = build_agent(source)
    return st.session_state[key]


def hm(v) -> str:
    return (datetime.fromisoformat(v) if isinstance(v, str) else v).strftime("%H:%M")


def fnum(v, fmt="{:.0f}", unit="", missing="not reported"):
    return missing if v is None else fmt.format(v) + unit


def badge(text, color):
    return f"<span class='badge' style='background:{color}'>{escape(text)}</span>"


def alert_html(a: dict, with_rec=True) -> str:
    c = SEV.get(a["severity"], "#7f8aa3")
    rec = f"<div class='r'>→ {escape(a['recommendation'])}</div>" if with_rec else ""
    return (f"<div class='alert' style='--c:{c}'>{badge(a['severity'], c)} <span class='meta'>{hm(a['ts'])} · "
            f"{escape(a['title'])}</span><div class='m'>{escape(a['message'])}</div>{rec}</div>")


def action_html(act) -> str:
    label, color = AUTONOMY[act.autonomy]
    esc = f" <span class='e'>· {escape(act.escalation)}</span>" if act.escalation and act.status == "pending" else ""
    state = "" if act.status == "executed" else f" <span class='meta'>[{act.status}]</span>"
    return (f"<div class='act'>{badge(label, color)}<span class='n'>{STATUS_ICON.get(act.status, '')} "
            f"{escape(act.name)}</span>{state}<span class='d'>{escape(act.detail)}{esc}</span></div>")


def threat_html(rows) -> str:
    if not rows:
        return "<div class='meta'>No unknown people or vehicles scored yet.</div>"
    out = []
    for label, score in rows:
        c = RISK[risk_level(score)]
        out.append(f"<div class='trow'><span>{escape(label)}</span><span style='color:{c};font-weight:700'>{score}"
                   f" · {risk_level(score)}</span></div><div class='bar'><div style='width:{max(score, 3)}%;"
                   f"background:{c}'></div></div>")
    return "".join(out)


def page_head(title: str, subtitle: str):
    st.markdown(f"<div class='pagehead'><h2>{title}</h2><p>{subtitle}</p></div>", unsafe_allow_html=True)


def incident_actions(inc):
    return [a for a in agent.planner.actions if any(a.ts == al.ts and a.alert_rule == al.rule_id for al in inc.alerts)]


def decision_buttons(act, key_prefix=""):
    b0, b1, b2 = st.columns([2.4, 1, 1])
    b0.markdown(f"<div style='padding-top:.45rem;font-size:.88rem'>⏳ <b>{escape(act.name)}</b><br>"
                f"<span class='meta'>{escape(act.detail)}</span></div>", unsafe_allow_html=True)
    if b1.button("Approve", key=f"{key_prefix}ap{act.action_id}", type="primary", width="stretch"):
        agent.planner.decide(act.action_id, True)
        st.toast(f"Approved: {act.name}", icon="✅")
        st.rerun()
    if b2.button("Reject", key=f"{key_prefix}rj{act.action_id}", width="stretch"):
        agent.planner.decide(act.action_id, False)
        st.rerun()


# =============== global data (every page) ===============
cfg = PropertyConfig.load()
client = get_client()

with st.sidebar:
    st.markdown("<div style='font-weight:800;letter-spacing:.14em;color:#4f8cff;font-size:.78rem'>D-01 · SECURITY AGENT</div>",
                unsafe_allow_html=True)
    qp = st.query_params.get("source", "native")
    source = st.selectbox("Which drone's footage?", list(SOURCES), format_func=SOURCES.get,
                          index=list(SOURCES).index(qp) if qp in SOURCES else 0,
                          help="The same agent works with drones that have a native integration and with older or "
                               "third-party drones that only give a video file and a flight log.")

agent = get_agent(source)
index = agent.index
stats = index.stats()
alerts = index.alerts()
incidents = agent.incidents()
pending = [a for a in agent.planner.actions if a.status == "pending"]
frames = index.frames(limit=100000)
dets_by_frame: dict[int, list[dict]] = {}
for d in index.search(limit=100000):
    dets_by_frame.setdefault(d["frame_id"], []).append(d)
logs_by_frame: dict[int, list[dict]] = {}
for lg in index.logs(limit=100000):
    logs_by_frame.setdefault(lg["frame_id"], []).append(lg)
actions_by_ts: dict[str, list] = {}
for act in agent.planner.actions:
    actions_by_ts.setdefault(act.ts.isoformat(timespec="seconds"), []).append(act)
worst = incidents[0].severity if incidents else "low"
n_critical = sum(1 for i in incidents if i.severity == "critical")

# one-time pop-ups when a feed is opened
if not st.session_state.get(f"toasted::{source}"):
    for inc in [i for i in incidents if i.severity == "critical"][:3]:
        st.toast(f"**{inc.title}** · {hm(inc.start)}", icon="🚨")
    st.session_state[f"toasted::{source}"] = True


def status_strip():
    st.markdown(
        f"<div class='status'><span class='chip'><span class='dot live' style='background:#3ecf8e'></span>"
        f"<b>{escape(SOURCES[source])}</b></span><span class='chip'>{escape(cfg.name)}</span>"
        f"<span class='chip'>Footage {hm(stats['feed_start'])} → {hm(stats['feed_end'])}</span>"
        f"<span class='chip'>Threat level <b style='color:{SEV[worst]}'>{worst.upper()}</b></span>"
        f"<span class='chip'>Waiting for you <b style='color:#ffb224'>{len(pending)}</b></span></div>",
        unsafe_allow_html=True)


# =============== ask-the-agent (floating button + dialog) ===============
@st.dialog("💬 Ask the agent", width="large")
def ask_dialog():
    st.caption("Ask in plain English. The agent looks things up in the footage index and incident list; "
               "it does not guess.")
    qa = QAAgent(index, cfg.name, client, text_model(), agent=agent)
    hkey = f"chat::{source}"
    st.session_state.setdefault(hkey, [])
    examples = ["What is the biggest threat tonight?", "What objects were in the video?", "Show all truck events",
                "How many times did the blue truck enter?", "What happened between 23:45 and 00:05?",
                "Was anyone in the backyard?"]
    cols = st.columns(2)
    asked = None
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, key=f"dex{i}", width="stretch"):
            asked = ex
    with st.form("askform", clear_on_submit=True, border=False):
        c1, c2 = st.columns([5, 1])
        typed = c1.text_input("Question", placeholder="e.g. Did anyone come to the garage at night?",
                              label_visibility="collapsed")
        if c2.form_submit_button("Ask", width="stretch") and typed:
            asked = typed
    if asked:
        with st.spinner("Searching the footage…"):
            answer, trace = qa.ask(asked)
        st.session_state[hkey].insert(0, {"q": asked, "a": answer, "trace": trace})
    for turn in st.session_state[hkey][:6]:
        with st.chat_message("user"):
            st.markdown(turn["q"])
        with st.chat_message("assistant"):
            st.markdown(turn["a"])
            if turn["trace"]:
                with st.expander(f"How it found this ({len(turn['trace'])} lookup(s))"):
                    st.code(json.dumps(turn["trace"], indent=2, default=str)[:3500], language="json")


if st.button("💬  Ask the agent", key="ask_fab"):
    ask_dialog()


# =============== pages ===============
def page_overview():
    status_strip()
    c = SEV[worst]
    head = (f"⚠ {n_critical} critical incident{'s' if n_critical != 1 else ''} need attention"
            if n_critical else "✓ Nothing critical in this footage")
    skey = f"summary::{source}"
    if skey not in st.session_state:
        st.session_state[skey] = summarize(index, client, text_model())
    st.markdown(f"<div class='banner' style='--c:{c}'><div class='t'>{head}</div>"
                f"<div class='s'>{escape(st.session_state[skey])}</div></div>", unsafe_allow_html=True)

    kinds = stats["entities_by_kind"]
    known = sum(1 for e in agent.tracker.entities.values() if e.known)
    tracked = kinds.get("person", 0) + kinds.get("vehicle", 0)
    k = st.columns(4)
    cards = [(stats["frames"], "camera snapshots analysed", f"{hm(stats['feed_start'])} → {hm(stats['feed_end'])}"),
             (tracked, "people & vehicles recognised", f"{known} known · {tracked - min(known, tracked)} unknown"),
             (len(incidents), "incidents", f"grouped from {len(alerts)} individual alerts"),
             (len(pending), "decisions waiting for you", "actions the drone will not take on its own")]
    for col, (v, l, h) in zip(k, cards):
        col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div><div class='h'>{h}</div></div>",
                     unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.75, 1], gap="large")
    with left:
        st.markdown("<div class='sec'>Needs your decision</div>", unsafe_allow_html=True)
        if not pending:
            st.caption("Nothing waiting. The drone handled everything it is allowed to do on its own.")
        for inc in incidents:
            todo = [a for a in incident_actions(inc) if a.status == "pending"]
            if todo:
                with st.container(border=True):
                    st.markdown(f"{badge(inc.severity, SEV[inc.severity])} &nbsp;<b>{escape(inc.title)}</b> "
                                f"<span class='meta'>· {hm(inc.start)}</span>", unsafe_allow_html=True)
                    for a in todo:
                        decision_buttons(a, "ov")
        st.markdown("<div class='sec'>Top incidents</div>", unsafe_allow_html=True)
        for inc in incidents[:3]:
            rc = RISK[risk_level(inc.risk)]
            risk = (f"<span style='float:right;color:{rc};font-weight:800'>risk {inc.risk}</span>"
                    if inc.category == "security" else "")
            story = " → ".join(f"{hm(t)} {s.replace('ALERT ', '⚠ ')}" for t, s in inc.timeline[-6:])
            st.markdown(f"<div class='card'>{risk}{badge(inc.severity, SEV[inc.severity])} <span class='meta'>"
                        f"{hm(inc.start)}-{hm(inc.end)}</span><div class='big'>{escape(inc.title)}</div>"
                        f"<div class='meta' style='font-size:.82rem'>{escape(story)}</div></div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='sec'>Alert feed · newest first</div>", unsafe_allow_html=True)
        with st.container(height=560, border=False):
            st.markdown("".join(alert_html(a, with_rec=False) for a in reversed(alerts)) or "No alerts.",
                        unsafe_allow_html=True)


def frame_view(i: int) -> tuple[str, str]:
    fr = frames[i]
    ts = datetime.fromisoformat(fr["ts"])
    fdets = dets_by_frame.get(fr["frame_id"], [])
    recent = [a for a in alerts if (a["category"] == "security" or a["rule_id"] == "R1_HAZARD")
              and ts - timedelta(minutes=10) <= datetime.fromisoformat(a["ts"]) <= ts]
    hot = {a["zone"] for a in recent if a["zone"]}
    trail = [f["zone"] for f in frames[max(0, i - 5):i + 1]]
    mode, reason = agent.planner.mode_at(ts)
    svg = render_map(cfg, fr["zone"], trail, fdets, hot, mode)

    side = [f"<div class='card'><div class='meta'>SNAPSHOT {i + 1} of {len(frames)} · {ts:%d %b %H:%M:%S} · camera on "
            f"{escape(cfg.zone_name(fr['zone']))}</div><div class='big'>{escape(fr['description'])}</div>"
            f"<div class='tel'><span>🔋 {fnum(fr['battery_pct'], unit='%')}</span>"
            f"<span>⬆ {fnum(fr['altitude_m'], unit=' m')}</span><span>💨 {fnum(fr['wind_mps'], '{:.1f}', ' m/s')}</span>"
            f"</div></div>"]
    side.append(f"<div class='sec'>What the drone is doing</div><span class='mode' style='background:"
                f"{MODE_COLOR.get(mode, '#4f8cff')}'>{mode}</span> <span class='meta' style='font-size:.85rem'>"
                f"{escape(reason)}</span>")
    flogs = logs_by_frame.get(fr["frame_id"], [])
    side.append("<div class='sec'>What it saw</div>")
    side.append("".join(f"<div style='font-size:.86rem;padding:.1rem 0'>• {escape(l['message'])}</div>" for l in flogs)
                or "<div class='meta'>Nothing of interest.</div>")
    fal = [a for a in alerts if a["frame_id"] == fr["frame_id"]]
    if fal:
        side.append("<div class='sec'>Alerts raised</div>" + "".join(alert_html(a, with_rec=False) for a in fal))
        acts = actions_by_ts.get(fr["ts"], [])
        if acts:
            side.append("<div class='sec'>What the agent did</div>" + "".join(action_html(a) for a in acts))
    rows = sorted(((p.label, p.score_at(ts)) for p in agent.threat.profiles.values()
                   if not p.known and p.score_at(ts) > 0 and p.kind in ("person", "vehicle")), key=lambda r: -r[1])[:4]
    side.append("<div class='sec'>Who is most worrying so far</div>" + threat_html(rows))
    return svg, "".join(side)


def page_live():
    status_strip()
    page_head("Live map", "Replay the footage on a map of the property, snapshot by snapshot, the way the agent "
                          "received it. Press ▶ Play to watch the night unfold.")
    key = f"cc_pos::{source}"
    if f"{key}::pending" in st.session_state:
        st.session_state[key] = st.session_state.pop(f"{key}::pending")
    if key not in st.session_state:
        first = next((a["frame_id"] for a in alerts if a["severity"] == "critical" and a["category"] == "security"), 1)
        st.session_state[key] = next((n + 1 for n, f in enumerate(frames) if f["frame_id"] == first), 1)
    c1, c2, c3 = st.columns([6, 1, 1])
    pos = c1.slider("Snapshot", 1, len(frames), key=key, label_visibility="collapsed")
    speed = c2.selectbox("Speed", ["1x", "2x", "4x"], label_visibility="collapsed")
    play = c3.button("▶ Play", width="stretch", type="primary")
    left, right = st.columns([1.35, 1])
    map_ph, side_ph = left.empty(), right.empty()
    left.markdown("<div class='meta' style='margin-top:.3rem'>"
                  + " ".join(f"<span class='dot' style='background:{c}'></span>{k}&nbsp;&nbsp;" for k, c in KIND_COLOR.items())
                  + "&nbsp;· red pulse = active alert · dashed line = drone path</div>", unsafe_allow_html=True)
    if play:
        delay = {"1x": 0.9, "2x": 0.45, "4x": 0.2}[speed]
        for i in range(pos - 1, len(frames)):
            svg, side = frame_view(i)
            map_ph.markdown(svg, unsafe_allow_html=True)
            side_ph.markdown(side, unsafe_allow_html=True)
            for a in alerts:
                if a["frame_id"] == frames[i]["frame_id"] and a["severity"] in ("critical", "high"):
                    st.toast(f"**{a['title']}** · {hm(a['ts'])}\n\n{a['message']}", icon="🚨")
            time.sleep(delay)
        st.session_state[f"{key}::pending"] = len(frames)
    else:
        svg, side = frame_view(pos - 1)
        map_ph.markdown(svg, unsafe_allow_html=True)
        side_ph.markdown(side, unsafe_allow_html=True)


def page_incidents():
    status_strip()
    page_head("Incidents", f"{len(alerts)} alerts grouped into {len(incidents)} incidents: one story per intruder, "
                           "vehicle, hazard or drone problem, ranked by how serious it is.")
    show = st.segmented_control("Show", ["All", "Security", "Drone safety"], default="All",
                                label_visibility="collapsed")
    for inc in incidents:
        if show == "Security" and inc.category != "security" or show == "Drone safety" and inc.category != "safety":
            continue
        rc = RISK[risk_level(inc.risk)]
        with st.container(border=True):
            h1, h2 = st.columns([5, 1])
            h1.markdown(f"{badge(inc.severity, SEV[inc.severity])} &nbsp;<span class='meta'>#{inc.incident_id} · "
                        f"{hm(inc.start)}-{hm(inc.end)} · {inc.category} · {len(inc.alerts)} alert(s)</span>"
                        f"<div style='font-size:1.15rem;font-weight:700;margin-top:.3rem'>{escape(inc.title)}</div>",
                        unsafe_allow_html=True)
            if inc.category == "security":
                h2.markdown(f"<div style='text-align:right'><div style='font-size:2rem;font-weight:800;color:{rc}'>"
                            f"{inc.risk}</div><div class='meta'>RISK · {risk_level(inc.risk).upper()}</div></div>",
                            unsafe_allow_html=True)
            a1, a2 = st.columns([1.1, 1])
            with a1:
                st.markdown("<div class='sec'>What happened</div><div class='tl'>" + "".join(
                    f"<div class='s' style='--c:{'#ff5d63' if txt.startswith('ALERT') else '#4f8cff'}'>"
                    f"<b>{hm(t)}</b> &nbsp;{escape(txt.replace('ALERT ', '⚠ '))}</div>" for t, txt in inc.timeline)
                    + "</div>", unsafe_allow_html=True)
                prof = agent.threat.profiles.get(inc.entity_id) if inc.entity_id else None
                if prof and prof.evidence and inc.category == "security":
                    with st.expander(f"Why is the risk {inc.risk}?"):
                        st.markdown("\n".join(f"- `+{e.points:g}` {e.reason} · {hm(e.ts)}" for e in prof.evidence))
            with a2:
                acts = incident_actions(inc)
                st.markdown("<div class='sec'>What the agent did</div>" + "".join(action_html(a) for a in acts
                                                                               if a.status != "pending"),
                            unsafe_allow_html=True)
                todo = [a for a in acts if a.status == "pending"]
                if todo:
                    st.markdown("<div class='sec'>Needs your decision</div>", unsafe_allow_html=True)
                    for a in todo:
                        decision_buttons(a, "in")


def page_search():
    status_strip()
    page_head("Search footage", "Every snapshot is indexed with what was in it, where and when. "
                                "Type what you are looking for, or pick a suggestion.")
    sk = f"search::{source}"
    st.session_state.setdefault(sk, "")
    chips = ["truck", "person", "red car", "smoke", "hoodie", "van", "dog"]
    picked = st.pills("Suggestions", chips, label_visibility="collapsed")
    q = st.text_input("What are you looking for?", value=picked or st.session_state[sk],
                      placeholder="e.g. truck, person in hoodie, red car, smoke")
    st.session_state[sk] = q
    with st.expander("Refine by time, type or place"):
        r1, r2, r3, r4 = st.columns(4)
        t0 = r1.text_input("From (HH:MM)", placeholder="23:45")
        t1 = r2.text_input("To (HH:MM)", placeholder="00:05")
        kind = r3.selectbox("Type", ["any", "vehicle", "person", "animal", "hazard", "object"])
        zone = r4.selectbox("Place", ["any"] + list(cfg.zones),
                            format_func=lambda z: z if z == "any" else cfg.zone_name(z))
    rows = index.search(q or None, kind=None if kind == "any" else kind, zone=None if zone == "any" else zone,
                        start=t0 or None, end=t1 or None, limit=300)
    if not (q or t0 or t1 or kind != "any" or zone != "any"):
        st.caption(f"Showing everything: {len(rows)} sightings. Narrow it down with the box above.")
    else:
        st.markdown(f"**{len(rows)} sighting(s)** found")
    as_table = st.toggle("Show as table")
    if as_table and rows:
        df = pd.DataFrame(rows)
        df["time"] = df["ts"].map(hm)
        st.dataframe(df[["time", "label", "kind", "action", "zone", "description", "frame_id"]], hide_index=True,
                     width="stretch")
    elif rows:
        cols = st.columns(3)
        for i, r in enumerate(rows[:60]):
            img = ""
            with cols[i % 3]:
                if r.get("image_path") and (ROOT / r["image_path"]).exists():
                    st.image(str(ROOT / r["image_path"]))
                st.markdown(f"<div class='res'><div class='w'>{datetime.fromisoformat(r['ts']):%d %b · %H:%M} · "
                            f"{escape(cfg.zone_name(r['zone']))}</div><div class='o'>{KIND_ICON.get(r['kind'], '•')} "
                            f"{escape(r['label'])}{' · ' + escape(r['action']) if r['action'] else ''}</div>"
                            f"<div class='x'>{escape(r['description'])}</div></div>{img}", unsafe_allow_html=True)


def page_entities():
    status_strip()
    page_head("People & vehicles", "Everyone and everything the drone recognised, matched across the whole footage: "
                                   "which truck it was, how many times it came back, and how worried to be.")
    ents = sorted([e for e in index.entities() if e["kind"] in ("person", "vehicle", "animal")], key=lambda e: -(agent.threat.profiles[e["entity_id"]].score
                                                   if e["entity_id"] in agent.threat.profiles else 0))
    filt = st.segmented_control("Show", ["All", "People", "Vehicles", "Unknown only"], default="All",
                                label_visibility="collapsed")
    cols = st.columns(3)
    n = 0
    for e in ents:
        if (filt == "People" and e["kind"] != "person") or (filt == "Vehicles" and e["kind"] != "vehicle") \
                or (filt == "Unknown only" and e["known"]):
            continue
        prof = agent.threat.profiles.get(e["entity_id"])
        score = prof.score if prof else 0
        c = RISK[risk_level(score)]
        known = (f"{badge('known', '#3ecf8e')} <span class='meta'>{escape(e['known_name'] or '')}</span>"
                 if e["known"] else badge("unknown", "#7f8aa3"))
        visits = "<br>".join(f"{hm(s) if hm(s) == hm(t) else hm(s) + '-' + hm(t)} · "
                             f"{', '.join(cfg.zone_name(z) for z in zs)}" for s, t, zs in e["episode_log"])
        entered = f" · entered {e['entries']}×" if e["entries"] else ""
        with cols[n % 3]:
            st.markdown(f"<div class='card'><div style='display:flex;justify-content:space-between'>"
                        f"<span style='font-size:1.05rem;font-weight:700'>{KIND_ICON.get(e['kind'], '•')} "
                        f"{escape(e['label'])}</span><span style='color:{c};font-weight:800'>{score}</span></div>"
                        f"<div style='margin:.3rem 0'>{known}</div><div class='bar'><div style='width:{max(score, 2)}%;"
                        f"background:{c}'></div></div><div class='meta'>{e['episodes']} visit(s){entered}</div>"
                        f"<div class='meta' style='margin-top:.3rem;font-size:.78rem'>{visits}</div></div>",
                        unsafe_allow_html=True)
        n += 1


def page_activity():
    status_strip()
    page_head("Activity", "Patterns over the whole footage: where things happened, how risk built up, and the "
                          "drone's own health.")
    dets = pd.DataFrame(index.search(limit=100000))
    if not dets.empty:
        dets["time"] = pd.to_datetime(dets["ts"])
        dets["place"] = dets["zone"].map(cfg.zone_name)
        layers = [alt.Chart(dets).mark_circle(size=150, opacity=.9).encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")),
            y=alt.Y("place:N", title=None, sort=[cfg.zone_name(z) for z in cfg.zones]),
            color=alt.Color("kind:N", scale=alt.Scale(domain=list(KIND_COLOR), range=list(KIND_COLOR.values())),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("time:T", format="%H:%M"), "label", "action", "place"])]
        if alerts:
            adf = pd.DataFrame(alerts)
            adf["time"] = pd.to_datetime(adf["ts"])
            layers.append(alt.Chart(adf).mark_rule(strokeDash=[4, 3], opacity=.6, color="#ff5d63").encode(
                x="time:T", tooltip=[alt.Tooltip("time:T", format="%H:%M"), "severity", "message"]))
        st.markdown("**What was seen where** · dashed red line = alert")
        st.altair_chart(alt.layer(*layers).properties(height=250), width="stretch")
    rows = []
    for p in agent.threat.profiles.values():
        if p.known or p.kind not in ("person", "vehicle") or p.score < 15:
            continue
        run = 0.0
        for e in p.evidence:
            run += e.points
            rows.append({"time": e.ts, "who": p.label, "risk": min(100, run)})
    if rows:
        st.markdown("**How worry built up over time** · each step is a piece of evidence")
        st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line(point=True, interpolate="step-after").encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")),
            y=alt.Y("risk:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("who:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("time:T", format="%H:%M"), "who", "risk"]).properties(height=210), width="stretch")
    fdf = pd.DataFrame(frames)
    fdf["time"] = pd.to_datetime(fdf["ts"])
    tel = fdf.melt(id_vars=["time"], value_vars=["battery_pct", "altitude_m", "wind_mps"], var_name="metric",
                   value_name="value").dropna()
    if not tel.empty:
        st.markdown("**Drone health** · battery %, altitude m, wind m/s (only what this drone reports)")
        st.altair_chart(alt.Chart(tel).mark_line().encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("value:Q", title=None),
            color=alt.Color("metric:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("time:T", format="%H:%M"), "metric", "value"]).properties(height=180), width="stretch")
    with st.expander("Full event log"):
        logs = pd.DataFrame(index.logs(limit=100000))
        if not logs.empty:
            logs["time"] = logs["ts"].map(hm)
            st.dataframe(logs[["time", "message", "kind"]], hide_index=True, width="stretch", height=320)


def page_sources():
    status_strip()
    page_head("Drone sources", "The agent is not tied to one drone. A native docked drone gives it everything; an "
                               "older or third-party drone gives it a video file and whatever flight log it wrote. "
                               "The agent uses what it gets and switches off only what truly needs missing data.")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fillcolor="#121a28"
  color="#2b3a55" fontcolor="#e6e9f0" fontname="Helvetica" fontsize=11]; edge [color="#4f8cff"];
  a [label="Docked drone\\nlive video + full telemetry"]; b [label="Older DJI drone\\nMP4 + .SRT flight file"];
  c [label="Any drone\\nvideo + CSV flight log"]; d [label="Any camera\\nvideo / RTSP only"];
  ad [label="Adapter layer\\nnormalise to Frame + Telemetry\\nmissing fields = None" fillcolor="#1a2b4a"];
  ag [label="Same agent\\nperceive → remember → reason → act" fillcolor="#1a2b4a"];
  a -> ad; b -> ad; c -> ad; d -> ad; ad -> ag; }""", width="stretch")

    st.markdown("<div class='sec'>What works with which drone</div>", unsafe_allow_html=True)
    feeds = {"native": get_agent("native"), "legacy": get_agent("legacy")}

    def has(ag, attr):
        return any(f[attr] is not None for f in ag.index.frames(limit=100000))
    caps = {
        "Docked drone (demo)": {"timestamps": True, "gps": has(feeds["native"], "lat"),
                                "altitude": has(feeds["native"], "altitude_m"), "battery": has(feeds["native"], "battery_pct")},
        "Older DJI + .SRT (demo)": {"timestamps": True, "gps": has(feeds["legacy"], "lat"),
                                    "altitude": has(feeds["legacy"], "altitude_m"),
                                    "battery": has(feeds["legacy"], "battery_pct")},
        "Video + CSV log": {"timestamps": True, "gps": True, "altitude": True, "battery": "if logged"},
        "Video only": {"timestamps": "set by operator", "gps": False, "altitude": False, "battery": False},
    }

    def cell(needs, cap):
        if not needs:
            return "✅"
        vals = [cap[n] for n in needs]
        if all(v is True for v in vals):
            return "✅"
        if any(v is False for v in vals):
            return "—"
        return f"⚠️ {next(v for v in vals if isinstance(v, str))}"
    head = "".join(f"<th>{escape(k)}</th>" for k in caps)
    body = "".join(f"<tr><td>{escape(feat)}</td>" + "".join(f"<td>{cell(needs, cap)}</td>" for cap in caps.values())
                   + "</tr>" for feat, needs in CAPABILITIES)
    st.markdown(f"<table class='cap'><tr><th>Feature</th>{head}</tr>{body}</table>", unsafe_allow_html=True)
    st.caption("The two demo columns are measured from the data actually loaded, not assumed.")

    st.markdown("<div class='sec'>Supported inputs</div>", unsafe_allow_html=True)
    cols = st.columns(4)
    for col, prof in zip(cols, SOURCE_PROFILES.values()):
        col.markdown(f"<div class='card'><div class='big' style='font-size:.95rem'>{escape(prof['name'])}</div>"
                     f"<div class='meta' style='font-size:.8rem'>{escape(prof['inputs'])}</div>"
                     f"<div class='meta' style='margin-top:.4rem'>{escape(prof['how'])}</div></div>",
                     unsafe_allow_html=True)
    with st.expander("Bring your own drone footage (command line)"):
        st.code("""# older DJI drone: the MP4 and the .SRT it recorded next to it
python -m video.process_video --video DJI_0042.MP4 --srt DJI_0042.SRT
# any drone with a CSV flight log
python -m video.process_video --video flight.mp4 --telemetry-csv flight_log.csv
# video only (fixed camera / no log): tell it where the camera looks and when it started
python -m video.process_video --video gate.mp4 --zone main_gate --start 2026-12-14T23:50:00""", language="bash")


def page_drill():
    status_strip()
    page_head("Run a drill", "Send a made-up snapshot into the live agent and watch what it does. It is treated as "
                             "the next snapshot in the footage, with full memory of everything before it.")
    presets = {
        "Returning intruder": ("02:30", "garage", "Person in black hoodie climbing over garage wall", 70.0, 35.0, 3.0),
        "Intruder + battery critical": ("02:30", "perimeter_north", "Person in black hoodie climbing north perimeter fence", 12.0, 35.0, 3.0),
        "Daytime visitor": ("11:00", "main_gate", "Woman in red kurta standing at main gate", 80.0, 35.0, 3.0),
        "Fire in backyard": ("02:45", "backyard", "Flames visible in backyard", 70.0, 35.0, 3.0),
    }
    choice = st.segmented_control("Scenario", list(presets), default=list(presets)[0])
    p_clock, p_zone, p_desc, p_bat, p_alt, p_wind = presets[choice or list(presets)[0]]
    with st.form("inject"):
        a1, a2 = st.columns([1, 2])
        clock = a1.text_input("Time (HH:MM)", value=p_clock)
        izone = a1.selectbox("Camera looking at", list(cfg.zones), index=list(cfg.zones).index(p_zone),
                             format_func=cfg.zone_name)
        desc = a2.text_area("What the camera sees", value=p_desc, height=100)
        b1, b2, b3 = st.columns(3)
        batt = b1.number_input("Battery %", 0.0, 100.0, p_bat)
        alt_m = b2.number_input("Altitude m", 0.0, 200.0, p_alt)
        wind = b3.number_input("Wind m/s", 0.0, 40.0, p_wind)
        go = st.form_submit_button("Send to agent", type="primary")
    if go:
        try:
            ts = datetime.fromisoformat(index.resolve_time(clock))
        except Exception:
            st.error("Time must look like 02:30")
            return
        z = cfg.zones[izone]
        new_id = max(f["frame_id"] for f in frames) + 1
        frame = Frame(frame_id=new_id, ts=ts, description=desc, source="drill",
                      telemetry=Telemetry(ts=ts, zone=izone, lat=z["lat"], lon=z["lon"], altitude_m=alt_m,
                                          battery_pct=batt, wind_mps=wind))
        res = agent.ingest(frame)
        for a in res.alerts:
            if a.severity in ("critical", "high"):
                st.toast(f"**{a.title}** · {a.message}", icon="🚨")
        st.success(f"Processed: {len(res.detections)} thing(s) seen, {len(res.alerts)} alert(s), "
                   f"{len(res.actions)} action(s).")
        out = "<div class='sec'>What it saw</div>" + "".join(
            f"<div style='font-size:.9rem'>• {escape(l.message)}</div>" for l in res.logs)
        if res.alerts:
            out += "<div class='sec'>Alerts</div>" + "".join(alert_html(
                {"ts": a.ts.isoformat(), "severity": a.severity, "title": a.title, "message": a.message,
                 "recommendation": a.recommendation}) for a in res.alerts)
        if res.actions:
            out += "<div class='sec'>What the agent did</div>" + "".join(action_html(a) for a in res.actions)
        st.markdown(out, unsafe_allow_html=True)
        st.session_state.pop(f"summary::{source}", None)


def page_process():
    page_head("How it was built", "The prompts I gave the AI coding assistant, what it produced, and the decisions "
                                  "I made along the way.")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fillcolor="#121a28"
  color="#2b3a55" fontcolor="#e6e9f0" fontname="Helvetica" fontsize=11]; edge [color="#4f8cff"];
  f [label="Frame + telemetry\\n(any drone, via adapters)"]; p [label="Perceive\\nrules or vision LLM → JSON"];
  m [label="Remember\\nre-ID, visits, dwell"]; r [label="Reason\\nrules + threat score"];
  a [label="Act\\nAUTO / NEEDS YOU / NOTIFY"]; e [label="Explain\\nincidents, Q&A, index"];
  f -> p -> m -> r -> a -> e; }""", width="stretch")
    doc = ROOT / "docs" / "PROMPTS.md"
    if doc.exists():
        st.markdown(doc.read_text(encoding="utf-8"))
    else:
        st.info("docs/PROMPTS.md not found.")


pg = st.navigation({
    "Monitor": [st.Page(page_overview, title="Overview", icon="🏠", default=True),
                st.Page(page_live, title="Live map", icon="🗺️"),
                st.Page(page_incidents, title=f"Incidents ({len(incidents)})", icon="🧩")],
    "Investigate": [st.Page(page_search, title="Search footage", icon="🔎"),
                    st.Page(page_entities, title="People & vehicles", icon="👥"),
                    st.Page(page_activity, title="Activity", icon="📈")],
    "System": [st.Page(page_sources, title="Drone sources", icon="🛰️"),
               st.Page(page_drill, title="Run a drill", icon="🧪"),
               st.Page(page_process, title="How it was built", icon="🛠️")],
})

with st.sidebar:
    st.caption(f"AI model: **{text_model()}**" if client else "AI model: off · rule-based fallback is answering")
    with st.expander("Rules in force"):
        th = cfg.th
        st.caption(f"Night {cfg.raw['night_hours']['start']}-{cfg.raw['night_hours']['end']} · loitering ≥ "
                   f"{th['loiter_minutes']} min · repeat visitor ≥ {th['repeat_visit_count']} visits · battery < "
                   f"{th['battery_warn_pct']}/{th['battery_critical_pct']}% · wind > {th['max_wind_mps']} m/s · "
                   f"ceiling {cfg.geofence['max_altitude_m']} m")
        st.caption("Known: " + ", ".join(k["name"] for k in cfg.known_entities))
    if st.button("Reset demo", width="stretch"):
        for k in list(st.session_state):
            del st.session_state[k]
        st.rerun()

pg.run()
