"""Drone Security Analyst Agent - operator dashboard.

Run locally:  python -m streamlit run app.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent

try:  # Streamlit Cloud secrets -> env, before the LLM factory reads them
    for _k in ("LLM_API_KEY", "LLM_API_KEYS", *(f"LLM_API_KEY_{n}" for n in range(2, 10)),
               "LLM_BASE_URL", "LLM_MODEL", "LLM_VISION_MODEL", "LLM_FALLBACK_MODELS"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

# Streamlit Cloud re-runs app.py after a git pull but keeps already-imported modules in memory, so an
# updated ui/ file can be stale (ImportError on a new name). Reload our own UI modules every run; they are tiny.
import importlib  # noqa: E402
import sys  # noqa: E402
for _mod in ("ui.style", "ui.player", "ui.footage"):
    if _mod in sys.modules:
        importlib.reload(sys.modules[_mod])

from drone_agent.adapters import CAPABILITIES, SOURCE_PROFILES  # noqa: E402
from drone_agent.config import PropertyConfig  # noqa: E402
from drone_agent.history import OUTCOME, WHO, action_history  # noqa: E402
from drone_agent.llm import get_client, text_model, vision_model  # noqa: E402
from drone_agent.mapview import KIND_COLOR, MODE_COLOR  # noqa: E402
from drone_agent.models import Frame, Telemetry  # noqa: E402
from drone_agent.pipeline import SecurityAgent  # noqa: E402
from drone_agent.qa import QAAgent, summarize_ex  # noqa: E402
from drone_agent.report import build_report, compress_timeline  # noqa: E402
from drone_agent.report import incident_actions as actions_for  # noqa: E402
from drone_agent.report_pdf import report_file  # noqa: E402
from drone_agent.simulator import generate_feed, load_feed, load_legacy_demo  # noqa: E402
from drone_agent.threat import risk_level  # noqa: E402
from ui.footage import real_clips_section, upload_section  # noqa: E402
from ui.player import player_html  # noqa: E402
from ui.style import CHART_COLORS, RISK, SEV, page_style  # noqa: E402

st.set_page_config(page_title="Drone Security Analyst Agent", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

AUTONOMY = {"auto": ("AUTO", "#46a758"), "notify": ("NOTIFY", "#8a8a8a"), "approval": ("NEEDS YOU", "#e2b93b")}
STATUS_ICON = {"executed": "✓", "pending": "⏳", "approved": "✓", "rejected": "✕", "overridden": "⤫"}
KIND_ICON = {"vehicle": "", "person": "", "animal": "", "hazard": "", "object": ""}
REAL_FEED = ROOT / "data" / "real_feed.json"
SOURCES = {"native": "Docked drone · full telemetry", "legacy": "Older DJI drone · video + .SRT file"}
if REAL_FEED.exists():
    SOURCES["real"] = "Night clips · AI-described video"

st.markdown(page_style(), unsafe_allow_html=True)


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
    return f"<span class='badge' style='--c:{color}'>{escape(text)}</span>"


def alert_html(a: dict, with_rec=True) -> str:
    c = SEV.get(a["severity"], "#7f8aa3")
    rec = f"<div class='r'>→ {escape(a['recommendation'])}</div>" if with_rec else ""
    return (f"<div class='alert' style='--c:{c}'>{badge(a['severity'], c)} <span class='meta'>{hm(a['ts'])} · "
            f"{escape(a['title'])}</span><div class='m'>{escape(a['message'])}</div>{rec}</div>")


def action_html(act, count: int = 1) -> str:
    label, color = AUTONOMY[act.autonomy]
    esc = f" <span class='e'>· {escape(act.escalation)}</span>" if act.escalation and act.status == "pending" else ""
    state = "" if act.status == "executed" else f" <span class='meta'>[{act.status}]</span>"
    state += f" <span class='meta'>×{count}</span>" if count > 1 else ""
    return (f"<div class='act'>{badge(label, color)}<span class='n'>{STATUS_ICON.get(act.status, '')} "
            f"{escape(act.name)}</span>{state}<span class='d'>{escape(act.detail)}{esc}</span></div>")


def threat_html(rows) -> str:
    if not rows:
        return "<div class='meta'>No unknown people or vehicles scored yet.</div>"
    out = []
    for label, score in rows:
        c = RISK[risk_level(score)]
        out.append(f"<div class='trow'><span>{escape(label)}</span><span class='score' style='--c:{c}'>{score}"
                   f" · {risk_level(score)}</span></div><div class='bar'><div style='width:{max(score, 3)}%;"
                   f"background:{c}'></div></div>")
    return "".join(out)


def page_head(title: str, subtitle: str):
    st.markdown(f"<div class='pagehead'><h2>{title}</h2><p>{subtitle}</p></div>", unsafe_allow_html=True)


def incident_actions(inc):
    return actions_for(agent, inc)


def decision_buttons(act, key_prefix=""):
    b0, b1, b2 = st.columns([1.7, 1.2, 1])
    b0.markdown(f"<div class='dec'><b>{escape(act.name)}</b><br>"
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
    st.markdown("<div class='brand'>D-01 · SECURITY AGENT</div>", unsafe_allow_html=True)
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




def status_strip():
    st.markdown(
        f"<div class='status'><span><span class='dot' style='background:#46a758'></span><b>{escape(SOURCES[source])}</b>"
        f"</span><span>{escape(cfg.name)}</span><span>Footage <b>{hm(stats['feed_start'])} → {hm(stats['feed_end'])}</b>"
        f"</span><span>Threat <b style='color:{SEV[worst]}'>{worst}</b></span>"
        f"<span>Waiting for you <b>{len(pending)}</b></span></div>", unsafe_allow_html=True)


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
    page_head("Overview", "What the drone saw, what it did on its own, and what is waiting for you.")
    c = SEV[worst]
    head = (f"⚠ {n_critical} critical incident{'s' if n_critical != 1 else ''} need attention"
            if n_critical else "✓ Nothing critical in this footage")
    skey = f"summary::{source}"
    if skey not in st.session_state:
        st.session_state[skey] = summarize_ex(index, client, text_model())
    summary, summary_by = st.session_state[skey]
    st.markdown(f"<div class='banner' style='--c:{c}'><div class='t'>{head}</div>"
                f"<div class='s'>{escape(summary)}</div><div class='meta'>Summary by {escape(summary_by)}</div></div>",
                unsafe_allow_html=True)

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
            risk = (f"<span class='score right' style='--c:{rc}'>risk {inc.risk}</span>"
                    if inc.category == "security" else "")
            story = " → ".join(f"{hm(t)} {s.replace('ALERT ', 'Alert: ')}" for t, s in inc.timeline[-6:])
            st.markdown(f"<div class='card'>{risk}{badge(inc.severity, SEV[inc.severity])} <span class='meta'>"
                        f"{hm(inc.start)}-{hm(inc.end)}</span><div class='big'>{escape(inc.title)}</div>"
                        f"<div class='story'>{escape(story)}</div></div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='sec'>Alert feed · newest first</div>", unsafe_allow_html=True)
        with st.container(height=560, border=False):
            st.markdown("".join(alert_html(a, with_rec=False) for a in reversed(alerts)) or "No alerts.",
                        unsafe_allow_html=True)


def snapshot(i: int) -> dict:
    """Everything the browser map player needs for one snapshot."""
    fr = frames[i]
    ts = datetime.fromisoformat(fr["ts"])
    fdets = dets_by_frame.get(fr["frame_id"], [])
    recent = [a for a in alerts if (a["category"] == "security" or a["rule_id"] == "R1_HAZARD")
              and ts - timedelta(minutes=10) <= datetime.fromisoformat(a["ts"]) <= ts]
    hot = {a["zone"] for a in recent if a["zone"]}
    trail = [f["zone"] for f in frames[max(0, i - 5):i + 1]]
    mode, reason = agent.planner.mode_at(ts)

    side = [f"<div class='card'><div class='meta'>SNAPSHOT {i + 1} of {len(frames)} · {ts:%d %b %H:%M:%S} · camera on "
            f"{escape(cfg.zone_name(fr['zone']))}</div><div class='big'>{escape(fr['description'])}</div>"
            f"<div class='tel'><span>🔋 {fnum(fr['battery_pct'], unit='%')}</span>"
            f"<span>⬆ {fnum(fr['altitude_m'], unit=' m')}</span><span>💨 {fnum(fr['wind_mps'], '{:.1f}', ' m/s')}</span>"
            f"</div></div>"]
    side.append(f"<div class='sec'>What the drone is doing</div><span class='mode' style='--c:"
                f"{MODE_COLOR.get(mode, '#d95b28')}'>{mode}</span> <span class='story'>"
                f"{escape(reason)}</span>")
    flogs = logs_by_frame.get(fr["frame_id"], [])
    side.append("<div class='sec'>What it saw</div>")
    side.append("".join(f"<div class='line'>{escape(l['message'])}</div>" for l in flogs)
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
    loud = next((a for a in fal if a["severity"] in ("critical", "high")), None)
    return {"t": f"{ts:%d %b %H:%M:%S}", "zone": fr["zone"], "trail": trail, "hot": sorted(hot),
            "objects": [{"kind": d["kind"], "label": d["label"], "zone": d["zone"]} for d in fdets],
            "mode": mode, "mc": MODE_COLOR.get(mode, "#d95b28"), "side": "".join(side),
            "alert": {"title": loud["title"], "message": loud["message"], "color": SEV[loud["severity"]]}
            if loud else None}


def page_live():
    status_strip()
    page_head("Live map", "Replay the footage on a map of the property, snapshot by snapshot, the way the agent "
                          "received it. Press Play to watch the night unfold; drag the slider to jump.")
    first = next((a["frame_id"] for a in alerts if a["severity"] == "critical" and a["category"] == "security"), 1)
    start = next((n for n, f in enumerate(frames) if f["frame_id"] == first), 0)
    snaps = [snapshot(i) for i in range(len(frames))]   # rebuilt each run so approvals show up
    components.html(player_html(cfg, snaps, start_index=max(start - 3, 0), alerts=map_alerts(),
                                actions=map_actions()), height=720)


def frame_index_at(ts: str) -> int:
    """Index of the last snapshot at or before ts (alerts and actions are stamped with their snapshot's time)."""
    return next((n for n in range(len(frames) - 1, -1, -1) if frames[n]["ts"] <= ts), 0)


def map_alerts() -> list[dict]:
    pos = {f["frame_id"]: n for n, f in enumerate(frames)}
    return [{"n": pos.get(a["frame_id"], frame_index_at(a["ts"])), "t": hm(a["ts"]), "sev": a["severity"],
             "color": SEV.get(a["severity"], "#8a8a8a"), "title": a["title"], "message": a["message"]} for a in alerts]


def map_actions() -> list[dict]:
    return [{"n": frame_index_at(a.ts.isoformat(timespec="seconds")), "t": hm(a.ts), "name": a.name,
             "who": AUTONOMY[a.autonomy][0], "color": AUTONOMY[a.autonomy][1],
             "status": OUTCOME.get(a.status, a.status), "why": a.reason or a.alert_rule}
            for a in sorted(agent.planner.actions, key=lambda a: (a.ts, a.action_id))]


def page_history():
    status_strip()
    page_head("Action history", "Every action the agent took or asked for, newest first: what it did, whether it did "
                                "it on its own or needed you, why, and how it ended.")
    rows = action_history(agent)
    counts = {k: sum(1 for r in rows if r["who"] == v) for k, v in WHO.items()}
    k = st.columns(4)
    cards = [(len(rows), "actions in total"), (counts["auto"], "done by the drone on its own"),
             (counts["notify"], "messages sent"), (counts["approval"], "needed a person")]
    for col, (v, label) in zip(k, cards):
        col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{label}</div></div>",
                     unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns([3.2, 1.6, 1])
    who = c1.segmented_control("Who acted", ["All", *WHO.values()], default="All", label_visibility="collapsed")
    outcome = c2.selectbox("Outcome", ["Any outcome", *OUTCOME.values()], label_visibility="collapsed")
    shown = [r for r in rows if (who in (None, "All") or r["who"] == who)
             and (outcome == "Any outcome" or r["outcome"] == outcome)]
    df = pd.DataFrame(shown, columns=["time", "action", "who", "outcome", "why", "detail", "drone_mode", "incident",
                                      "decided_at"])
    c3.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"action_history_{source}.csv",
                       mime="text/csv", width="stretch")
    st.caption(f"Showing {len(shown)} of {len(rows)} actions. Approve or reject waiting ones on Overview or "
               "Incidents; the decision shows up here with its time.")
    st.dataframe(df, hide_index=True, width="stretch", height=520, column_config={
        "drone_mode": st.column_config.TextColumn("drone mode"),
        "decided_at": st.column_config.TextColumn("decided at")})


def incident_card(inc, ag=None, interactive=False):
    """One incident: headline, timeline, why the risk, what the agent did, what waits for a human."""
    ag = ag or agent
    with st.container(border=True):
        h1, h2 = st.columns([5, 1])
        h1.markdown(f"{badge(inc.severity, SEV[inc.severity])} <span class='meta'>&nbsp;#{inc.incident_id} · "
                    f"{hm(inc.start)}-{hm(inc.end)} · {inc.category} · {len(inc.alerts)} alert(s)</span>"
                    f"<div class='inc-title'>{escape(inc.title)}</div>", unsafe_allow_html=True)
        if inc.category == "security":
            h2.markdown(f"<div class='risk' style='--c:{RISK[risk_level(inc.risk)]}'><div class='n'>{inc.risk}</div>"
                        f"<div class='meta'>RISK · {risk_level(inc.risk).upper()}</div></div>", unsafe_allow_html=True)
        a1, a2 = st.columns([1.1, 1], gap="large")
        with a1:
            steps = compress_timeline(inc.timeline)
            st.markdown("<div class='sec'>What happened</div><div class='tl'>" + "".join(
                f"<div class='s' style='--c:{SEV['critical'] if txt.startswith('ALERT') else '#555'}'>"
                f"<b>{hm(t0) if hm(t0) == hm(t1) else hm(t0) + '–' + hm(t1)}</b> &nbsp;"
                f"{escape(txt.replace('ALERT ', 'Alert: '))}{f' <span class=meta>×{n}</span>' if n > 1 else ''}</div>"
                for t0, t1, txt, n in steps) + "</div>", unsafe_allow_html=True)
            prof = ag.threat.profiles.get(inc.entity_id) if inc.entity_id else None
            if prof and prof.evidence and inc.category == "security":
                with st.expander(f"Why is the risk {inc.risk}?"):
                    st.markdown("\n".join(f"- `+{e.points:g}` {e.reason} · {hm(e.ts)}" for e in prof.evidence))
        with a2:
            acts = actions_for(ag, inc)
            done = [a for a in acts if a.status != "pending"]
            todo = [a for a in acts if a.status == "pending"]
            same: dict[tuple, list] = {}   # a grouped incident repeats the same action per car / person
            for a in done:
                same.setdefault((a.name, a.autonomy, a.status, a.detail), []).append(a)
            st.markdown("<div class='sec'>What the agent did</div>" + ("".join(action_html(v[0], len(v)) for v in same.values())
                        or "<div class='meta'>Nothing yet.</div>"), unsafe_allow_html=True)
            if todo:
                st.markdown("<div class='sec'>Needs your decision</div>", unsafe_allow_html=True)
                for a in todo:
                    if interactive:
                        decision_buttons(a, "in")
                    else:
                        st.markdown(action_html(a), unsafe_allow_html=True)


def page_incidents():
    status_strip()
    page_head("Incidents", f"{len(alerts)} alerts grouped into {len(incidents)} incidents: one story per intruder, "
                           "vehicle, hazard or drone problem, ranked by how serious it is.")
    c1, c2 = st.columns([3, 1])
    show = c1.segmented_control("Show", ["All", "Security", "Drone safety"], default="All",
                                label_visibility="collapsed")
    skey = f"summary::{source}"
    if skey not in st.session_state:  # shared with the Overview banner: one AI call per footage per visit
        st.session_state[skey] = summarize_ex(agent.index, client, text_model())
    data, fname, mime = report_file(build_report(agent, SOURCES[source], SOURCES[source],
                                                 summary=st.session_state[skey]), f"incident_report_{source}")
    c2.download_button("Download incident report", data, file_name=fname, mime=mime, width="stretch")
    for inc in incidents:
        if show == "Security" and inc.category != "security" or show == "Drone safety" and inc.category != "safety":
            continue
        incident_card(inc, interactive=True)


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
        known = (f"{badge('known', '#46a758')} <span class='meta'>{escape(e['known_name'] or '')}</span>"
                 if e["known"] else badge("unknown", "#8a8a8a"))
        visits = "<br>".join(f"{hm(s) if hm(s) == hm(t) else hm(s) + '-' + hm(t)} · "
                             f"{', '.join(cfg.zone_name(z) for z in zs)}" for s, t, zs in e["episode_log"])
        entered = f" · entered {e['entries']}×" if e["entries"] else ""
        with cols[n % 3]:
            st.markdown(f"<div class='card'><div class='ent'><span class='big'>{escape(e['label'])}</span>"
                        f"<span class='score' style='--c:{c}'>{score}</span></div>"
                        f"<div class='gap'>{known}</div><div class='bar'><div style='width:{max(score, 2)}%;"
                        f"background:{c}'></div></div><div class='meta'>{e['episodes']} visit(s){entered}</div>"
                        f"<div class='story gap'>{visits}</div></div>",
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
            layers.append(alt.Chart(adf).mark_rule(strokeDash=[4, 3], opacity=.6, color="#e5484d").encode(
                x="time:T", tooltip=[alt.Tooltip("time:T", format="%H:%M"), "severity", "message"]))
        st.markdown("<div class='sec'>What was seen where · dashed red line = alert</div>", unsafe_allow_html=True)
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
        st.markdown("<div class='sec'>How worry built up · each step is one piece of evidence</div>", unsafe_allow_html=True)
        st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line(point=True, interpolate="step-after").encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")),
            y=alt.Y("risk:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("who:N", scale=alt.Scale(range=CHART_COLORS), legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("time:T", format="%H:%M"), "who", "risk"]).properties(height=210), width="stretch")
    fdf = pd.DataFrame(frames)
    fdf["time"] = pd.to_datetime(fdf["ts"])
    tel = fdf.melt(id_vars=["time"], value_vars=["battery_pct", "altitude_m", "wind_mps"], var_name="metric",
                   value_name="value").dropna()
    if not tel.empty:
        st.markdown("<div class='sec'>Drone health · battery %, altitude m, wind m/s (only what this drone reports)</div>", unsafe_allow_html=True)
        st.altair_chart(alt.Chart(tel).mark_line().encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("value:Q", title=None),
            color=alt.Color("metric:N", scale=alt.Scale(range=CHART_COLORS), legend=alt.Legend(orient="top", title=None)),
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
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fillcolor="#1a1a1a"
  color="#333333" fontcolor="#e6e6e6" fontname="Helvetica" fontsize=11]; edge [color="#d95b28"];
  a [label="Docked drone\\nlive video + full telemetry"]; b [label="Older DJI drone\\nMP4 + .SRT flight file"];
  c [label="Any drone\\nvideo + CSV flight log"]; d [label="Any camera\\nvideo / RTSP only"];
  ad [label="Adapter layer\\nnormalise to Frame + Telemetry\\nmissing fields = None" fillcolor="#2a1d17"];
  ag [label="Same agent\\nperceive → remember → reason → act" fillcolor="#2a1d17"];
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
        col.markdown(f"<div class='card'><div class='big'>{escape(prof['name'])}</div>"
                     f"<div class='story'>{escape(prof['inputs'])}</div>"
                     f"<div class='meta gap'>{escape(prof['how'])}</div></div>",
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
        st.success(f"Processed: {len(res.detections)} thing(s) seen, {len(res.alerts)} alert(s), "
                   f"{len(res.actions)} action(s).")
        out = "<div class='sec'>What it saw</div>" + "".join(
            f"<div class='line'>{escape(l.message)}</div>" for l in res.logs)
        if res.alerts:
            out += "<div class='sec'>Alerts</div>" + "".join(alert_html(
                {"ts": a.ts.isoformat(), "severity": a.severity, "title": a.title, "message": a.message,
                 "recommendation": a.recommendation}) for a in res.alerts)
        if res.actions:
            out += "<div class='sec'>What the agent did</div>" + "".join(action_html(a) for a in res.actions)
        st.markdown(out, unsafe_allow_html=True)
        st.session_state.pop(f"summary::{source}", None)


def page_process():
    status_strip()
    page_head("How it was built", "How I steered the AI coding assistant: what I asked for at each step, why, "
                                  "what I caught, and what I decided.")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fillcolor="#1a1a1a"
  color="#333333" fontcolor="#e6e6e6" fontname="Helvetica" fontsize=11]; edge [color="#d95b28"];
  f [label="Frame + telemetry\\n(any drone, via adapters)"]; p [label="Perceive\\nrules or vision LLM → JSON"];
  m [label="Remember\\nre-ID, visits, dwell"]; r [label="Reason\\nrules + threat score"];
  a [label="Act\\nAUTO / NEEDS YOU / NOTIFY"]; e [label="Explain\\nincidents, Q&A, index"];
  f -> p -> m -> r -> a -> e; }""", width="stretch")
    doc = ROOT / "docs" / "PROMPTS.md"
    if doc.exists():
        st.markdown(doc.read_text(encoding="utf-8"))
    else:
        st.info("docs/PROMPTS.md not found.")


def page_footage():
    status_strip()
    page_head("Footage", "A real night drone clip and an AI-generated test clip, the keyframes the agent picked "
                         "from them, and what the vision model said about each one. Below, try your own clip.")
    real_clips_section(cfg, lambda inc, ag: incident_card(inc, ag), client, text_model())
    st.markdown("<div class='sec'>Try your own clip</div>", unsafe_allow_html=True)
    upload_section(cfg, client, vision_model(), alert_html, lambda inc, ag: incident_card(inc, ag), text_model())


pg = st.navigation({
    "Monitor": [st.Page(page_overview, title="Overview", icon=":material/space_dashboard:", default=True),
                st.Page(page_live, title="Live map", icon=":material/map:"),
                st.Page(page_incidents, title=f"Incidents ({len(incidents)})", icon=":material/report:"),
                st.Page(page_history, title="Action history", icon=":material/history:")],
    "Investigate": [st.Page(page_footage, title="Footage & upload", icon=":material/videocam:"),
                    st.Page(page_search, title="Search footage", icon=":material/search:"),
                    st.Page(page_entities, title="People & vehicles", icon=":material/group:"),
                    st.Page(page_activity, title="Activity", icon=":material/monitoring:")],
    "System": [st.Page(page_sources, title="Drone sources", icon=":material/satellite_alt:"),
               st.Page(page_drill, title="Run a drill", icon=":material/science:"),
               st.Page(page_process, title="How it was built", icon=":material/build:")],
})

with st.sidebar:
    st.caption(f"AI model: **{text_model()}** · {client.key_count} key(s), switches key when one runs out of quota"
               if client else "AI model: off · rule-based fallback is answering")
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
