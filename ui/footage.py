"""Footage page: the night clips the agent analysed (one real, one AI-generated test clip), and an upload box to run the agent on your own clip.

Upload pipeline (same agent as everywhere else):
  sample frames -> keep scene changes -> describe each keyframe -> rules -> incidents -> report
"Describe" is the vision AI when a key is configured (capped per upload to protect free quotas),
otherwise an offline scan (fire at night by colour, moving figures by motion), and the page says so.
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, time as dtime
from html import escape
from pathlib import Path
from typing import Callable

import cv2
import streamlit as st

from drone_agent.adapters import frames_from_observations
from drone_agent.config import ROOT, PropertyConfig
from drone_agent.cv_perception import OfflineVision, clip_is_dark
from drone_agent.perception import LLMPerception
from drone_agent.pipeline import SecurityAgent
from drone_agent.llm import get_client
from drone_agent.qa import summarize_ex
from drone_agent.report import build_report
from drone_agent.report_pdf import report_file
from drone_agent.simulator import load_feed
from video.process_video import sample_keyframes

CLIPS_INDEX = ROOT / "data" / "clips" / "index.json"
MAX_SECONDS = 90          # longer clips are refused: cost and wait time grow with length
MAX_AI_FRAMES = 12        # hard cap on vision calls per upload (free tiers allow ~20 a day)
AUTO = "auto"             # zone picked from the scene by the vision AI
DAY_START, NIGHT_START = dtime(14, 0), dtime(23, 50)


def _keyframe_grid(frames: list[dict], cols: int = 4) -> None:
    grid = st.columns(cols)
    for n, f in enumerate(frames):
        with grid[n % cols]:
            img = f.get("image_path")
            path = Path(img) if img and Path(img).is_absolute() else ROOT / (img or "")
            if img and path.exists():
                st.image(str(path))
            st.markdown(f"<div class='meta'>{escape(f['when'])}</div>"
                        f"<div class='kf'>{escape(f['description'])}</div>", unsafe_allow_html=True)


def _clip_agent(feed_path: str, cfg: PropertyConfig) -> SecurityAgent:
    # Not cached on purpose: 8-13 frames take milliseconds, and a cached agent would outlive a code update.
    agent = SecurityAgent(cfg)
    agent.run(load_feed(ROOT / feed_path))
    return agent


@st.cache_data(ttl=3600, show_spinner=False)
def _clip_summary(feed_path: str, use_ai: bool, model: str) -> tuple[str, str]:
    """Cached across visitors for an hour: the clips never change, so one AI call per clip is enough."""
    agent = _clip_agent(feed_path, PropertyConfig.load())
    return summarize_ex(agent.index, get_client() if use_ai else None, model)


def _clip_incidents(clip: dict, cfg: PropertyConfig, incident_card: Callable, client, model: str) -> None:
    agent = _clip_agent(clip["feed"], cfg)
    incidents = agent.incidents()
    worst = incidents[0].severity if incidents else "low"
    head = f"{len(incidents)} incident(s) from this clip" if incidents else "No incidents in this clip"
    summary, by = _clip_summary(clip["feed"], client is not None, model)
    report = build_report(agent, clip["title"], f"{'AI-generated test clip' if clip.get('ai_generated') else 'real drone clip'}, described by {clip['model']}", summary=(summary, by))
    a, b = st.columns([2.2, 1], gap="large", vertical_alignment="center")
    a.markdown(f"<div class='banner' style='--c:var(--sev-{worst})'><div class='t'>{head}</div>"
               f"<div class='s'>{escape(summary)}</div><div class='meta'>Summary by {escape(by)}</div></div>",
               unsafe_allow_html=True)
    data, fname, mime = report_file(report, f"incident_report_{clip['name']}")
    b.download_button("Download report", data, file_name=fname, mime=mime, type="primary", width="stretch",
                      key=f"rep_{clip['name']}")
    with st.expander(f"Incidents ({len(incidents)}): what happened, what the drone did, what waits for you"):
        for inc in incidents:
            incident_card(inc, agent)


def real_clips_section(cfg: PropertyConfig, incident_card: Callable, client=None, model: str = "") -> None:
    if not CLIPS_INDEX.exists():
        st.caption("No real clips processed yet.")
        return
    for clip in json.loads(CLIPS_INDEX.read_text(encoding="utf-8")):
        tag = " · <span style='color:var(--sev-medium)'>AI-generated test clip</span>" if clip.get("ai_generated") else " · real drone footage"
        st.markdown(f"<div class='sec'>{escape(clip['title'])}{tag}</div>", unsafe_allow_html=True)
        left, right = st.columns([1.1, 1], gap="large")
        video = ROOT / "data" / "clips" / clip["file"]
        if video.exists():
            left.video(str(video), loop=True, muted=True, start_time=clip.get("start_s", 0))
        left.caption(clip["caption"])
        feed = json.loads((ROOT / clip["feed"]).read_text(encoding="utf-8"))
        with right:
            st.markdown(f"<div class='meta'>{len(feed)} keyframes · described by {escape(clip['model'])}</div>",
                        unsafe_allow_html=True)
            with st.container(height=360, border=False):
                _keyframe_grid([{"image_path": f.get("image_path"), "description": f["description"],
                                 "when": datetime.fromisoformat(f["ts"]).strftime("%H:%M:%S")} for f in feed], cols=2)
        _clip_incidents(clip, cfg, incident_card, client, model)


def _clip_seconds(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frames / fps


def _analyse(path: Path, zone: str, start: datetime, cfg: PropertyConfig, client, model: str,
             text_model: str = "") -> dict:
    seconds = _clip_seconds(path)
    if seconds <= 0:
        return {"error": "Could not read this video. Try an MP4 (H.264)."}
    if seconds > MAX_SECONDS:
        return {"error": f"Clip is {seconds:.0f} s long. Please trim it to {MAX_SECONDS} s or less."}

    kept, sampled = sample_keyframes(str(path), path.parent / "frames", every_s=0.5, max_gap_s=2.0)
    notes = []
    if client and len(kept) > MAX_AI_FRAMES:
        notes.append(f"Only the first {MAX_AI_FRAMES} of {len(kept)} keyframes are analysed, to protect the AI quota.")
        kept = kept[:MAX_AI_FRAMES]

    offline = OfflineVision(cfg)
    offline_zone = zone if zone in cfg.zones else next(iter(cfg.zones))   # offline cannot read the scene
    vision = LLMPerception(cfg, client, model) if client else offline
    used = model if client else offline.name
    observations = []
    for t, img, _change in kept:
        try:
            desc, dets = (offline.describe_moment(path, t, offline_zone) if vision is offline
                          else vision.describe_image(img, zone))
        except Exception as exc:  # quota / network: finish the clip offline and say so
            notes.append(f"The vision AI stopped ({type(exc).__name__}); the rest was scanned offline.")
            vision, used = offline, f"{model} + {offline.name}"
            desc, dets = offline.describe_moment(path, t, offline_zone)
        observations.append({"t": t, "description": desc, "image_path": str(img), "detections": dets})

    frames = frames_from_observations(observations, cfg, track=None, start=start, source="upload",
                                      default_zone=offline_zone)
    agent = SecurityAgent(cfg)
    agent.run(frames)
    # summary + report built once here: re-running them on every page refresh would spend AI quota
    summary, summary_by = summarize_ex(agent.index, client, text_model or model)
    report = build_report(agent, path.name, f"uploaded clip, described by {used}", summary=(summary, summary_by))
    return {"summary": summary, "summary_by": summary_by, "report": report, "seconds": seconds, "sampled": sampled, "kept": len(kept), "notes": notes, "agent": agent, "used": used,
            "frames": [{"image_path": f.image_path, "description": f.description, "when": f.ts.strftime("%H:%M:%S")}
                       for f in frames]}


def _render_result(res: dict, client, model: str, alert_html: Callable[[dict], str],
                   incident_card: Callable) -> None:
    if res.get("error"):
        st.error(res["error"])
        return
    agent = res["agent"]
    saved = 100 * (1 - res["kept"] / max(res["sampled"], 1))
    incidents = agent.incidents()
    worst = incidents[0].severity if incidents else "low"
    head = f"{len(incidents)} incident(s) found" if incidents else "No incidents: nothing broke a rule"
    st.markdown(f"<div class='banner' style='--c:var(--sev-{worst})'><div class='t'>{head}</div>"
                f"<div class='s'>{escape(res['summary'])}</div></div>", unsafe_allow_html=True)
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        st.video(res["video"])
    with b:
        st.markdown(f"<div class='sec'>How it was processed</div>"
                    f"<div class='kv'><span>Clip</span><b>{escape(res['name'])} · {res['seconds']:.0f} s</b></div>"
                    f"<div class='kv'><span>Frames checked</span><b>{res['sampled']}</b></div>"
                    f"<div class='kv'><span>Keyframes kept</span><b>{res['kept']} ({saved:.0f}% fewer)</b></div>"
                    f"<div class='kv'><span>Described by</span><b>{escape(res['used'])}</b></div>"
                    f"<div class='kv'><span>Camera zone</span><b>{escape(res.get('zone_note', '-'))}</b></div>"
                    f"<div class='kv'><span>Clock</span><b>{escape(res.get('time_note', '-'))}</b></div>"
                    f"<div class='kv'><span>Decided by</span><b>fixed rules (property.json)</b></div>"
                    f"<div class='kv'><span>Summary by</span><b>{escape(res.get('summary_by', '-'))}</b></div>",
                    unsafe_allow_html=True)
        for note in res["notes"]:
            st.caption(note)
        data, fname, mime = report_file(res["report"], "incident_report")
        st.download_button("Download incident report", data, file_name=fname, mime=mime, type="primary",
                           width="stretch")
    if incidents:
        st.markdown("<div class='sec'>Incidents</div>", unsafe_allow_html=True)
        for inc in incidents:
            incident_card(inc, agent)
    st.markdown("<div class='sec'>Keyframes and what was seen</div>", unsafe_allow_html=True)
    _keyframe_grid(res["frames"])
    with st.expander("Read the full incident report"):
        st.markdown(res["report"])


def upload_section(cfg: PropertyConfig, client, model: str, alert_html: Callable[[dict], str],
                   incident_card: Callable, text_model: str = "") -> None:
    how = ("Each keyframe is described by the vision AI, then the same rules decide." if client else
           "No AI key on this demo, so keyframes get an offline scan: fire at night by colour, and moving "
           "figures by motion (shown as unidentified). Telling people, animals and vehicles apart needs the vision AI.")
    st.caption(f"Upload a drone clip and the agent processes it end to end: sampling, description, rules, "
               f"incidents and a downloadable report. {how}")
    up = st.file_uploader("Drone clip (MP4 / MOV, up to 90 s)", type=["mp4", "mov", "m4v", "webm", "avi"])
    c1, c2, c3 = st.columns([1, 1, 1])
    zones = list(cfg.zones)
    restricted = [z for z in zones if cfg.zone_flag(z, "restricted_at_night")]
    auto_label = "Auto (AI reads scene)" if client else f"Auto → {cfg.zone_name(zones[0])}"
    zone = c1.selectbox("Where is the camera pointed?", [AUTO] + zones, key="up_zone",
                        format_func=lambda z: auto_label if z == AUTO else
                        cfg.zone_name(z) + (" · alerts on anyone at night" if z in restricted else ""),
                        help="Zones marked 'alerts on anyone at night' raise a night intrusion for any unidentified "
                             "person after 22:00. Anywhere else a stranger at night is still flagged (medium), and "
                             "suspicious behaviour (break-in, weapon, fighting...) is flagged at any hour.")
    when = c2.time_input("Clock time of the first frame (empty = guess from light)", value=None, key="up_time")
    c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    go = c3.button("Analyse clip", type="primary", width="stretch", disabled=up is None)
    if up and go:
        work = Path(tempfile.mkdtemp(prefix="upload_"))
        path = work / f"clip{Path(up.name).suffix.lower()}"
        path.write_bytes(up.getvalue())
        if when is None:
            dark = clip_is_dark(path)
            when = NIGHT_START if dark else DAY_START
            time_note = f"{when:%H:%M} (guessed: {'dark' if dark else 'daylight'} footage)"
        else:
            time_note = f"{when:%H:%M} (as entered)"
        zone_note = (("read from the scene by the AI" if client else f"{cfg.zone_name(zones[0])} (no AI to read it)")
                     if zone == AUTO else cfg.zone_name(zone))
        start = datetime.combine(datetime(2026, 12, 14).date(), when)
        with st.spinner("Sampling frames, describing keyframes, running the rules..."):
            st.session_state["upload_result"] = {**_analyse(path, zone, start, cfg, client, model, text_model),
                                                 "video": str(path), "name": up.name,
                                                 "zone_note": zone_note, "time_note": time_note}
    res = st.session_state.get("upload_result")
    if res:
        _render_result(res, client, model, alert_html, incident_card)
