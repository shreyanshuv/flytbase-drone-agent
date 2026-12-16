"""Footage page: the real night clips the agent analysed, and an upload box to run the agent on your own clip.

Upload pipeline (same agent as everywhere else):
  sample frames -> keep scene changes -> describe each keyframe -> rules -> incidents -> report
"Describe" is the vision AI when a key is configured (capped per upload to protect free quotas),
otherwise an offline colour scan that can only find fire, and the page says so.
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
from drone_agent.cv_perception import OfflineVision
from drone_agent.perception import LLMPerception
from drone_agent.pipeline import SecurityAgent
from drone_agent.report import build_report
from video.process_video import sample_keyframes

CLIPS_INDEX = ROOT / "data" / "clips" / "index.json"
MAX_SECONDS = 90          # longer clips are refused: cost and wait time grow with length
MAX_AI_FRAMES = 12        # hard cap on vision calls per upload (free tiers allow ~20 a day)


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


def real_clips_section() -> None:
    if not CLIPS_INDEX.exists():
        st.caption("No real clips processed yet.")
        return
    for clip in json.loads(CLIPS_INDEX.read_text(encoding="utf-8")):
        st.markdown(f"<div class='sec'>{escape(clip['title'])}</div>", unsafe_allow_html=True)
        left, right = st.columns([1.1, 1], gap="large")
        video = ROOT / "data" / "clips" / clip["file"]
        if video.exists():
            left.video(str(video), loop=True, muted=True)
        left.caption(clip["caption"])
        feed = json.loads((ROOT / clip["feed"]).read_text(encoding="utf-8"))
        with right:
            st.markdown(f"<div class='meta'>{len(feed)} keyframes · described by {escape(clip['model'])}</div>",
                        unsafe_allow_html=True)
            with st.container(height=360, border=False):
                _keyframe_grid([{"image_path": f.get("image_path"), "description": f["description"],
                                 "when": datetime.fromisoformat(f["ts"]).strftime("%H:%M:%S")} for f in feed], cols=2)


def _clip_seconds(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frames / fps


def _analyse(path: Path, zone: str, start: datetime, cfg: PropertyConfig, client, model: str) -> dict:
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
    vision = LLMPerception(cfg, client, model) if client else offline
    used = model if client else offline.name
    observations = []
    for t, img, _change in kept:
        try:
            desc, dets = vision.describe_image(img, zone)
        except Exception as exc:  # quota / network: finish the clip offline and say so
            notes.append(f"The vision AI stopped ({type(exc).__name__}); the rest was scanned offline (fire only).")
            vision, used = offline, f"{model} + {offline.name}"
            desc, dets = vision.describe_image(img, zone)
        observations.append({"t": t, "description": desc, "image_path": str(img), "detections": dets})

    frames = frames_from_observations(observations, cfg, track=None, start=start, source="upload", default_zone=zone)
    agent = SecurityAgent(cfg)
    agent.run(frames)
    # summary + report built once here: re-running them on every page refresh would spend AI quota
    report = build_report(agent, path.name, f"uploaded clip, described by {used}", client, model)
    summary = report.split("## Summary\n", 1)[1].split("\n", 1)[0]
    return {"summary": summary, "report": report, "seconds": seconds, "sampled": sampled, "kept": len(kept), "notes": notes, "agent": agent, "used": used,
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
                    f"<div class='kv'><span>Decided by</span><b>fixed rules (property.json)</b></div>",
                    unsafe_allow_html=True)
        for note in res["notes"]:
            st.caption(note)
        st.download_button("Download incident report", res["report"], file_name="incident_report.md",
                           mime="text/markdown", type="primary", width="stretch")
    if incidents:
        st.markdown("<div class='sec'>Incidents</div>", unsafe_allow_html=True)
        for inc in incidents:
            incident_card(inc, agent)
    st.markdown("<div class='sec'>Keyframes and what was seen</div>", unsafe_allow_html=True)
    _keyframe_grid(res["frames"])
    with st.expander("Read the full incident report"):
        st.markdown(res["report"])


def upload_section(cfg: PropertyConfig, client, model: str, alert_html: Callable[[dict], str],
                   incident_card: Callable) -> None:
    how = ("Each keyframe is described by the vision AI, then the same rules decide." if client else
           "No AI key on this demo: keyframes get an offline colour scan that finds fire only. "
           "Add a key to recognise people and vehicles too.")
    st.caption(f"Upload a drone clip and the agent processes it end to end: sampling, description, rules, "
               f"incidents and a downloadable report. {how}")
    up = st.file_uploader("Drone clip (MP4 / MOV, up to 90 s)", type=["mp4", "mov", "m4v", "webm", "avi"])
    c1, c2, c3 = st.columns([1, 1, 1])
    zone = c1.selectbox("Where is the camera pointed?", list(cfg.zones), format_func=cfg.zone_name, key="up_zone")
    when = c2.time_input("Clock time of the first frame", value=dtime(23, 50), key="up_time")
    c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    go = c3.button("Analyse clip", type="primary", width="stretch", disabled=up is None)
    if up and go:
        work = Path(tempfile.mkdtemp(prefix="upload_"))
        path = work / f"clip{Path(up.name).suffix.lower()}"
        path.write_bytes(up.getvalue())
        start = datetime.combine(datetime(2026, 12, 14).date(), when)
        with st.spinner("Sampling frames, describing keyframes, running the rules..."):
            st.session_state["upload_result"] = {**_analyse(path, zone, start, cfg, client, model),
                                                 "video": str(path), "name": up.name}
    res = st.session_state.get("upload_result")
    if res:
        _render_result(res, client, model, alert_html, incident_card)
