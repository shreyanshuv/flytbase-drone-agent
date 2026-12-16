"""Footage page: the real night clips the agent analysed, and an upload box to try your own clip.

Upload always runs the free part (frame sampling + scene-change filter). The vision-AI part runs
only when an API key is configured, and is capped so one upload cannot use up a free-tier quota.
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
from drone_agent.perception import LLMPerception
from drone_agent.pipeline import SecurityAgent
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
                        f"<div style='font-size:.82rem;margin-bottom:.8rem'>{escape(f['description'])}</div>",
                        unsafe_allow_html=True)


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
            st.markdown(f"<div class='meta'>{len(feed)} keyframes sent to the vision model · described by "
                        f"{escape(clip['model'])}</div>", unsafe_allow_html=True)
            with st.container(height=360, border=False):
                _keyframe_grid([{"image_path": f.get("image_path"), "description": f["description"],
                                 "when": datetime.fromisoformat(f["ts"]).strftime("%H:%M:%S")} for f in feed], cols=2)


def _analyse(path: Path, zone: str, start: datetime, cfg: PropertyConfig, client, model: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    seconds = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    cap.release()
    if seconds <= 0:
        return {"error": "Could not read this video. Try an MP4 (H.264)."}
    if seconds > MAX_SECONDS:
        return {"error": f"Clip is {seconds:.0f} s long. Please trim it to {MAX_SECONDS} s or less."}

    kept, sampled = sample_keyframes(str(path), path.parent / "frames", every_s=0.5, max_gap_s=2.0)
    note = ""
    if len(kept) > MAX_AI_FRAMES:
        note = f"Only the first {MAX_AI_FRAMES} of {len(kept)} keyframes are analysed, to protect the free AI quota."
        kept = kept[:MAX_AI_FRAMES]

    perception = LLMPerception(cfg, client, model) if client else None
    observations = []
    for t, img, change in kept:
        desc, dets = f"Keyframe at {t:.1f}s (scene change {change:.2f})", None
        if perception:
            try:
                desc, dets = perception.describe_image(img, zone)
            except Exception as exc:  # quota / network: keep what we have, say why
                note = f"The AI stopped early ({type(exc).__name__}); showing the frames it finished."
                perception = None
        observations.append({"t": t, "description": desc, "image_path": str(img), "detections": dets})

    frames = frames_from_observations(observations, cfg, track=None, start=start, source="upload", default_zone=zone)
    agent = None
    if client and any(o["detections"] is not None for o in observations):
        agent = SecurityAgent(cfg)
        agent.run([f for f, o in zip(frames, observations) if o["detections"] is not None])
    return {"seconds": seconds, "sampled": sampled, "kept": len(kept), "note": note, "agent": agent,
            "frames": [{"image_path": f.image_path, "description": f.description, "when": f.ts.strftime("%H:%M:%S")}
                       for f in frames]}


def upload_section(cfg: PropertyConfig, client, model: str, alert_html: Callable[[dict], str]) -> None:
    if not client:
        st.caption("The public demo runs without an AI key, so an upload shows the frame-sampling step only "
                   "(which frames would be sent to the vision model). With a key configured, each keyframe is "
                   "described by the AI and run through the same rules.")
    up = st.file_uploader("Drop a drone clip (MP4 / MOV, up to 90 s)", type=["mp4", "mov", "m4v", "webm", "avi"])
    c1, c2 = st.columns(2)
    zone = c1.selectbox("Where is the camera pointed?", list(cfg.zones), format_func=cfg.zone_name, key="up_zone")
    when = c2.time_input("Clock time of the first frame", value=dtime(23, 50), key="up_time")
    if up and st.button("Analyse clip", type="primary"):
        work = Path(tempfile.mkdtemp(prefix="upload_"))
        path = work / f"clip{Path(up.name).suffix.lower()}"
        path.write_bytes(up.getvalue())
        start = datetime.combine(datetime(2026, 12, 14).date(), when)
        with st.spinner("Sampling frames" + (" and asking the vision model" if client else "") + "..."):
            st.session_state["upload_result"] = {**_analyse(path, zone, start, cfg, client, model),
                                                 "video": str(path), "name": up.name}
    res = st.session_state.get("upload_result")
    if not res:
        return
    if res.get("error"):
        st.error(res["error"])
        return
    st.video(res["video"])
    saved = 100 * (1 - res["kept"] / max(res["sampled"], 1))
    st.markdown(f"<div class='sec'>{escape(res['name'])} · {res['seconds']:.0f} s</div>"
                f"Checked <b>{res['sampled']}</b> frames, kept <b>{res['kept']}</b> keyframes "
                f"(<b>{saved:.0f}%</b> fewer vision calls).", unsafe_allow_html=True)
    if res["note"]:
        st.caption(res["note"])
    agent = res["agent"]
    if agent is not None:
        alerts = agent.index.alerts()
        st.markdown(f"<div class='sec'>What the agent raised · {len(alerts)} alert(s)</div>", unsafe_allow_html=True)
        st.markdown("".join(alert_html(a) for a in alerts) or "<div class='meta'>No alerts: nothing broke a rule.</div>",
                    unsafe_allow_html=True)
    st.markdown("<div class='sec'>Keyframes</div>", unsafe_allow_html=True)
    _keyframe_grid(res["frames"])
