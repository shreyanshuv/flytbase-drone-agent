"""Simulated 22-hour day of drone telemetry + text-described video frames.

The script is written as a story so that each rule and each piece of memory is exercised:
a resident's truck that enters twice, a delivery, a car that keeps circling, a guard who
should NOT trigger loitering, a person who loiters at midnight and later climbs the fence,
smoke near the garage, a gate left open, and telemetry problems (battery, altitude, wind).
"""
from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

from .config import PropertyConfig
from .models import Detection, Frame, Telemetry

DAY_START = datetime(2026, 12, 14, 6, 0)

# (clock, zone the camera points at, description, telemetry overrides)
SCRIPT: list[tuple[str, str, str, dict]] = [
    ("06:00", "dock", "Drone launched from dock; property quiet", {}),
    ("07:45", "main_gate", "Blue Ford F150 pickup truck entering through main gate", {}),
    ("07:46", "driveway", "Blue Ford F150 pickup truck moving along driveway", {}),
    ("07:48", "garage", "Blue Ford F150 pickup truck parked at garage; man in grey jacket walking to house", {}),
    ("08:10", "main_gate", "White Honda City sedan exiting through main gate", {}),
    ("09:30", "main_gate", "White delivery van stopped at main gate; person in brown uniform carrying package", {}),
    ("09:34", "main_gate", "White delivery van exiting main gate", {}),
    ("10:15", "backyard", "Dog running in backyard", {}),
    ("12:00", "garage", "Blue Ford F150 truck parked at garage", {}),
    ("13:05", "main_gate", "Red Maruti Swift hatchback slowing near main gate", {}),
    ("13:40", "perimeter_north", "Red Maruti Swift hatchback parked along north perimeter road", {}),
    ("14:10", "main_gate", "Blue Ford F150 pickup truck exiting through main gate", {}),
    ("15:40", "main_gate", "Main gate clear, no activity", {"battery_pct": 22}),
    ("15:42", "driveway", "Driveway clear, drone heading back to dock", {"battery_pct": 14}),
    ("15:50", "dock", "Drone docked for charging", {"battery_pct": 15, "altitude_m": 0}),
    ("16:30", "garage", "Garage roof clear", {"altitude_m": 72}),
    ("17:20", "main_gate", "Red Maruti Swift hatchback passing main gate slowly", {}),
    ("18:20", "main_gate", "Blue Ford F150 pickup truck entering through main gate", {}),
    ("18:22", "garage", "Blue Ford F150 pickup truck parked at garage", {}),
    ("19:00", "main_gate", "Main gate clear, trees swaying strongly", {"wind_mps": 12.5}),
    ("21:30", "main_gate", "Security guard in uniform patrolling main gate", {}),
    ("21:40", "main_gate", "Security guard in uniform standing at main gate", {}),
    ("21:50", "main_gate", "Security guard in uniform standing at main gate", {}),
    ("22:40", "main_gate", "Black SUV with tinted windows stopped at main gate, engine running", {}),
    ("22:47", "main_gate", "Black SUV exiting, driving away from main gate", {}),
    ("23:50", "main_gate", "Person in black hoodie standing near main gate", {}),
    ("23:53", "main_gate", "Person in black hoodie standing near main gate, looking at gate lock", {}),
    ("23:56", "main_gate", "Person in black hoodie walking along main gate", {}),
    ("00:01", "main_gate", "Person in black hoodie standing near main gate", {}),
    ("00:04", "main_gate", "Main gate clear, no activity", {}),
    ("01:30", "perimeter_north", "Person in black hoodie climbing north perimeter fence", {}),
    ("01:32", "backyard", "Person in black hoodie walking in backyard", {}),
    ("01:40", "backyard", "Backyard clear, no activity", {}),
    ("03:10", "garage", "Smoke rising near garage", {}),
    ("03:40", "main_gate", "Main gate open, no one present", {}),
    ("04:00", "dock", "Drone returned to dock", {"altitude_m": 0}),
]

PATROL_ZONES = ["main_gate", "driveway", "garage", "backyard", "perimeter_north"]
PATROL_TEXT = {"main_gate": "Main gate clear, no activity", "driveway": "Driveway clear, no activity",
               "garage": "Garage clear, no activity", "backyard": "Backyard clear, no activity",
               "perimeter_north": "North perimeter fence intact, no activity"}


def _clock_to_ts(clock: str, day_start: datetime = DAY_START) -> datetime:
    h, m = (int(x) for x in clock.split(":"))
    ts = day_start.replace(hour=h, minute=m)
    return ts + timedelta(days=1) if ts < day_start else ts


def _battery(ts: datetime) -> float:
    """Sawtooth: 45-minute patrol sorties with a dock recharge in between."""
    minutes = (ts - DAY_START).total_seconds() / 60
    return round(100 - (minutes % 45) * 1.5, 1)


def generate_feed(cfg: PropertyConfig, patrol_every_min: int = 20, seed: int = 7) -> list[Frame]:
    rng = random.Random(seed)
    scripted = [(_clock_to_ts(c), zone, text, ov) for c, zone, text, ov in SCRIPT]
    times = [s[0] for s in scripted]
    end = max(times)

    # fill quiet periods with routine patrol frames, skipping anything near a scripted event
    rows = list(scripted)
    t, i = DAY_START, 0
    while t <= end:
        if all(abs((t - s).total_seconds()) > 15 * 60 for s in times):
            zone = PATROL_ZONES[i % len(PATROL_ZONES)]
            rows.append((t, zone, PATROL_TEXT[zone], {}))
            i += 1
        t += timedelta(minutes=patrol_every_min)
    rows.sort(key=lambda r: r[0])

    frames = []
    for n, (ts, zone, text, ov) in enumerate(rows, start=1):
        z = cfg.zones[zone]
        tel = Telemetry(
            ts=ts, zone=zone,
            lat=round(z["lat"] + rng.uniform(-0.00004, 0.00004), 6),
            lon=round(z["lon"] + rng.uniform(-0.00004, 0.00004), 6),
            altitude_m=ov.get("altitude_m", round(35 + 3 * math.sin(n), 1)),
            battery_pct=ov.get("battery_pct", _battery(ts)),
            wind_mps=ov.get("wind_mps", round(rng.uniform(1.5, 5.0), 1)),
            heading_deg=round(rng.uniform(0, 359), 0),
        )
        frames.append(Frame(frame_id=n, ts=ts, description=text, telemetry=tel))
    return frames


# ---------- JSON feed IO (simulated or VLM-processed video) ----------
def frame_to_dict(f: Frame) -> dict:
    t = f.telemetry
    d = {"frame_id": f.frame_id, "ts": f.ts.isoformat(timespec="seconds"), "description": f.description,
         "source": f.source, "image_path": f.image_path,
         "telemetry": {"zone": t.zone, "lat": t.lat, "lon": t.lon, "altitude_m": t.altitude_m,
                       "battery_pct": t.battery_pct, "wind_mps": t.wind_mps, "heading_deg": t.heading_deg}}
    if f.detections is not None:
        d["detections"] = [det.to_dict() for det in f.detections]
    return d


def frame_from_dict(d: dict) -> Frame:
    ts = datetime.fromisoformat(d["ts"])
    tel = Telemetry(ts=ts, **d["telemetry"])
    dets = None
    if "detections" in d:
        dets = [Detection(**{k: v for k, v in det.items() if k != "entity_id"}) for det in d["detections"]]
    return Frame(frame_id=d["frame_id"], ts=ts, description=d["description"], telemetry=tel,
                 source=d.get("source", "simulated"), image_path=d.get("image_path"), detections=dets)


def save_feed(frames: list[Frame], path: str | Path) -> None:
    Path(path).write_text(json.dumps([frame_to_dict(f) for f in frames], indent=2), encoding="utf-8")


def load_feed(path: str | Path) -> list[Frame]:
    return [frame_from_dict(d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def feed_as_text(frames: list[Frame], cfg: PropertyConfig) -> str:
    """The plain format from the brief: 'Frame 1: ...' and 'Time 00:01, location: gate'."""
    lines = []
    for f in frames:
        t = f.telemetry
        lines.append(f"Frame {f.frame_id}: {f.description}")
        lines.append(f"  Time {f.ts:%H:%M}, location: {cfg.zone_name(t.zone)}, alt {t.altitude_m} m, "
                     f"battery {t.battery_pct}%, wind {t.wind_mps} m/s")
    return "\n".join(lines)


def load_legacy_demo(cfg: PropertyConfig) -> list[Frame]:
    """Legacy DJI drone: SRT flight file + frame captions, normalised by the adapter layer."""
    from .adapters import frames_from_observations, parse_dji_srt   # local import keeps simulator standalone

    base = Path(__file__).resolve().parent.parent / "data" / "samples"
    track = parse_dji_srt((base / "legacy_dji_patrol.SRT").read_text(encoding="utf-8"))
    obs = json.loads((base / "legacy_dji_patrol_frames.json").read_text(encoding="utf-8"))
    start = track.points[0].ts or DAY_START
    return frames_from_observations(obs, cfg, track=track, start=start, source="legacy_dji")
