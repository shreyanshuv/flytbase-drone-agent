"""Drone-agnostic ingestion: bring any drone's footage into the same agent.

A FlytBase-native docked drone streams video and full telemetry. Older or third-party drones
usually give you less: an MP4 from the SD card, maybe a DJI `.SRT` subtitle file with GPS and
altitude per frame, maybe a CSV flight log, sometimes nothing but the video.

Adapters normalise whatever exists into the canonical `Frame` + `Telemetry` the agent already
understands. Fields a source cannot provide stay None, and the rules that need them switch
off (graceful degradation) instead of the whole system refusing the drone.
"""
from __future__ import annotations

import bisect
import csv
import io
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .config import PropertyConfig
from .models import Detection, Frame, Telemetry


@dataclass
class TelemetryPoint:
    t: float                         # seconds from start of recording
    ts: datetime | None = None
    lat: float | None = None
    lon: float | None = None
    altitude_m: float | None = None
    battery_pct: float | None = None
    extra: dict = field(default_factory=dict)


class TelemetryTrack:
    def __init__(self, points: list[TelemetryPoint], source: str):
        self.points = sorted(points, key=lambda p: p.t)
        self.source = source
        self._ts = [p.t for p in self.points]

    def __len__(self) -> int:
        return len(self.points)

    def at(self, t: float) -> TelemetryPoint | None:
        """Nearest telemetry sample to video time t (seconds)."""
        if not self.points:
            return None
        i = bisect.bisect_left(self._ts, t)
        candidates = [self.points[j] for j in (i - 1, i) if 0 <= j < len(self.points)]
        return min(candidates, key=lambda p: abs(p.t - t))

    def capabilities(self) -> dict[str, bool]:
        return {
            "timestamps": any(p.ts for p in self.points),
            "gps": any(p.lat is not None for p in self.points),
            "altitude": any(p.altitude_m is not None for p in self.points),
            "battery": any(p.battery_pct is not None for p in self.points),
        }


# ---------------- DJI .SRT ----------------
_SRT_TIME = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->")
_SRT_DATETIME = re.compile(r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})")
_NUM = r"(-?\d+(?:\.\d+)?)"
_SRT_FIELDS = {
    "lat": re.compile(rf"\[latitude\s*:\s*{_NUM}\]", re.I),
    "lon": re.compile(rf"\[longitude\s*:\s*{_NUM}\]", re.I),
    "rel_alt": re.compile(rf"rel_alt\s*:\s*{_NUM}", re.I),
}
_SRT_GPS_OLD = re.compile(rf"GPS\s*\(\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\)", re.I)   # GPS(lon, lat, alt)
_SRT_BARO = re.compile(rf"BAROMETER\s*:\s*{_NUM}", re.I)


def parse_dji_srt(text: str) -> TelemetryTrack:
    """Parse DJI flight subtitles. Handles the bracketed format ([latitude: ..] [rel_alt: ..])
    and the older 'GPS(lon,lat,alt) BAROMETER:x' format."""
    points = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        m = _SRT_TIME.search(block)
        if not m:
            continue
        h, mi, s, ms = (int(x) for x in m.groups())
        p = TelemetryPoint(t=h * 3600 + mi * 60 + s + ms / 1000)
        dt = _SRT_DATETIME.search(block)
        if dt:
            p.ts = datetime.fromisoformat(dt.group(1).replace("T", " "))
        lat, lon, alt = (_SRT_FIELDS[k].search(block) for k in ("lat", "lon", "rel_alt"))
        if lat and lon:
            p.lat, p.lon = float(lat.group(1)), float(lon.group(1))
        if alt:
            p.altitude_m = float(alt.group(1))
        old = _SRT_GPS_OLD.search(block)
        if old and p.lat is None:
            p.lon, p.lat = float(old.group(1)), float(old.group(2))
        baro = _SRT_BARO.search(block)
        if baro and p.altitude_m is None:
            p.altitude_m = float(baro.group(1))
        points.append(p)
    return TelemetryTrack(points, "dji_srt")


# ---------------- CSV flight logs ----------------
CSV_ALIASES = {
    "time": ["time", "timestamp", "datetime", "date_time", "time(millisecond)", "offsettime", "t", "seconds"],
    "lat": ["latitude", "lat", "gps_lat"],
    "lon": ["longitude", "lon", "lng", "gps_lon", "gps_lng"],
    "alt": ["altitude", "alt", "altitude(m)", "height", "height(m)", "rel_alt", "relative_altitude"],
    "battery": ["battery", "battery_percent", "battery(%)", "battery_level", "battery_pct", "remaining"],
}


def parse_flight_csv(text: str) -> TelemetryTrack:
    """Generic CSV flight log (AirData-style exports, Mission Planner CSV, custom logs).
    Columns are matched by common names; missing columns stay None."""
    reader = csv.DictReader(io.StringIO(text))
    headers = {h.strip().lower(): h for h in (reader.fieldnames or [])}
    col = {k: next((headers[a] for a in aliases if a in headers), None) for k, aliases in CSV_ALIASES.items()}
    points, t0_num, t0_dt = [], None, None
    for row in reader:
        def num(key):
            c = col[key]
            try:
                return float(row[c]) if c and row[c] not in ("", None) else None
            except ValueError:
                return None
        raw_t = row.get(col["time"]) if col["time"] else None
        ts, t = None, float(len(points))
        if raw_t:
            try:
                value = float(raw_t)
                if "milli" in (col["time"] or "").lower():
                    value /= 1000
                t0_num = value if t0_num is None else t0_num
                t = value - t0_num
            except ValueError:
                ts = datetime.fromisoformat(raw_t.strip().replace("Z", ""))
                t0_dt = ts if t0_dt is None else t0_dt
                t = (ts - t0_dt).total_seconds()
        points.append(TelemetryPoint(t=t, ts=ts, lat=num("lat"), lon=num("lon"), altitude_m=num("alt"),
                                     battery_pct=num("battery")))
    return TelemetryTrack(points, "csv")


# ---------------- normalisation ----------------
def frames_from_observations(observations: list[dict], cfg: PropertyConfig, *, track: TelemetryTrack | None,
                             start: datetime, source: str, default_zone: str = "main_gate",
                             first_frame_id: int = 1) -> list[Frame]:
    """observations: [{"t": seconds, "description": str, "image_path": str|None, "detections": [...]|None}].

    Zone resolution, best first: GPS fix -> zone mentioned in the frame text -> camera's default zone.
    Time: the drone's own timestamp if it has one, else recording start + offset.
    """
    frames = []
    for n, ob in enumerate(sorted(observations, key=lambda o: o["t"])):
        p = track.at(ob["t"]) if track else None
        ts = (p.ts if p and p.ts else start + timedelta(seconds=ob["t"])).replace(microsecond=0)
        zone = (cfg.zone_for(p.lat, p.lon) if p else None) or cfg.match_zone(ob["description"]) or default_zone
        tel = Telemetry(ts=ts, zone=zone, lat=p.lat if p else None, lon=p.lon if p else None,
                        altitude_m=p.altitude_m if p else None, battery_pct=p.battery_pct if p else None)
        dets = ob.get("detections")
        if dets is not None:
            dets = [d if isinstance(d, Detection) else Detection(**{k: v for k, v in d.items() if k != "entity_id"})
                    for d in dets]
        frames.append(Frame(frame_id=first_frame_id + n, ts=ts, description=ob["description"], telemetry=tel,
                            source=source, image_path=ob.get("image_path"), detections=dets))
    return frames


# What each kind of source can feed into the agent. Shown on the Sources page.
SOURCE_PROFILES = {
    "native": {
        "name": "Docked drone (native integration)",
        "inputs": "Live video + full telemetry: GPS, altitude, battery, wind",
        "how": "Streams straight into the agent",
    },
    "legacy_dji": {
        "name": "Older / third-party DJI drone",
        "inputs": "Recorded MP4 + the .SRT flight file the drone writes next to it (GPS, altitude, time)",
        "how": "Upload after the flight, or pull from the SD card / cloud folder",
    },
    "csv_log": {
        "name": "Any drone with a flight log",
        "inputs": "Video + CSV flight log (AirData export, Mission Planner, custom)",
        "how": "Columns are matched by name; whatever exists is used",
    },
    "video_only": {
        "name": "Any drone or fixed camera (video only)",
        "inputs": "Video file or RTSP stream, no telemetry",
        "how": "Zone comes from the camera setting or what the AI sees in the frame",
    },
}

CAPABILITIES = [
    # (feature, needs) - "needs" are telemetry capabilities; empty = works from video alone
    ("Detect people, vehicles, hazards", []),
    ("Remember entities, count visits", []),
    ("Incidents, threat score, Q&A", []),
    ("Night-time rules", ["timestamps"]),
    ("Locate events on the property map", ["gps"]),
    ("Altitude ceiling + geofence safety", ["gps", "altitude"]),
    ("Low-battery safety", ["battery"]),
]
