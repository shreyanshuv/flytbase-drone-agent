"""Property configuration: zones, night hours, geofence, thresholds, known entities."""
from __future__ import annotations

import json
import re
from datetime import datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "property.json"


def _parse_clock(value: str) -> time:
    hours, minutes = (int(part) for part in value.split(":"))
    return time(hours, minutes)


class PropertyConfig:
    def __init__(self, raw: dict):
        self.raw = raw
        self.name: str = raw["property_name"]
        self.zones: dict = raw["zones"]
        self.night_start = _parse_clock(raw["night_hours"]["start"])
        self.night_end = _parse_clock(raw["night_hours"]["end"])
        self.geofence: dict = raw["geofence"]
        self.th: dict = raw["thresholds"]
        self.known_entities: list[dict] = raw.get("known_entities", [])
        beh = raw.get("behaviours", {})
        self.behaviour_severity: dict[str, str] = {a: sev for sev in ("high", "critical") for a in beh.get(sev, [])}
        self.dangerous_objects: set[str] = set(raw.get("dangerous_objects", []))
        self.hazard_types: dict[str, list[str]] = {k: v for k, v in raw.get("hazards", {}).items() if not k.startswith("_")}
        # alias -> zone_id, longest alias first so "main gate" beats "gate"
        pairs = [(alias.lower(), zone_id) for zone_id, z in self.zones.items() for alias in z.get("aliases", [])]
        self._aliases = sorted(pairs, key=lambda p: len(p[0]), reverse=True)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "PropertyConfig":
        with open(path or DEFAULT_CONFIG_PATH, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def hazard_title(self, category: str | None) -> str:
        cat = (category or "").lower()
        return next((title for title, words in self.hazard_types.items() if any(w in cat for w in words)), "Hazard")

    def is_night(self, ts: datetime) -> bool:
        t = ts.time()
        if self.night_start <= self.night_end:
            return self.night_start <= t < self.night_end
        return t >= self.night_start or t < self.night_end

    def zone_name(self, zone_id: str | None) -> str:
        if not zone_id:
            return "unknown area"
        return self.zones.get(zone_id, {}).get("name", zone_id.replace("_", " "))

    def zone_flag(self, zone_id: str | None, flag: str) -> bool:
        return bool(self.zones.get(zone_id or "", {}).get(flag, False))

    def match_zone(self, text: str) -> str | None:
        low = text.lower()
        for alias, zone_id in self._aliases:
            if re.search(rf"\b{re.escape(alias)}\b", low):
                return zone_id
        return None

    def zone_for(self, lat: float | None, lon: float | None, exclude=("dock",)) -> str | None:
        """Nearest zone centre to a GPS fix (for drones that report position but not a zone)."""
        if lat is None or lon is None:
            return None
        best, best_d = None, float("inf")
        for zone_id, z in self.zones.items():
            if zone_id in exclude:
                continue
            d = (z["lat"] - lat) ** 2 + ((z["lon"] - lon) * 0.95) ** 2   # cos(18.5 deg) ~ 0.95
            if d < best_d:
                best, best_d = zone_id, d
        return best

    def inside_geofence(self, lat: float, lon: float) -> bool:
        g = self.geofence
        return g["lat_min"] <= lat <= g["lat_max"] and g["lon_min"] <= lon <= g["lon_max"]
