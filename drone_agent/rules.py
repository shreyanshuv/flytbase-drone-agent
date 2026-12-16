"""Deterministic alert rules.

Design choice: the LLM never decides whether to alert. Perception (rules or LLM) produces
structured facts; these rules turn facts + entity history + time of day into alerts.
That keeps alerts auditable, testable and fast, and lets the property owner tune
thresholds in config/property.json without touching prompts.

Each rule returns (dedup_key, Alert). The engine fires a key at most once (detection
rules) or once per cooldown window (telemetry rules), so a person standing at the gate
for 20 frames produces one loitering alert, not 20.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from .config import PropertyConfig
from .memory import Observation
from .models import Alert, Detection, Frame, hhmm

RECOMMENDATIONS = {
    "hazard:Fire / smoke": "Call fire services (101) and notify the owner now. Hold the drone at a safe stand-off upwind to keep eyes on the spread; do not fly through smoke.",
    "hazard:Flood": "Notify the owner now and check for people or vehicles caught in the water; call emergency services (112) if anyone is at risk. Keep the drone above the water and clear of power lines.",
    "hazard": "Notify the owner now and keep the drone at a safe distance recording the scene; call emergency services (112) if people are at risk.",
    "climbing": "Treat as an active intrusion: notify owner and on-site security, keep the drone tracking the individual with recording on, and contact police (112) if entry is confirmed.",
    "night_restricted": "Dispatch security to the zone, keep the drone on the individual, and switch on perimeter lights / talk-down speaker if available.",
    "stranger_night": "Keep the drone on the person and record; it becomes loitering if they stay, or an intrusion if they enter a restricted zone. Notify the guard to check.",
    "behaviour": "Keep the drone on the person with recording on, notify the owner and on-site security now, and be ready to call police (112); do not approach.",
    "loitering": "Keep the drone on station with continuous recording, send a guard to check, and use the speaker for a polite challenge before escalating.",
    "vehicle_night": "Capture the number plate on the next pass, keep recording until the vehicle leaves, and notify the owner if it returns.",
    "repeat": "Flag the vehicle for plate capture on every pass and share the sighting log with the owner; repeated slow passes can indicate reconnaissance.",
    "gate_open": "Verify with the owner whether the gate should be open; close it remotely if automated, and review footage from the last 30 minutes.",
    "battery_warn": "Abort the current patrol and return to dock; fixed cameras cover until the battery is back above reserve.",
    "battery_critical": "Return to dock immediately on the shortest safe path; if the dock is unreachable, land at the pre-defined safe spot.",
    "altitude": "Descend below the configured ceiling; check the mission plan for a waypoint error.",
    "wind": "Pause the patrol and return to dock until wind drops below the limit.",
    "geofence": "Return inside the property boundary immediately and check GPS health before the next mission.",
}


@dataclass
class _Draft:
    key: tuple
    rule_id: str
    title: str
    severity: str
    category: str
    message: str
    rec_key: str


class RulesEngine:
    def __init__(self, cfg: PropertyConfig):
        self.cfg = cfg
        self.th = cfg.th
        self.alerts: list[Alert] = []
        self._fired: dict[tuple, datetime] = {}
        self._telemetry_cooldown = timedelta(minutes=self.th["telemetry_cooldown_minutes"])

    # ---------- helpers ----------
    def _zone(self, zone_id: str | None) -> str:
        return self.cfg.zone_name(zone_id)

    def _history_note(self, entity_id: int, current_episode: int) -> str:
        """Link a new alert to earlier alerts on the same entity (context across the whole video)."""
        earlier = [a for a in self.alerts if a.entity_id == entity_id]
        if not earlier:
            return ""
        prev = earlier[-1]
        return f" Same individual was flagged earlier for {prev.title.lower()} at {self._zone(prev.zone)}, {hhmm(prev.ts)}."

    def _emit(self, frame: Frame, draft: _Draft, cooldown: timedelta | None, zone=None, entity_id=None) -> Alert | None:
        last = self._fired.get(draft.key)
        if last is not None and (cooldown is None or frame.ts - last < cooldown):
            return None
        self._fired[draft.key] = frame.ts
        alert = Alert(ts=frame.ts, frame_id=frame.frame_id, rule_id=draft.rule_id, title=draft.title,
                      severity=draft.severity, category=draft.category, message=draft.message,
                      recommendation=RECOMMENDATIONS[draft.rec_key], zone=zone, entity_id=entity_id)
        self.alerts.append(alert)
        return alert

    # ---------- detection-level rules ----------
    def evaluate_detection(self, frame: Frame, det: Detection, obs: Observation) -> list[Alert]:
        e, ts, zone = obs.entity, frame.ts, det.zone
        night = self.cfg.is_night(ts)
        z, t = self._zone(zone), hhmm(ts)
        ep = obs.episode_index
        drafts: list[_Draft] = []

        if det.kind == "hazard":
            kind = self.cfg.hazard_title(det.category)
            drafts.append(_Draft(("hazard", e.entity_id, ep), "R1_HAZARD", kind, "critical", "safety",
                                 f"{det.label} detected at {z}, {t}.",
                                 f"hazard:{kind}" if f"hazard:{kind}" in RECOMMENDATIONS else "hazard"))

        if det.kind == "person" and not e.known:
            carrying = (det.attributes or {}).get("carrying") or ""
            sev = self.cfg.behaviour_severity.get(det.action or "")
            if not sev and any(w in self.cfg.dangerous_objects for w in carrying.replace("_", " ").split()):
                sev, what = "critical", f"carrying a {carrying}"
            else:
                what = (det.action or "").replace("_", " ")
            if sev:
                drafts.append(_Draft(("behaviour", e.entity_id, ep, det.action or carrying), "R9_SUSPICIOUS_ACTIVITY",
                                     "Suspicious activity", sev, "security",
                                     f"{det.label} {what} at {z}, {t}.{self._history_note(e.entity_id, ep)}",
                                     "behaviour"))
            if det.action == "climbing":
                drafts.append(_Draft(("climb", e.entity_id, ep), "R2_CLIMBING", "Perimeter breach", "critical",
                                     "security", f"{det.label} climbing at {z}, {t}.{self._history_note(e.entity_id, ep)}",
                                     "climbing"))
            if night and self.cfg.zone_flag(zone, "restricted_at_night") and det.action != "climbing":
                drafts.append(_Draft(("intrusion", e.entity_id, ep, zone), "R3_NIGHT_RESTRICTED", "Night intrusion",
                                     "critical", "security",
                                     f"Unidentified {det.label.lower()} in {z} during night hours, {t}.{self._history_note(e.entity_id, ep)}",
                                     "night_restricted"))
            if (night and obs.new_episode and det.action != "climbing"
                    and not self.cfg.zone_flag(zone, "restricted_at_night")):
                drafts.append(_Draft(("stranger", e.entity_id, ep), "R8_STRANGER_NIGHT", "Stranger at night",
                                     "medium", "security",
                                     f"Unidentified {det.label.lower()} at {z} during night hours, {t}.{self._history_note(e.entity_id, ep)}",
                                     "stranger_night"))
            if self.cfg.zone_flag(zone, "loiter_watch") and obs.dwell_s >= self.th["loiter_minutes"] * 60:
                mins = int(obs.dwell_s // 60)
                drafts.append(_Draft(("loiter", e.entity_id, ep), "R4_LOITERING", "Loitering",
                                     "critical" if night else "high", "security",
                                     f"{det.label} loitering at {z}, {t} - on scene since {hhmm(e.zone_since)} ({mins} min).",
                                     "loitering"))

        if det.kind == "vehicle" and not e.known and obs.new_episode:
            if night:
                extra = []
                if det.attributes.get("tinted_windows"):
                    extra.append("tinted windows")
                if det.attributes.get("engine_running"):
                    extra.append("engine running")
                detail = f" ({', '.join(extra)})" if extra else ""
                drafts.append(_Draft(("vehicle_night", e.entity_id, ep), "R5_UNKNOWN_VEHICLE_NIGHT",
                                     "Unknown vehicle at night", "high", "security",
                                     f"Unidentified {det.label} at {z} during night hours, {t}{detail}.", "vehicle_night"))

        if det.kind in ("vehicle", "person") and not e.known and obs.new_episode:
            n = len(e.episodes)
            if n >= self.th["repeat_visit_count"]:
                times = ", ".join(hhmm(x.start) for x in e.episodes)
                drafts.append(_Draft(("repeat", e.entity_id, n), "R6_REPEAT_VISITOR", "Repeated unknown visitor", "medium",
                                     "security",
                                     f"{det.label} seen {n} separate times today ({times}) - possible reconnaissance.",
                                     "repeat"))

        if det.kind == "object" and det.category in self.cfg.dangerous_objects and obs.new_episode:
            drafts.append(_Draft(("weapon", e.entity_id, ep), "R9_SUSPICIOUS_ACTIVITY", "Suspicious activity",
                                 "critical", "security", f"{det.label} seen at {z}, {t}.", "behaviour"))

        if det.kind == "object" and det.category == "gate_open" and night:
            drafts.append(_Draft(("gate_open", e.entity_id, ep), "R7_GATE_OPEN_NIGHT", "Gate open at night", "high",
                                 "security", f"Gate open at {z} with no one present, {t}.", "gate_open"))

        fired = []
        for d in drafts:
            alert = self._emit(frame, d, cooldown=None, zone=zone, entity_id=e.entity_id)
            if alert:
                fired.append(alert)
        return fired

    # ---------- frame-level (telemetry) rules ----------
    def evaluate_frame(self, frame: Frame) -> list[Alert]:
        tel, t = frame.telemetry, hhmm(frame.ts)
        drafts: list[_Draft] = []
        # graceful degradation: a drone that does not report a field simply skips that rule
        if tel.battery_pct is None:
            pass
        elif tel.battery_pct < self.th["battery_critical_pct"]:
            drafts.append(_Draft(("battery", "critical"), "S1_BATTERY", "Battery critical", "critical", "safety",
                                 f"Drone battery critical at {tel.battery_pct:.0f}%, {t}.", "battery_critical"))
        elif tel.battery_pct < self.th["battery_warn_pct"]:
            drafts.append(_Draft(("battery", "warn"), "S1_BATTERY", "Low battery", "high", "safety",
                                 f"Drone battery low at {tel.battery_pct:.0f}%, {t} - below {self.th['battery_warn_pct']}% reserve.",
                                 "battery_warn"))
        ceiling = self.cfg.geofence["max_altitude_m"]
        if tel.altitude_m is not None and tel.altitude_m > ceiling:
            drafts.append(_Draft(("altitude",), "S2_ALTITUDE", "Altitude ceiling exceeded", "high", "safety",
                                 f"Drone at {tel.altitude_m:.0f} m, above the {ceiling} m ceiling, {t}.", "altitude"))
        if tel.wind_mps is not None and tel.wind_mps > self.th["max_wind_mps"]:
            drafts.append(_Draft(("wind",), "S3_WIND", "High wind", "medium", "safety",
                                 f"Wind {tel.wind_mps:.1f} m/s exceeds the {self.th['max_wind_mps']} m/s limit, {t}.", "wind"))
        if tel.lat is not None and tel.lon is not None and not self.cfg.inside_geofence(tel.lat, tel.lon):
            drafts.append(_Draft(("geofence",), "S4_GEOFENCE", "Geofence breach", "high", "safety",
                                 f"Drone outside property geofence at ({tel.lat:.5f}, {tel.lon:.5f}), {t}.", "geofence"))
        fired = []
        for d in drafts:
            alert = self._emit(frame, d, cooldown=self._telemetry_cooldown, zone=tel.zone)
            if alert:
                fired.append(alert)
        return fired
