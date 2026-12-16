"""Act: turn alerts into drone actions under an explicit autonomy policy.

Policy (the part worth defending):
  * AUTO        - drone-only, reversible actions and anything that protects the aircraft
                  (hold, track, orbit, return to dock). Waiting for a human here costs evidence or the drone.
  * APPROVAL    - actions that affect people or the outside world (speaker talk-down, calling
                  police/fire, closing the gate). A false positive here has real cost, so a human
                  confirms; critical ones auto-escalate to the owner if nobody answers in 60 s.
  * NOTIFY      - push to owner/guard; always automatic.
Flight safety outranks security: a battery-critical RTD cancels any tracking task.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .config import PropertyConfig
from .models import Alert, hhmm

AUTO, APPROVAL, NOTIFY = "auto", "approval", "notify"


@dataclass
class Action:
    action_id: int
    ts: datetime
    alert_rule: str
    name: str
    autonomy: str
    detail: str
    mode: str | None = None        # drone mode this action puts the aircraft in
    status: str = "pending"        # auto/notify -> executed; approval -> pending until a human decides
    escalation: str | None = None
    entity_id: int | None = None   # who the alert was about, so incidents list only their own actions
    reason: str = ""               # the alert that triggered it, for the action history
    decided_at: datetime | None = None   # when a human approved / rejected it


# rule_id -> [(autonomy, name, detail template, resulting drone mode)]
PLAYBOOK: dict[str, list[tuple[str, str, str, str | None]]] = {
    "R4_LOITERING": [
        (AUTO, "Hold & observe", "Hover at 30 m over {zone}, camera locked on target, continuous recording", "HOLD"),
        (NOTIFY, "Notify guard", "Push snapshot + location to on-site guard", None),
        (APPROVAL, "Speaker talk-down", "Play polite challenge through drone speaker", None),
    ],
    "R2_CLIMBING": [
        (AUTO, "Track intruder", "Follow mode, 25 m stand-off, IR on, recording", "TRACK"),
        (NOTIFY, "Notify owner + guard", "Critical push with live-stream link", None),
        (APPROVAL, "Call police (112)", "Share incident timeline and live stream with dispatcher", None),
    ],
    "R3_NIGHT_RESTRICTED": [
        (AUTO, "Track intruder", "Keep target in frame inside {zone}", "TRACK"),
        (APPROVAL, "Floodlight + siren", "Switch on perimeter floodlights and siren", None),
    ],
    # hazards: "R1_HAZARD:<hazard type from config>", else the generic "R1_HAZARD"
    "R1_HAZARD:Fire / smoke": [
        (AUTO, "Reposition upwind", "Climb to 45 m upwind of {zone}; keep smoke source in frame", "ORBIT"),
        (NOTIFY, "Notify owner + guard", "Critical push: fire or smoke detected", None),
        (APPROVAL, "Call fire services (101)", "Dispatch with location and live view", None),
    ],
    "R1_HAZARD:Flood": [
        (AUTO, "Hold & observe", "Hover at 30 m over {zone}, recording how far the water spreads", "HOLD"),
        (NOTIFY, "Notify owner + guard", "Critical push: flooding detected", None),
        (APPROVAL, "Call emergency services (112)", "Share location and live view; flag any people or cars in the water", None),
    ],
    "R1_HAZARD": [
        (AUTO, "Hold & observe", "Hover at a safe distance over {zone}, continuous recording", "HOLD"),
        (NOTIFY, "Notify owner + guard", "Critical push: hazard detected", None),
        (APPROVAL, "Call emergency services (112)", "Share location and live view", None),
    ],
    "R5_UNKNOWN_VEHICLE_NIGHT": [
        (AUTO, "Orbit for plate", "Low orbit around the vehicle to capture the number plate", "ORBIT"),
        (NOTIFY, "Notify owner", "Unknown vehicle at {zone}", None),
    ],
    "R9_SUSPICIOUS_ACTIVITY": [
        (AUTO, "Track person", "Keep the person in frame at {zone}, recording on", "TRACK"),
        (NOTIFY, "Notify owner + guard", "Critical push with live-stream link", None),
        (APPROVAL, "Call police (112)", "Share incident timeline and live stream with dispatch", None),
    ],
    "R8_STRANGER_NIGHT": [
        (AUTO, "Track person", "Keep the person in frame at {zone}, recording on", "TRACK"),
        (NOTIFY, "Notify guard", "Unidentified person at {zone} at night", None),
    ],
    "R6_REPEAT_VISITOR": [
        (AUTO, "Add to watchlist", "Re-identify on every future pass (plate for vehicles); flag on re-entry", None),
        (NOTIFY, "Notify owner", "Share sighting history", None),
    ],
    "R7_GATE_OPEN_NIGHT": [
        (AUTO, "Hold on gate", "Hover over {zone} until gate status is resolved", "HOLD"),
        (APPROVAL, "Close gate remotely", "Send close command to the automated gate", None),
    ],
    "S1_BATTERY": [(AUTO, "Return to dock", "Abort mission; return on shortest safe path", "RTD")],
    "S2_ALTITUDE": [(AUTO, "Descend", "Descend to 40 m and re-validate mission waypoints", None)],
    "S3_WIND": [(AUTO, "Pause patrol", "Return to dock until wind drops below limit", "RTD")],
    "S4_GEOFENCE": [(AUTO, "Return inside geofence", "Fly back inside the property boundary", "RTD")],
}


@dataclass
class ActionPlanner:
    cfg: PropertyConfig
    actions: list[Action] = field(default_factory=list)
    mode_log: list[tuple[datetime, str, str, str]] = field(default_factory=list)   # (ts, mode, reason, rule)

    def plan(self, alert: Alert) -> list[Action]:
        out = []
        steps = PLAYBOOK.get(f"{alert.rule_id}:{alert.title}") or PLAYBOOK.get(alert.rule_id, [])
        for autonomy, name, detail, mode in steps:
            act = Action(len(self.actions) + 1, alert.ts, alert.rule_id, name, autonomy,
                         detail.format(zone=self.cfg.zone_name(alert.zone)), mode,
                         status="executed" if autonomy in (AUTO, NOTIFY) else "pending", entity_id=alert.entity_id,
                         reason=f"{alert.title} at {self.cfg.zone_name(alert.zone)}" if alert.zone else alert.title)
            if autonomy == APPROVAL and alert.severity == "critical":
                act.escalation = "auto-escalates to owner if not approved within 60 s"
            if mode:
                last = self.mode_log[-1] if self.mode_log else None
                safety_rtd_active = (last is not None and last[1] == "RTD" and last[3] == "S1_BATTERY"
                                     and (alert.ts - last[0]).total_seconds() <= 15 * 60)
                if safety_rtd_active and mode != "RTD":
                    act.status = "overridden"
                    act.detail += " (cancelled: battery RTD in progress - flight safety wins)"
                else:
                    self.mode_log.append((alert.ts, mode, f"{name} - {alert.title}", alert.rule_id))
            self.actions.append(act)
            out.append(act)
        return out

    def mode_at(self, ts: datetime, settle_minutes: int = 15) -> tuple[str, str]:
        """Drone mode at a moment: the last mode change, decaying back to PATROL after a quiet period."""
        last = None
        for t, mode, reason, _rule in self.mode_log:
            if t <= ts:
                last = (t, mode, reason)
        if last is None:
            return "PATROL", "routine patrol"
        t, mode, reason = last
        if (ts - t).total_seconds() > settle_minutes * 60:
            return "PATROL", f"routine patrol (resumed after {reason.split(' - ')[0].lower()} at {hhmm(t)})"
        return mode, reason

    def decide(self, action_id: int, approve: bool) -> Action | None:
        for a in self.actions:
            if a.action_id == action_id and a.status == "pending":
                a.status = "approved" if approve else "rejected"
                a.decided_at = datetime.now()
                return a
        return None
