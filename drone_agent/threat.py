"""Threat reasoning: cumulative, explainable risk per entity, and alerts fused into incidents.

Alerts answer "did a rule fire?". Risk answers "how worried should we be about THIS entity,
given everything it has done so far?" Each observation adds evidence with points and a reason,
so the score is always explainable ("why is this 100?" -> the evidence chain).

Incidents group the alerts that belong to one story (one intruder, one fire, one drone-health
problem) so an operator reviews 7 incidents instead of 12 alerts on the scripted day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta  # noqa: F401

from .config import PropertyConfig
from .memory import Entity, Observation
from .models import SEVERITY_ORDER, Alert, Detection, Frame, hhmm

RISK_LEVELS = [(70, "critical"), (45, "high"), (20, "elevated"), (0, "low")]


def risk_level(score: float) -> str:
    return next(name for floor, name in RISK_LEVELS if score >= floor)


@dataclass
class Evidence:
    ts: datetime
    frame_id: int
    points: float
    reason: str


@dataclass
class RiskProfile:
    entity_id: int
    label: str
    kind: str
    known: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    _once: set = field(default_factory=set)
    _dwell_points: dict = field(default_factory=dict)   # episode -> points already given for dwell

    @property
    def raw(self) -> float:
        return sum(e.points for e in self.evidence)

    @property
    def score(self) -> int:
        return 0 if self.known else int(min(100, round(self.raw)))

    @property
    def level(self) -> str:
        return risk_level(self.score)

    def score_at(self, ts: datetime) -> int:
        if self.known:
            return 0
        return int(min(100, round(sum(e.points for e in self.evidence if e.ts <= ts))))

    def add(self, frame: Frame, points: float, reason: str, once_key=None) -> None:
        if once_key is not None:
            if once_key in self._once:
                return
            self._once.add(once_key)
        if points:
            self.evidence.append(Evidence(frame.ts, frame.frame_id, round(points, 1), reason))


class ThreatScorer:
    """Turns each observation into risk evidence. Weights are deliberately simple and listed in one place."""

    W = {"unknown": 5, "night": 10, "dwell_per_min": 1.5, "dwell_cap": 25, "dwell_grace_min": 2,
         "inspect": 15, "climb": 40, "restricted_night": 25, "repeat": 8, "tinted": 10, "engine": 5,
         "hazard": 90, "behaviour_critical": 60, "behaviour_high": 30}

    def __init__(self, cfg: PropertyConfig):
        self.cfg = cfg
        self.profiles: dict[int, RiskProfile] = {}

    def update(self, frame: Frame, det: Detection, obs: Observation) -> RiskProfile:
        e: Entity = obs.entity
        p = self.profiles.get(e.entity_id)
        if p is None:
            p = self.profiles[e.entity_id] = RiskProfile(e.entity_id, e.label, e.kind)
        p.label, p.known = e.label, e.known
        if e.known:
            p.add(frame, 0, f"known entity: {e.known_name}", once_key="known")
            return p

        W, ep, z = self.W, obs.episode_index, self.cfg.zone_name(det.zone)
        night = self.cfg.is_night(frame.ts)

        if det.kind == "hazard":
            p.add(frame, W["hazard"], f"{det.label.lower()} at {z}", once_key=("hazard", ep))
            return p
        if det.kind == "object" and det.category == "gate_open":
            p.add(frame, 30 if night else 5, f"gate open at {z}{' at night' if night else ''}", once_key=("gate", ep))
            return p
        if det.kind not in ("person", "vehicle"):
            return p

        p.add(frame, W["unknown"], f"unidentified {det.kind}", once_key="unknown")
        if night:
            p.add(frame, W["night"], f"present at night ({hhmm(frame.ts)})", once_key=("night", ep))
        if obs.new_episode and ep >= 1:
            p.add(frame, W["repeat"], f"returned - visit #{ep + 1}", once_key=("repeat", ep))

        if det.kind == "person":
            if self.cfg.zone_flag(det.zone, "loiter_watch"):
                mins = obs.dwell_s / 60
                target = min(W["dwell_cap"], max(0.0, mins - W["dwell_grace_min"]) * W["dwell_per_min"])
                given = p._dwell_points.get(ep, 0.0)
                if target > given:
                    p.add(frame, target - given, f"lingering at {z} ({mins:.0f} min)")
                    p._dwell_points[ep] = target
            if det.attributes.get("interest"):
                p.add(frame, W["inspect"], f"inspecting {det.attributes['interest']}", once_key=("inspect", ep))
            if det.action == "climbing":
                p.add(frame, W["climb"], f"climbing at {z}", once_key=("climb", ep))
            sev = self.cfg.behaviour_severity.get(det.action or "")
            carrying = (det.attributes or {}).get("carrying") or ""
            if not sev and any(w in self.cfg.dangerous_objects for w in carrying.replace("_", " ").split()):
                sev = "critical"
            if sev:
                what = (det.action or f"carrying {carrying}").replace("_", " ")
                p.add(frame, W[f"behaviour_{sev}"], f"{what} at {z}", once_key=("behaviour", ep, what))
            if night and self.cfg.zone_flag(det.zone, "restricted_at_night"):
                p.add(frame, W["restricted_night"], f"inside restricted {z} at night", once_key=("restricted", ep, det.zone))
        else:
            if night and det.attributes.get("tinted_windows"):
                p.add(frame, W["tinted"], "tinted windows at night", once_key=("tinted", ep))
            if night and det.attributes.get("engine_running"):
                p.add(frame, W["engine"], "idling with engine running at night", once_key=("engine", ep))
        return p


# ---------------- incidents ----------------
INCIDENT_PRIORITY = ["R9_SUSPICIOUS_ACTIVITY", "R2_CLIMBING", "R3_NIGHT_RESTRICTED", "R1_HAZARD", "R4_LOITERING", "R5_UNKNOWN_VEHICLE_NIGHT",
                     "R7_GATE_OPEN_NIGHT", "R8_STRANGER_NIGHT", "R6_REPEAT_VISITOR"]
INCIDENT_TITLES = {"R2_CLIMBING": "Intrusion", "R3_NIGHT_RESTRICTED": "Intrusion", 
                   "R4_LOITERING": "Loitering", "R5_UNKNOWN_VEHICLE_NIGHT": "Suspicious vehicle",
                   "R7_GATE_OPEN_NIGHT": "Gate left open", "R8_STRANGER_NIGHT": "Stranger at night",
                   "R9_SUSPICIOUS_ACTIVITY": "Suspicious activity",
                   "R6_REPEAT_VISITOR": "Possible reconnaissance"}


# Same-kind alerts on different entities close in time are one story for the operator:
# five unknown cars in one lot, fire and smoke in one yard, two strangers at once.
GROUPABLE = {"R5_UNKNOWN_VEHICLE_NIGHT": "unknown vehicles", "R8_STRANGER_NIGHT": "unidentified people",
             "R1_HAZARD": None}
GROUP_WINDOW = timedelta(minutes=10)


def incident_word(rule_id: str, alert_title: str) -> str:
    """Hazard incidents take the hazard type ("Flood", "Fire / smoke"); other rules a fixed word."""
    return alert_title if rule_id == "R1_HAZARD" else INCIDENT_TITLES.get(rule_id, alert_title)


@dataclass
class Incident:
    incident_id: int
    title: str
    subject: str
    category: str
    severity: str
    start: datetime
    end: datetime
    alerts: list[Alert]
    risk: int
    timeline: list[tuple[datetime, str]]
    entity_id: int | None = None

    @property
    def narrative(self) -> str:
        steps = " -> ".join(f"{hhmm(t)} {text}" for t, text in self.timeline)
        return f"{self.subject}: {steps}" if steps else self.subject


def build_incidents(alerts: list[Alert], logs_by_entity: dict[int, list[tuple[datetime, str]]],
                    profiles: dict[int, RiskProfile], cfg: PropertyConfig | None = None,
                    health_window_min: int = 60) -> list[Incident]:
    incidents: list[Incident] = []
    by_entity: dict[int, list[Alert]] = {}
    health: list[list[Alert]] = []
    for a in sorted(alerts, key=lambda x: x.ts):
        if a.entity_id is not None:
            by_entity.setdefault(a.entity_id, []).append(a)
        elif health and a.ts - health[-1][-1].ts <= timedelta(minutes=health_window_min):
            health[-1].append(a)
        else:
            health.append([a])

    for eid, group in by_entity.items():
        top = min(group, key=lambda a: INCIDENT_PRIORITY.index(a.rule_id) if a.rule_id in INCIDENT_PRIORITY else 99)
        prof = profiles.get(eid)
        subject = prof.label if prof else "Unknown entity"
        if prof and prof.kind not in ("person", "vehicle"):
            where = cfg.zone_name(top.zone) if cfg else (top.zone or "").replace("_", " ")
            subject = f"{prof.label} at {where}"
        sev = max(group, key=lambda a: SEVERITY_ORDER[a.severity]).severity
        steps = list(logs_by_entity.get(eid, []))   # the entity's whole day: context, not just the alert window
        incidents.append(Incident(0, f"{incident_word(top.rule_id, top.title)}: {subject}", subject,
                                  "security" if top.category == "security" else "safety", sev,
                                  min(a.ts for a in group), max(a.ts for a in group), group,
                                  prof.score if prof else 0, steps, eid))
    incidents = _group_similar(incidents)
    for group in health:
        sev = max(group, key=lambda a: SEVERITY_ORDER[a.severity]).severity
        incidents.append(Incident(0, "Drone health: " + ", ".join(dict.fromkeys(a.title.lower() for a in group)),
                                  "Drone D-01", "safety", sev, group[0].ts, group[-1].ts, group, 0,
                                  [(a.ts, a.message) for a in group]))

    incidents.sort(key=lambda i: (-SEVERITY_ORDER[i.severity], -i.risk, i.start))
    for n, inc in enumerate(incidents, start=1):
        inc.incident_id = n
    return incidents


def _group_similar(incidents: list[Incident]) -> list[Incident]:
    """Fold incidents made only of one groupable rule, on different entities within GROUP_WINDOW, into one."""
    def rule_of(inc: Incident) -> str | None:   # bucket key: rule, plus hazard type so floods and fires stay apart
        rules = {(a.rule_id, a.title if a.rule_id == "R1_HAZARD" else "") for a in inc.alerts}
        if len(rules) != 1 or next(iter(rules))[0] not in GROUPABLE:
            return None
        rule, kind = rules.pop()
        return f"{rule}|{kind}"

    out: list[Incident] = []
    buckets: dict[str, list[Incident]] = {}
    for inc in sorted(incidents, key=lambda i: i.start):
        rule = rule_of(inc)
        if rule is None:
            out.append(inc)
            continue
        bucket = buckets.get(rule)
        if bucket and inc.start - max(b.end for b in bucket) <= GROUP_WINDOW:
            bucket.append(inc)
        else:
            if bucket:
                out.append(_merge(bucket, rule))
            buckets[rule] = [inc]
    out += [_merge(b, r) for r, b in buckets.items()]
    return out


def _merge(group: list[Incident], key: str) -> Incident:
    if len(group) == 1:
        return group[0]
    rule, kind = key.split("|", 1)
    lead = max(group, key=lambda i: (SEVERITY_ORDER[i.severity], i.risk))
    names = list(dict.fromkeys(i.subject for i in group))
    noun = GROUPABLE[rule]
    title_tail = f"{len(names)} {noun}" if noun else " and ".join(names)
    alerts = sorted((a for i in group for a in i.alerts), key=lambda a: a.ts)
    steps = sorted((step for i in group for step in i.timeline), key=lambda s: s[0])
    first_seen: dict[str, datetime] = {}
    for t, text in steps:
        first_seen.setdefault(text, t)
    # identical steps from different cars sit together, so the timeline reads "parked at driveway x9" once
    timeline = sorted(steps, key=lambda s: (first_seen[s[1]], s[1], s[0]))
    return Incident(0, f"{incident_word(rule, kind or lead.alerts[0].title)}: {title_tail}", ", ".join(names),
                    lead.category, lead.severity, min(i.start for i in group), max(i.end for i in group),
                    alerts, lead.risk, timeline, lead.entity_id)
