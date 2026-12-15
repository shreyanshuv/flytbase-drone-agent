"""The agent loop: ingest one frame at a time, as it arrives.

frame -> perception -> entity memory -> logs + rules -> index
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import PropertyConfig
from .index import FrameIndex
from .memory import EntityTracker, Observation
from .models import Alert, Detection, Frame, LogEntry, hhmm
from .perception import RuleBasedPerception
from .actions import Action, ActionPlanner
from .rules import RulesEngine
from .threat import Incident, ThreatScorer, build_incidents

STEP_VERBS = {"entering": "entered via {z}", "exiting": "left via {z}", "parked": "parked at {z}",
              "stationary": "stopped at {z}", "moving": "moving near {z}", "climbing": "climbing at {z}"}


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


@dataclass
class FrameResult:
    frame: Frame
    detections: list[Detection] = field(default_factory=list)
    logs: list[LogEntry] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)


class SecurityAgent:
    def __init__(self, cfg: PropertyConfig | None = None, index: FrameIndex | None = None, perception=None):
        self.cfg = cfg or PropertyConfig.load()
        self.index = index or FrameIndex(":memory:")
        self.perception = perception or RuleBasedPerception(self.cfg)
        self.tracker = EntityTracker(self.cfg)
        self.rules = RulesEngine(self.cfg)
        self.threat = ThreatScorer(self.cfg)
        self.planner = ActionPlanner(self.cfg)
        self.steps: dict[int, list[tuple]] = {}      # entity_id -> [(ts, short step)] for incident narratives
        self.results: list[FrameResult] = []

    @property
    def alerts(self) -> list[Alert]:
        return self.rules.alerts

    def _log_message(self, det: Detection, obs: Observation, frame: Frame) -> str:
        e, z, t = obs.entity, self.cfg.zone_name(det.zone), hhmm(frame.ts)
        if det.kind == "vehicle" and obs.new_entry:
            n = len(e.entries)
            suffix = "" if n == 1 else f" - entered {_times(n)} today"
            return f"{e.label} entered via {z}, {t}{suffix}."
        if det.action == "exiting":
            return f"{e.label} left via {z}, {t}."
        if det.kind == "hazard":
            return f"{det.label} observed at {z}, {t}."
        if det.kind == "object" and det.category == "gate_open":
            return f"Gate observed open at {z}, {t}."
        action = f" ({det.action})" if det.action else ""
        return f"{e.label} spotted at {z}, {t}{action}."

    def _step(self, det: Detection, obs: Observation) -> str:
        z = self.cfg.zone_name(det.zone)
        if det.attributes.get("interest"):
            return f"inspecting {det.attributes['interest']} at {z}"
        if det.kind == "hazard":
            return f"{det.label.lower()} at {z}"
        return STEP_VERBS.get(det.action or "", "seen at {z}").format(z=z)

    def _raise(self, alert: Alert, result: FrameResult) -> None:
        self.index.add_alert(alert)
        result.alerts.append(alert)
        result.actions.extend(self.planner.plan(alert))
        if alert.entity_id is not None:
            self.steps.setdefault(alert.entity_id, []).append((alert.ts, f"ALERT {alert.title.lower()}"))

    def ingest(self, frame: Frame) -> FrameResult:
        result = FrameResult(frame=frame)
        self.index.add_frame(frame)
        detections = frame.detections if frame.detections is not None else self.perception.perceive(frame)

        # flight safety first, so a battery RTD can override security tasking on the same frame
        for alert in self.rules.evaluate_frame(frame):
            self._raise(alert, result)

        for det in detections:
            obs = self.tracker.observe(det, frame.ts)
            det.entity_id = obs.entity.entity_id
            self.index.add_detection(det, frame)

            log = LogEntry(ts=frame.ts, frame_id=frame.frame_id, message=self._log_message(det, obs, frame),
                           kind=det.kind, zone=det.zone, entity_id=det.entity_id)
            self.index.add_log(log)
            result.logs.append(log)

            self.threat.update(frame, det, obs)
            self.steps.setdefault(det.entity_id, []).append((frame.ts, self._step(det, obs)))
            for alert in self.rules.evaluate_detection(frame, det, obs):
                self._raise(alert, result)
            self.index.upsert_entity(obs.entity)
            result.detections.append(det)

        self.index.commit()
        self.results.append(result)
        return result

    def incidents(self) -> list[Incident]:
        return build_incidents(self.alerts, self.steps, self.threat.profiles, self.cfg)

    def run(self, frames: list[Frame]) -> list[FrameResult]:
        return [self.ingest(f) for f in frames]
