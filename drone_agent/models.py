"""Core data types shared across the pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime

SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def hhmm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


@dataclass
class Telemetry:
    """Fields a given drone cannot provide are None; rules that need them simply do not run."""
    ts: datetime
    zone: str              # zone the camera is pointed at
    lat: float | None
    lon: float | None
    altitude_m: float | None
    battery_pct: float | None
    wind_mps: float | None = None
    heading_deg: float | None = None


@dataclass
class Detection:
    kind: str              # vehicle | person | animal | hazard | object
    category: str          # truck, car, suv, van, person, dog, smoke, gate_open ...
    label: str             # human-readable: "Blue Ford F150"
    zone: str
    color: str | None = None
    make: str | None = None
    model: str | None = None
    clothing: str | None = None
    role: str | None = None
    action: str | None = None   # entering | exiting | parked | stationary | moving | climbing
    attributes: dict = field(default_factory=dict)
    confidence: float = 0.9
    text: str = ""
    entity_id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Frame:
    frame_id: int
    ts: datetime
    description: str
    telemetry: Telemetry
    source: str = "simulated"
    image_path: str | None = None
    detections: list[Detection] | None = None   # pre-computed (e.g. by a VLM offline); None -> run perception


@dataclass
class Alert:
    ts: datetime
    frame_id: int
    rule_id: str
    title: str
    severity: str
    category: str          # security | safety
    message: str
    recommendation: str
    zone: str | None = None
    entity_id: int | None = None


@dataclass
class LogEntry:
    ts: datetime
    frame_id: int
    message: str
    kind: str
    zone: str | None = None
    entity_id: int | None = None
